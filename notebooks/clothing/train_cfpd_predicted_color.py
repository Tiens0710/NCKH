"""Frozen SCHP + whole-person masking; retrain color CNN on predicted garments."""
import json
import hashlib
from pathlib import Path
import random
import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
from collections import Counter
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix
from torch.utils.data import Dataset, DataLoader
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights

def crop_visible_fabric(rgb, mask):
    if not mask.any():
        return rgb[:0,:0], mask[:0,:0]
    y,x=np.where(mask)
    region=np.s_[y.min():y.max()+1,x.min():x.max()+1]
    return rgb[region],mask[region]


def unique_fabric_owner(candidates, category, mask, minimum_purity=.80):
    count=int(mask.sum())
    if count<24 or not candidates:
        return None
    overlaps=[int((mask & (category==row[3])).sum()) for row in candidates]
    winner=int(np.argmax(overlaps))
    if overlaps[winner]/count<minimum_purity:
        return None
    if overlaps.count(overlaps[winner])!=1:
        return None
    return candidates[winner]


def select_person_mask(result, shape):
    indices = torch.where((result['labels'] == 1) & (result['scores'] >= .5))[0]
    if not len(indices):
        return np.zeros(shape, dtype=bool)
    candidates = result['masks'][indices, 0] >= .5
    return candidates[candidates.sum((1, 2)).argmax()].cpu().numpy()


def train_predicted_color(archive, root, weight, checkpoints, output, epochs=30):
    from model.SCHP import SCHP
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    cv2.setNumThreads(1)
    device=torch.device("cuda")
    assert torch.cuda.is_available()
    output.mkdir(parents=True,exist_ok=True)
    for filename in ('schp_best.pth', 'color_cnn_best.pth'):
        path = checkpoints / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open('rb') as handle:
            print('SOURCE CHECKPOINT', filename, hashlib.file_digest(handle, 'sha256').hexdigest(), flush=True)
    records,rows=prepare_masks(archive,root)
    expected = {'train': 3748, 'valid': 479, 'test': 480}
    assert {s:len(r) for s,r in rows.items()} == expected, 'Unexpected CFPD split'
    parser=SCHP(str(weight),device)
    parser.model.load_state_dict(torch.load(checkpoints/"schp_best.pth",map_location="cpu",weights_only=True))
    parser.model.eval().requires_grad_(False)
    old=torch.load(checkpoints/"color_cnn_best.pth",map_location="cpu",weights_only=True)
    print('Original CNN selected epoch:', old['epoch'], flush=True)
    labels=old["labels"]
    assert labels==sorted({r[2] for r in rows["train"]})
    old_cnn=color_model(len(labels)).to(device)
    old_cnn.load_state_dict(old["model"])
    old_cnn.eval()
    segmenter=maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT).to(device).eval()
    cache=root/"predicted-color"
    cache.mkdir(exist_ok=True)
    summaries={}
    @torch.inference_mode()
    def masks(rgb, modes):
        variants = {}
        person = None
        if modes & {"pre", "post"}:
            image=torch.from_numpy(rgb.copy()).permute(2,0,1).float().div(255).to(device)
            result=segmenter([image])[0]
            person=select_person_mask(result,rgb.shape[:2])
        if modes & {"raw", "post"}:
            original=predict_mask(parser,rgb,device,True).astype(np.uint8)
            if "raw" in modes:
                variants["raw"]=original
            if "post" in modes:
                clipped=original.copy()
                clipped[~person]=0
                variants["post"]=clipped
        if "pre" in modes:
            masked=rgb.copy()
            masked[~person]=0
            parsed=predict_mask(parser,masked,device,True).astype(np.uint8) if person.any() else np.zeros(rgb.shape[:2],np.uint8)
            parsed[~person]=0
            variants["pre"]=parsed
        return person,variants

    def cache_split(split, modes):
        n=0
        for index,name in enumerate(records[split],1):
            rgb=np.asarray(Image.open(root/split/name).convert("RGB"))
            person,variants=masks(rgb,modes)
            n+=int(person is not None and person.any())
            for mode,parsed in variants.items():
                Image.fromarray(parsed).save(cache/(name+"."+mode+".png"))
            if index % 100 == 0:
                print("MASK CACHE",split,index,"/",len(records[split]),flush=True)
        summaries[split]={"images":len(records[split]),"person_found":n if modes & {"pre","post"} else None,
                          "mask_modes":sorted(modes)}
        print("MASK CACHE",split,summaries[split],flush=True)
    cache_split("valid", {"raw","post","pre"})
    def mask_for(name,mode):
        return np.asarray(Image.open(cache/(name+"."+mode+".png")))

    # One predicted part is one classifier input. Choose a unique annotated garment
    # only when its actual fabric pixels dominate the predicted mask.
    from collections import defaultdict
    garment_groups={}
    for split,items in rows.items():
        groups=defaultdict(list)
        for row in items:
            groups[(row[0],row[2].split("_")[0])].append(row)
        garment_groups[split]=groups

    def matched_predicted_garment(split, name, part, mask):
        candidates=garment_groups[split][(name,part)]
        category=np.asarray(Image.open(root/"masks"/(name+".png")))
        return unique_fabric_owner(candidates, category, mask)

    # Select mask policy only on validation, before training the new CNN.
    mask_scores={}
    selected_modes={}
    for part in ("upper","lower"):
        group=1 if part=="upper" else 2
        mask_scores[part]={}
        for mode in ("raw","post","pre"):
            ious=[]
            for row in rows["valid"]:
                name,(x,y,w,h),label,_=row
                if not label.startswith(part+"_"):
                    continue
                _,truth=garment(root,"valid",row)
                full=mask_for(name,mode)==group
                owner=matched_predicted_garment("valid",name,part,full)
                if owner != row:
                    ious.append(0.0)
                    continue
                pred=full[y:y+h,x:x+w]
                ious.append(float((truth&pred).sum()/(truth|pred).sum()))
            mask_scores[part][mode]=float(np.mean(ious))
        selected_modes[part]=max(mask_scores[part],key=mask_scores[part].get)
    print("VALIDATION MASK POLICY",selected_modes,mask_scores,flush=True)
    (output/"mask-policy.json").write_text(json.dumps({"selected":selected_modes,"validation_iou":mask_scores},indent=2))
    cache_split("train", set(selected_modes.values()))

    def sample(split,row,old_mask=False,*,tight=False,mode=None):
        name,(x,y,w,h),label,_=row
        rgb=np.asarray(Image.open(root/split/name).convert("RGB"))
        part=label.split("_",1)[0]
        parsed=mask_for(name,mode or ("raw" if old_mask else selected_modes[part]))
        mask=parsed==(1 if part=="upper" else 2)
        if tight:
            owner=matched_predicted_garment(split,name,part,mask)
            if owner != row:
                mask=np.zeros_like(mask)
            return crop_visible_fabric(rgb,mask)
        return rgb[y:y+h,x:x+w],mask[y:y+h,x:x+w]

    class PredictedDataset(Dataset):
        def __init__(self,split):
            self.split=split
            self.data=[]
            self.missing_labels=[]
            for row in rows[split]:
                crop,mask=sample(split,row,tight=True)
                if mask.sum()<24:
                    self.missing_labels.append(row[2])
                else:
                    self.data.append((garment_tensor(crop,mask),labels.index(row[2])))
                if split=="train":
                    # Clean supervision counteracts noisy predicted masks and covers rare colors.
                    rgb,truth=garment(root,split,row)
                    if truth.sum()>=24:
                        self.data.append((garment_tensor(*crop_visible_fabric(rgb,truth)),labels.index(row[2])))
            summaries[split]["missing_garments"]=len(self.missing_labels)
        def __len__(self): return len(self.data)
        def __getitem__(self,i):
            x,y=self.data[i]
            if self.split=="train":
                if random.random()<.5:
                    x=x.flip(-1)
                # Small achromatic exposure variation preserves hue labels.
                if random.random()<.35:
                    x=x.clone()
                    visible=x[3]>.25
                    x[:3,visible]=((x[:3,visible]+1)*random.uniform(.90,1.10)-1).clamp(-1,1)
            return x,y
    train_data=PredictedDataset("train")
    valid_data=PredictedDataset("valid")
    if not train_data.data or not valid_data.data:
        raise RuntimeError('No nonempty predicted garment masks in train or validation')
    train_loader=DataLoader(train_data,batch_size=64,shuffle=True)
    valid_loader=DataLoader(valid_data,batch_size=64)
    counts=Counter(y for _,y in train_data.data)
    absent=[labels[i] for i in range(len(labels)) if not counts[i]]
    if absent:
        raise RuntimeError(f'No training masks for classes: {absent}')
    weights=torch.tensor([counts[i]**-.5 for i in range(len(labels))],device=device)
    model=color_model(len(labels)).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,eta_min=1e-5)
    history=[]
    best=-1
    @torch.inference_mode()
    def classify(net,crop,mask,label,*,tight=False):
        if not mask.any() or (tight and mask.sum()<24):
            return "unknown"
        part=label.split("_")[0]
        if tight:
            crop,mask=crop_visible_fabric(crop,mask)
        z=net(garment_tensor(crop,mask)[None].to(device))[0]
        z[torch.tensor([not l.startswith(part+"_") for l in labels],device=device)]=-1e4
        return labels[int(z.argmax())]
    valid_truth=[labels[y] for _,y in valid_data.data]+valid_data.missing_labels
    for epoch in range(epochs):
        train=color_epoch(model,train_loader,device,labels,weights,optimizer)
        valid=color_epoch(model,valid_loader,device,labels,weights)
        model.eval()
        with torch.inference_mode():
            valid_guess=[]
            for x,y in valid_loader:
                x,y=x.to(device),y.to(device)
                logits=model(x)
                upper=torch.tensor([label.startswith("upper_") for label in labels],device=device)
                logits=logits.masked_fill(upper[None]!=upper[y,None],-1e4)
                valid_guess.extend(labels[i] for i in logits.argmax(1).cpu().tolist())
        valid_guess.extend(["unknown"]*len(valid_data.missing_labels))
        valid["accuracy"]=float(np.mean(np.array(valid_truth)==valid_guess))
        valid["macro_f1"]=float(f1_score(valid_truth,valid_guess,labels=labels,average="macro",zero_division=0))
        history.append(dict(train=train,valid=valid))
        schedule.step()
        if valid["macro_f1"]>best:
            best=valid["macro_f1"]
            save_checkpoint(dict(model=model.state_dict(),labels=labels,epoch=epoch+1,preprocessing="tight_visible_mask_v1",mask_policy=selected_modes),output/"color_cnn_predicted_best.pth")
        if (epoch+1)%5 == 0 or epoch+1==epochs:
            save_stage_checkpoint(model,optimizer,schedule,output,"color_cnn_predicted",epoch+1,history,labels=labels,preprocessing="tight_visible_mask_v1",mask_policy=selected_modes)
        save_history(output,"cnn-training",history,["loss","accuracy","macro_f1"])
        print("CNN",epoch+1,history[-1],flush=True)
    saved=torch.load(output/"color_cnn_predicted_best.pth",map_location=device,weights_only=True)
    model.load_state_dict(saved["model"])
    model.eval()
    cache_split('test', set(selected_modes.values()) | {'raw','pre'})
    del segmenter,parser
    torch.cuda.empty_cache()
    predictions=[]
    for r in rows["test"]:
        crop,prior=sample("test",r,True)
        _,current=sample("test",r)
        _,pre_masked=sample("test",r,mode="pre")
        predicted_crop,predicted_mask=sample("test",r,tight=True)
        _,truthmask=garment(root,"test",r)
        predictions.append(dict(image=r[0],label=r[2],part=r[2].split("_")[0],
            old=classify(old_cnn,crop,prior,r[2]),
            body_mask_only=classify(old_cnn,crop,pre_masked,r[2]),
            new=classify(model,predicted_crop,predicted_mask,r[2],tight=True),
            old_iou=float((prior&truthmask).sum()/(prior|truthmask).sum()),
            new_iou=float((current&truthmask).sum()/(current|truthmask).sum()) if predicted_mask.any() else 0.0))
    summaries["test"]["missing_garments"]=sum(r["new"]=="unknown" for r in predictions)
    assert len(predictions)==480
    (output/"predictions.json").write_text(json.dumps(predictions,indent=2))
    report={"mask_policy":selected_modes,"validation_mask_iou":mask_scores,"protocol":"Same held-out CFPD garments. Old controls use GT boxes (oracle-assisted); new CNN uses one whole predicted part matched once to the garment owning at least 80% of its pixels, tight visible-mask crop, minimum 24 pixels. Other garments count as unknown. IoU measured within GT boxes. Missing predictions count as errors; validation loss on nonempty masks only.","coverage":summaries,"best_epoch":saved["epoch"],"test":{}}
    methods={"old":"Original SCHP + CNN","body_mask_only":"Whole person + old CNN","new":"Validation mask policy + hybrid CNN"}
    for part in ("upper","lower"):
        subset=[r for r in predictions if r["part"]==part]
        truth=np.array([r["label"] for r in subset])
        classes,counts=np.unique(truth,return_counts=True)
        scores={}
        fig,axes=plt.subplots(1,3,figsize=(19,8),sharey=True,layout="constrained")
        for j,(key,title) in enumerate(methods.items()):
            pred=np.array([r[key] for r in subset])
            accuracy=[float(np.mean(pred[truth==c]==c)) for c in classes]
            f1=f1_score(truth,pred,labels=classes,average=None,zero_division=0)
            precision=precision_score(truth,pred,labels=classes,average=None,zero_division=0)
            recall=recall_score(truth,pred,labels=classes,average=None,zero_division=0)
            scores[key]=dict(accuracy=float(np.mean(truth==pred)),macro_precision=float(precision.mean()),macro_recall=float(recall.mean()),macro_f1=float(f1.mean()),missing=int(np.sum(pred=="unknown")),classes={c:dict(support=int(n),accuracy=a,precision=float(p),recall=float(re),f1=float(f)) for c,n,a,p,re,f in zip(classes,counts,accuracy,precision,recall,f1)},confusion_labels=list(classes)+["unknown"],confusion_matrix=confusion_matrix(truth,pred,labels=list(classes)+["unknown"]).tolist())
            for ax,v in zip(axes,(precision,recall,f1)):
                ax.barh(np.arange(len(classes))+(j-1)*.25,np.array(v)*100,.23,label=title)
        axes[0].set(yticks=np.arange(len(classes)),yticklabels=classes)
        axes[0].invert_yaxis()
        for ax,title in zip(axes,("Per-color precision","Per-color accuracy / recall","Per-color F1")):
            ax.set(xlim=(0,100),xlabel="%",title=title);ax.grid(axis="x",alpha=.2)
        fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncols=3)
        fig.suptitle(f"CFPD test | {part} | {len(truth)} garments")
        fig.savefig(output/f"comparison-{part}.png",dpi=180)
        fig.savefig(output/f"comparison-{part}.pdf")
        plt.close(fig)
        report["test"][part]=dict(scores=scores,old_iou=float(np.mean([r["old_iou"] for r in subset])),new_iou=float(np.mean([r["new_iou"] for r in subset])))
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    for ax,(part,r) in zip(axes,report["test"].items()):
        for j,(key,title) in enumerate(methods.items()):
            bars=ax.bar(np.arange(4)+(j-1)*.25,[r["scores"][key][m]*100 for m in ("accuracy","macro_precision","macro_recall","macro_f1")],.23,label=title)
            ax.bar_label(bars,fmt="%.1f",padding=2)
        ax.set(title=part,ylim=(0,100),xticks=range(4),xticklabels=["Accuracy","Precision","Recall","F1"],ylabel="%")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncols=3)
    fig.savefig(output/"comparison.png",dpi=180)
    fig.savefig(output/"comparison.pdf")
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5),layout="constrained")
    for i,(key,title) in enumerate((("old_iou","SCHP"),("new_iou","Selected mask policy"))):
        bars=ax.bar(np.arange(2)+(i-.5)*.32,[100*r[key] for r in report["test"].values()],.3,label=title)
        ax.bar_label(bars,fmt="%.1f",padding=3)
    ax.set(xticks=[0,1],xticklabels=["Upper","Lower"],ylim=(0,100),ylabel="Mean garment IoU (%)")
    ax.legend()
    fig.savefig(output/"mask-iou.png",dpi=180)
    fig.savefig(output/"mask-iou.pdf")
    plt.close(fig)
    (output/"metrics.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
