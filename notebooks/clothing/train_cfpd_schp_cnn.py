"""CFPD garment parsing adaptation and masked-color CNN benchmark."""
import csv
import json
import random
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import cv2
import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import f1_score
from sklearn.neighbors import NearestCentroid
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

SIZE = 384
GROUPS = [[i for i in range(20) if i not in (5, 7, 9, 12)], [5, 7], [9, 12]]


def prepare_masks(archive, root):
    records, garments = {}, {}
    for split in ("train", "valid", "test"):
        data = json.loads((root / split / "_annotations.coco.json").read_text())
        names = {a["id"]: a["name"] for a in data["categories"]}
        images = {a["id"]: a["file_name"] for a in data["images"]}
        records[split] = list(images.values())
        garments[split] = {}
        for a in data["annotations"]:
            garments[split].setdefault(images[a["image_id"]], []).append(
                (tuple(a["bbox"]), names[a["category_id"]]))
    lookup = {name: split for split, names in records.items() for name in names}
    with ZipFile(archive) as z:
        mat = Path(z.extract("fashon_parsing_data.mat", root))
    examples = {s: [] for s in records}
    mask_dir = root / "masks"
    mask_dir.mkdir(exist_ok=True)
    with h5py.File(mat) as f:
        decode = lambda d: "".join(map(chr, d[:].flat))
        cats = [decode(f[r]) for r in f["all_category_name"][:].flat]
        colors = [decode(f[r]) for r in f["all_colors_name"][:].flat]
        for ref in f["fashion_dataset"][:].flat:
            row = f[ref]
            name = decode(row["img_name"])
            if name not in lookup:
                continue
            split = lookup[name]
            seg = row["segmentation"][:].T.astype(int)
            category = row["category_label"][:].ravel().astype(int)[seg]
            color = row["color_label"][:].ravel().astype(int)[seg]
            for fragment, garment in CFPD_MASK_CORRECTIONS.get(name, {}).items():
                category[category == cats.index(fragment)+1] = cats.index(garment)+1
            group = np.zeros(category.shape, np.uint8)
            targets = set(garments[split][name])
            for j, garment in enumerate(cats, 1):
                if garment not in GARMENTS:
                    continue
                mask = category == j
                y, x = np.where(mask)
                if not len(x):
                    continue
                part = GARMENTS[garment]
                group[mask] = 1 if part == "upper" else 2
                votes = np.bincount(color[mask], minlength=len(colors)+1)
                votes[:2] = 0
                if not votes.max():
                    continue
                label = part + "_" + colors[votes.argmax()-1]
                box = (int(x.min()), int(y.min()), int(np.ptp(x)+1), int(np.ptp(y)+1))
                if (box, label) in targets:
                    targets.remove((box, label))
                    examples[split].append((name, box, label, j))
            if targets:
                raise ValueError(f"Unmatched garments: {name}: {targets}")
            Image.fromarray(category.astype(np.uint8)).save(mask_dir / (name+".png"))
            Image.fromarray(group).save(mask_dir / (name+".group.png"))
    mat.unlink()
    assert all(len(examples[s]) == sum(map(len, garments[s].values())) for s in records)
    print("Garments", {s: len(v) for s,v in examples.items()}, flush=True)
    return records, examples


def affine(rgb, size):
    from model.SCHP.utils.transforms import get_affine_transform
    h, w = rgb.shape[:2]
    center = np.array([(w-1)/2, (h-1)/2], np.float32)
    scale = np.full(2, max(w-1,h-1), np.float32)
    trans = get_affine_transform(center, scale, 0, [size,size])
    image = cv2.warpAffine(rgb[:,:,::-1], trans, (size,size))
    image = (image.astype(np.float32)/255 - np.array([.406,.456,.485], np.float32)) / np.array([.225,.224,.229], np.float32)
    return torch.from_numpy(image.transpose(2,0,1).copy()), trans


class ParsingDataset(Dataset):
    def __init__(self, root, split, names):
        self.root, self.split, self.names = root, split, names

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        rgb = np.array(Image.open(self.root/self.split/name).convert("RGB"))
        mask = np.array(Image.open(self.root/"masks"/(name+".group.png")))
        x, trans = affine(rgb, SIZE)
        y = cv2.warpAffine(mask, trans, (SIZE,SIZE), flags=cv2.INTER_NEAREST, borderValue=255)
        y = torch.from_numpy(y.astype(np.int64))
        if self.split == "train" and random.random() < .5:
            x,y = x.flip(-1),y.flip(-1)
        return x,y


def grouped(logits):
    return torch.stack([logits[:, ids].logsumexp(dim=1) for ids in GROUPS], dim=1)


def parse_epoch(model, loader, device, optimizer=None, scaler=None):
    model.eval()  # Keep pretrained batch-normalization statistics fixed.
    confusion = torch.zeros(9, device=device)
    losses = []
    for x,y in loader:
        x,y = x.to(device),y.to(device)
        with torch.set_grad_enabled(optimizer is not None):
            with torch.autocast(device.type, enabled=device.type=="cuda", dtype=torch.bfloat16 if device.type=="cpu" else torch.float16):
                z = F.interpolate(grouped(model(x).float()), y.shape[-2:], mode="bilinear", align_corners=True)
                loss = F.cross_entropy(z,y,ignore_index=255,weight=z.new_tensor([.5,1,1]))
                valid = y != 255
                target = F.one_hot(y.masked_fill(~valid,0),3).permute(0,3,1,2)[:,1:].float()*valid[:,None]
                prob = z.softmax(1)[:,1:]*valid[:,None]
                dice = (2*(prob*target).sum((0,2,3))+1)/((prob+target).sum((0,2,3))+1)
                loss = loss + .5*(1-dice.mean())
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                scaler.step(optimizer)
                scaler.update()
        losses.append(float(loss.detach()))
        confusion += torch.bincount((3*y[valid]+z.detach().argmax(1)[valid]),minlength=9)
    c = confusion.reshape(3,3)
    iou = c.diag()/(c.sum(0)+c.sum(1)-c.diag()).clamp_min(1)
    return dict(loss=float(np.mean(losses)), upper_iou=float(iou[1]),lower_iou=float(iou[2]),miou=float(iou[1:].mean()))


def garment_tensor(crop, mask):
    if not mask.any():
        return torch.zeros(4,96,96)
    # Preserve original fabric colors; exclude other pixels before resizing.
    rgb = crop.astype(np.float32)/255
    weight = cv2.resize(mask.astype(np.float32),(96,96),interpolation=cv2.INTER_AREA)
    pixels = cv2.resize(rgb*mask[:,:,None],(96,96),interpolation=cv2.INTER_AREA)
    pixels = np.divide(pixels, np.maximum(weight[:,:,None],1e-6))
    pixels = (pixels-.5)*2*(weight[:,:,None]>.25)
    return torch.from_numpy(np.concatenate([pixels,weight[:,:,None]],axis=2).transpose(2,0,1).copy())


def garment(root, split, row):
    name, (x,y,w,h), label, j = row
    region = np.s_[y:y+h,x:x+w]
    rgb = np.asarray(Image.open(root/split/name).convert("RGB"))[region]
    mask = np.asarray(Image.open(root/"masks"/(name+".png")))[region]==j
    return rgb, mask


class ColorDataset(Dataset):
    def __init__(self, root, split, rows, labels):
        self.root,self.split,self.rows,self.labels=root,split,rows,labels

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,index):
        row=self.rows[index]
        crop,mask=garment(self.root,self.split,row)
        x=garment_tensor(crop,mask)
        if self.split=="train" and random.random()<.5:
            x=x.flip(-1)
        return x,self.labels.index(row[2])


def color_model(n):
    layers=[]
    channels=4
    for width in (32,64,96,128):
        layers += [nn.Conv2d(channels,width,3,padding=1,bias=False),nn.BatchNorm2d(width),nn.ReLU(),nn.MaxPool2d(2)]
        channels=width
    return nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(.2),nn.Linear(channels,n))


def color_epoch(model, loader, device, labels, weights, optimizer=None):
    model.train(optimizer is not None)
    truth, pred, losses=[],[],[]
    upper=torch.tensor([s.startswith("upper_") for s in labels],device=device)
    for x,y in loader:
        x,y=x.to(device),y.to(device)
        with torch.set_grad_enabled(optimizer is not None):
            z=model(x).masked_fill(upper[None]!=upper[y,None],-1e4)
            loss=F.cross_entropy(z,y,weight=weights)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        truth.extend(y.cpu().tolist())
        pred.extend(z.detach().argmax(1).cpu().tolist())
        losses.append(float(loss.detach()))
    return dict(loss=float(np.mean(losses)), accuracy=float(np.mean(np.array(truth)==pred)),
                macro_f1=float(f1_score(truth,pred,labels=list(range(len(labels))),average="macro",zero_division=0)))


@torch.inference_mode()
def predict_mask(parser, rgb, device, adapted):
    if not adapted:
        raw=np.asarray(parser(Image.fromarray(rgb[:,:,::-1])))
        return np.select([np.isin(raw,GROUPS[1]),np.isin(raw,GROUPS[2])],[1,2],default=0)
    x,trans=affine(rgb,SIZE)
    z=grouped(parser.model(x[None].to(device)).float())
    z=F.interpolate(z,(SIZE,SIZE),mode="bilinear",align_corners=True)[0].permute(1,2,0).cpu().numpy()
    h,w=rgb.shape[:2]
    return cv2.warpAffine(z,cv2.invertAffineTransform(trans),(w,h)).argmax(2)


def save_history(output,name,history,keys):
    (output/(name+".json")).write_text(json.dumps(history,indent=2))
    fig,axes=plt.subplots(1,len(keys),figsize=(5*len(keys),4),layout="constrained")
    for ax,key in zip(np.atleast_1d(axes),keys):
        for phase in ("train","valid"):
            ax.plot(range(1,len(history)+1),[r[phase][key] for r in history],label=phase,marker=".")
        ax.set(title=key,xlabel="Epoch")
        ax.grid(alpha=.2)
        ax.legend()
    fig.savefig(output/(name+".png"),dpi=160)
    fig.savefig(output/(name+".pdf"))
    plt.close(fig)


def save_checkpoint(payload, path):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def save_stage_checkpoint(model, optimizer, schedule, output, prefix, epoch, history, **extra):
    payload = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                   scheduler=schedule.state_dict(), epoch=epoch, history=history, **extra)
    save_checkpoint(payload, output / f"{prefix}_epoch_{epoch}.pth")


def run_training(archive,root,output,weight,seg_epochs=10,cnn_epochs=30, *, evaluate_test=True):
    from model.SCHP import SCHP
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cv2.setNumThreads(1)
    records,rows=prepare_masks(archive,root)
    output.mkdir(exist_ok=True,parents=True)
    parser=SCHP(str(weight),device)
    assert [parser.label[i] for i in (5,7,9,12)] == ["Upper-clothes", "Coat", "Pants", "Skirt"]
    model=parser.model
    # Cache original predictions before updating any weights.
    if evaluate_test:
        for name in records["test"]:
            rgb=np.asarray(Image.open(root/"test"/name).convert("RGB"))
            np.save(root/"masks"/(name+".pre.npy"),predict_mask(parser,rgb,device,False))
    for name,param in model.named_parameters():
        param.requires_grad_(name.startswith(("context_encoding.","decoder.","edge.","fushion.")))
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=3e-5)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,seg_epochs,eta_min=3e-6)
    loaders={s:DataLoader(ParsingDataset(root,s,records[s]),batch_size=2,shuffle=s=="train",num_workers=2) for s in ("train","valid")}
    scaler=torch.amp.GradScaler(device.type, enabled=device.type=='cuda')
    history=[]
    best=-1
    for epoch in range(seg_epochs):
        train=parse_epoch(model,loaders["train"],device,optimizer,scaler)
        valid=parse_epoch(model,loaders["valid"],device)
        history.append(dict(train=train,valid=valid))
        schedule.step()
        if valid["miou"]>best:
            best=valid["miou"]
            save_checkpoint(model.state_dict(),output/"schp_best.pth")
            (output/"schp-best.json").write_text(json.dumps({"epoch":epoch+1,"validation_miou":best}))
        if (epoch+1)%5==0 or epoch+1==seg_epochs:
            save_stage_checkpoint(model,optimizer,schedule,output,"schp",epoch+1,history,scaler=scaler.state_dict())
        save_history(output,"schp-training",history,["loss","miou","upper_iou","lower_iou"])
        print("SCHP",epoch+1,history[-1],flush=True)
    model.load_state_dict(torch.load(output/"schp_best.pth",map_location=device))
    model.eval()
    labels=sorted({r[2] for r in rows["train"]})
    counts=Counter(r[2] for r in rows["train"])
    weights=torch.tensor([1/np.sqrt(counts[s]) for s in labels],device=device,dtype=torch.float32)
    cnn=color_model(len(labels)).to(device)
    optimizer=torch.optim.AdamW(cnn.parameters(),lr=3e-4)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,cnn_epochs,eta_min=1e-5)
    loaders={s:DataLoader(ColorDataset(root,s,rows[s],labels),batch_size=64,shuffle=s=="train",num_workers=2) for s in ("train","valid")}
    history=[]
    best=-1
    for epoch in range(cnn_epochs):
        train=color_epoch(cnn,loaders["train"],device,labels,weights,optimizer)
        valid=color_epoch(cnn,loaders["valid"],device,labels,weights)
        history.append(dict(train=train,valid=valid))
        schedule.step()
        if valid["macro_f1"]>best:
            best=valid["macro_f1"]
            save_checkpoint(dict(model=cnn.state_dict(),labels=labels,epoch=epoch+1),output/"color_cnn_best.pth")
        if (epoch+1)%5==0 or epoch+1==cnn_epochs:
            save_stage_checkpoint(cnn,optimizer,schedule,output,"color_cnn",epoch+1,history,labels=labels)
        save_history(output,"cnn-training",history,["loss","accuracy","macro_f1"])
        print("CNN",epoch+1,history[-1],flush=True)
    cnn.load_state_dict(torch.load(output/"color_cnn_best.pth",map_location=device)["model"])
    cnn.eval()
    if evaluate_test:
        evaluate(parser,cnn,device,root,rows,records,labels,output)


def evaluate(parser,cnn,device,root,rows,records,labels,output):
    methods=["Crop LAB","Pretrained SCHP LAB","Fine-tuned SCHP LAB","Fine-tuned SCHP CNN","GT mask CNN"]
    lab={}
    for part in ("upper","lower"):
        examples=[r for r in rows["train"] if r[2].startswith(part)]
        lab[part]=NearestCentroid().fit([lab_feature(garment(root,"train",r)[0].reshape(-1,3)) for r in examples],[r[2] for r in examples])
    predictions=[]
    by_image={}
    for r in rows["test"]:
        by_image.setdefault(r[0],[]).append(r)
    for name in records["test"]:
        rgb=np.asarray(Image.open(root/"test"/name).convert("RGB"))
        before=np.load(root/"masks"/(name+".pre.npy"))
        after=predict_mask(parser,rgb,device,True)
        for r in by_image[name]:
            _,(x,y,w,h),label,_=r
            crop,truth=garment(root,"test",r)
            part=label.split("_")[0]
            group=1 if part=="upper" else 2
            old=before[y:y+h,x:x+w]==group
            new=after[y:y+h,x:x+w]==group
            def lab_predict(mask):
                return str(lab[part].predict([lab_feature(crop[mask])])[0]) if mask.any() else "unknown"
            def cnn_predict(mask):
                if not mask.any():
                    return "unknown"
                with torch.inference_mode():
                    z=cnn(garment_tensor(crop,mask)[None].to(device))[0]
                    z[torch.tensor([not s.startswith(part+"_") for s in labels],device=device)]=-1e4
                    return labels[int(z.argmax())]
            scores=[lab_predict(np.ones(truth.shape,bool)),lab_predict(old),lab_predict(new),cnn_predict(new),cnn_predict(truth)]
            predictions.append(dict(image=name,label=label,part=part,old_iou=float((old&truth).sum()/(old|truth).sum()),new_iou=float((new&truth).sum()/(new|truth).sum()),**dict(zip(methods,scores))))
    with (output/"predictions.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=predictions[0].keys());writer.writeheader();writer.writerows(predictions)
    report={}
    for part in ("upper","lower"):
        subset=[r for r in predictions if r["part"]==part]
        truth=np.array([r["label"] for r in subset])
        classes,counts=np.unique(truth,return_counts=True)
        report[part]={"mask_iou_before":float(np.mean([r["old_iou"] for r in subset])),"mask_iou_after":float(np.mean([r["new_iou"] for r in subset])),"methods":{}}
        fig,axes=plt.subplots(1,2,figsize=(16,10),sharey=True,layout="constrained")
        for j,method in enumerate(methods):
            pred=np.array([r[method] for r in subset])
            acc=np.array([np.mean(pred[truth==c]==c) for c in classes])
            f1=f1_score(truth,pred,labels=classes,average=None,zero_division=0)
            report[part]["methods"][method]=dict(accuracy=float(np.mean(pred==truth)),macro_f1=float(f1.mean()),missing=int(np.sum(pred=="unknown")),classes={c:dict(support=int(n),accuracy=float(a),f1=float(f)) for c,n,a,f in zip(classes,counts,acc,f1)})
            for ax,values in zip(axes,(acc,f1)):
                ax.barh(np.arange(len(classes))+(j-2)*.16,values*100,height=.15,label=method)
        for ax,title in zip(axes,("Per-color accuracy (recall)","Per-color F1")):
            ax.set(title=title,xlabel="%",xlim=(0,100));ax.grid(axis="x",alpha=.2)
        axes[0].set(yticks=np.arange(len(classes)),yticklabels=[f"{c} (n={n})" for c,n in zip(classes,counts)])
        axes[0].invert_yaxis()
        fig.suptitle(f"CFPD held-out test | {part} | {len(truth)} garments")
        axes[1].legend(loc="lower right")
        fig.savefig(output/f"comparison-{part}.png",dpi=180)
        fig.savefig(output/f"comparison-{part}.pdf")
        plt.close(fig)
    (output/"metrics.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
