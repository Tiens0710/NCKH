"""Compare garment masks and color estimates on saved campus person tracks."""
import json
from pathlib import Path
import sys
import hashlib
import subprocess
import cv2
import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt
from torch import nn
from torch.nn import functional as F

ROOT = Path("/kaggle/input")
WORK = Path("/kaggle/temp/cfpd-schp")
OUT = Path("/kaggle/working/campus-schp-cnn")
OUT.mkdir(parents=True, exist_ok=True)

def locate(name, local=None):
    if local is not None and local.is_file():
        return local
    hits = sorted(ROOT.rglob(name))
    if len(hits) != 1:
        raise RuntimeError(f"Expected one {name}; found {hits}. Attach the saved training output and campus inputs.")
    return hits[0]

def test_campus():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "Enable GPU T4"
    checkpoint_dir = Path("/kaggle/working/cfpd-schp")
    seg = locate("schp_best.pth", checkpoint_dir/"schp_best.pth")
    color = locate("color_cnn_best.pth", checkpoint_dir/"color_cnn_best.pth")
    video = locate("CAM-1-raw.mp4")
    tracks_path = locate("tracks.json", video.parent/"tracks.json")
    base = "https://huggingface.co/spaces/zhengchong/CatVTON/resolve/24a6952918a8c6168b89ae32ad61e7e447e3987b/"
    for name in ("__init__.py","networks/__init__.py","networks/AugmentCE2P.py","utils/transforms.py"):
        relative = "model/SCHP/" + name
        path = WORK/relative
        if not path.is_file():
            path.parent.mkdir(parents=True,exist_ok=True)
            subprocess.run(["curl","-fLsS","--retry","3",base+relative,"-o",str(path)],check=True)
    (WORK/"model/__init__.py").touch()
    sys.path.insert(0,str(WORK))
    from model.SCHP import SCHP
    weight = WORK/"exp-schp-201908261155-lip.pth"
    if not weight.is_file():
        subprocess.run(["curl","-fLsS","--retry","3","https://huggingface.co/zhengchong/CatVTON/resolve/main/SCHP/"+weight.name,"-o",str(weight)],check=True)
    with weight.open("rb") as handle:
        assert hashlib.file_digest(handle,"sha256").hexdigest() == "24fa3254ceeb74c8435458994a64b522fb439a3635b7b86ff470457e0413da00"
    before = SCHP(str(weight),device)
    after = SCHP(str(weight),device)
    after.model.load_state_dict(torch.load(seg,map_location="cpu",weights_only=True),strict=True)
    after.model.eval()
    saved = torch.load(color,map_location="cpu",weights_only=True)
    labels = saved["labels"]
    assert saved["epoch"] == 30, saved["epoch"]
    cnn = color_model(len(labels)).to(device)
    cnn.load_state_dict(saved["model"],strict=True)
    cnn.eval()

    def classify(rgb, mask, part):
        if not mask.any():
            return "unknown",None
        ys,xs=np.where(mask)
        region=np.s_[ys.min():ys.max()+1,xs.min():xs.max()+1]
        with torch.inference_mode():
            logits=cnn(garment_tensor(rgb[region],mask[region])[None].to(device))[0]
            logits[torch.tensor([not label.startswith(part+"_") for label in labels],device=device)]=-1e4
            prob=logits.softmax(0)
            index=int(prob.argmax())
        return labels[index].split("_",1)[1],float(prob[index])

    tracks=json.loads(tracks_path.read_text())
    capture=cv2.VideoCapture(str(video))
    assert capture.isOpened()
    frames={int(r["frame"]):r for r in tracks["frames"]}
    records=[]
    examples=[]
    # Choose each track's largest visible crop for representative comparisons.
    best={}
    for row in frames.values():
        for p in row["people"]:
            x1,y1,x2,y2=p["box"]
            score=(x2-x1)*(y2-y1)
            if p["id"] not in best or score>best[p["id"]][0]:
                best[p["id"]]=(score,row["frame"])
    selected={(tid,frame) for tid,(_,frame) in sorted(best.items(),key=lambda x:-x[1][0])[:12]}
    frame_idx=0
    try:
        while True:
            ok,frame=capture.read()
            if not ok:
                break
            row=frames.get(frame_idx)
            if row is None:
                frame_idx+=1
                continue
            assert frame.shape[:2]==(tracks["height"],tracks["width"])
            for person in row["people"]:
                x1,y1,x2,y2=person["box"]
                x1,y1=max(0,int(np.floor(x1))),max(0,int(np.floor(y1)))
                x2,y2=min(frame.shape[1],int(np.ceil(x2))),min(frame.shape[0],int(np.ceil(y2)))
                crop=frame[y1:y2,x1:x2]
                if min(crop.shape[:2],default=0)<4:
                    continue
                rgb=cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)
                old=predict_mask(before,rgb,device,False)
                new=predict_mask(after,rgb,device,True)
                baseline=estimate_clothing_colors(frame,person["box"],enhance_low_light=True)
                r=dict(frame=frame_idx,seconds=row["seconds"],track=person["id"],box=[x1,y1,x2,y2])
                for part,idx in (("upper",1),("lower",2)):
                    r[part]={"crop_lab":baseline[part]["name"],
                             "pretrained_mask_lab":dominant_color(crop,mask=old==idx)["name"],
                             "finetuned_mask_lab":dominant_color(crop,mask=new==idx)["name"],
                             "finetuned_cnn":classify(rgb,new==idx,part)[0],
                             "old_pixels":int((old==idx).sum()),"new_pixels":int((new==idx).sum())}
                records.append(r)
                if (person["id"],frame_idx) in selected:
                    examples.append((rgb,old,new,r))
            if frame_idx%25==0:
                print("Processed",frame_idx,"frames",len(records),"person crops",flush=True)
            frame_idx+=1
    finally:
        capture.release()
    assert examples and records
    (OUT/"predictions.json").write_text(json.dumps(records,indent=2))
    (OUT/"checkpoint_hashes.json").write_text(json.dumps({p.name:hashlib.file_digest(p.open("rb"),"sha256").hexdigest() for p in (seg,color)},indent=2))
    for start in range(0,len(examples),4):
        batch=examples[start:start+4]
        fig,axes=plt.subplots(len(batch),4,figsize=(12,3.4*len(batch)),squeeze=False,layout="constrained")
        for axs,(rgb,old,new,r) in zip(axes,batch):
            def overlay(mask):
                display=rgb.copy()
                for i,c in ((1,(0,205,230)),(2,(245,140,45))):
                    display[mask==i]=(display[mask==i]*.4+np.array(c)*.6).astype(np.uint8)
                return display
            def title(method):
                return "Top: "+r["upper"][method]+" | Bottom: "+r["lower"][method]
            for ax,img,label in zip(axs,(rgb,overlay(old),overlay(new),overlay(new)),
                    (f'Track {r["track"]} | {r["seconds"]:.1f}s\n'+title("crop_lab"),
                    "Pretrained SCHP + LAB\n"+title("pretrained_mask_lab"),
                    "Fine-tuned SCHP + LAB\n"+title("finetuned_mask_lab"),
                    "Fine-tuned SCHP + CNN\n"+title("finetuned_cnn"))):
                ax.imshow(img);ax.set_title(label,fontsize=9);ax.axis("off")
        fig.suptitle("Campus P-DESTRE | cyan: upper clothing, orange: lower clothing",weight="bold")
        target=OUT/f"comparison-{start//4+1:02d}.png"
        fig.savefig(target,dpi=180)
        plt.show()
        plt.close(fig)
    print("COMPLETE",len(records),"person crops;",len(examples),"visual comparisons",flush=True)

test_campus()
