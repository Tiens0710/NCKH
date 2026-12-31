"""Fine-tune the Campus Trace People checkpoint; evaluate on an unseen MOT17 video."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from rfdetr import RFDETR, RFDETRMedium

SPLITS = {"train": ("04", 2), "valid": ("09", 3), "test": ("02", 1)}
CONFIDENCE = IOU = .50
START_HASH = "4b3785a3b40f91e7d5936391f84a2659090c4199d11c4fd7f25fd37b2d74740a"
COCO_HASH = "749ff6071828aaffac63e204c4f4135ed3d6cdae4d702e086c360edc3b5768c8"
EPOCHS = 30


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def locate(inp, sequence):
    matches = sorted(inp.rglob(f"MOT17-{sequence}-SDP/gt/gt.txt"))
    candidates = [p.parent.parent for p in matches if (p.parent.parent / "img1").is_dir()]
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one annotated MOT17-{sequence}-SDP, found {candidates}")
    return candidates[0]


def prepare(inp, root):
    roster = {}
    all_hashes = set()
    for split, (sequence, stride) in SPLITS.items():
        source = locate(inp, sequence)
        label_path = source / "gt/gt.txt"
        labels = defaultdict(list)
        for line in label_path.read_text().splitlines():
            frame, _, x, y, w, h, marked, category, visibility = map(float, line.split(",")[:9])
            if w > 0 and h > 0:
                labels[int(frame)].append((x-1, y-1, w, h, int(marked) == 1 and int(category) == 1))
        output = root / split
        output.mkdir(parents=True, exist_ok=True)
        images, annotations = [], []
        hashes = set()
        files = sorted((source / "img1").glob("*.jpg"))[::stride]
        assert files, source
        for file in files:
            filename = file.name
            image_id = int(file.stem)
            with Image.open(file) as image:
                width, height = image.size
            boxes, ignore = [], []
            for x, y, w, h, person in labels[image_id]:
                left, top, right, bottom = np.clip([x, y, x+w, y+h], 0, [width,height,width,height]).tolist()
                if right > left and bottom > top:
                    (boxes if person else ignore).append([left, top, right-left, bottom-top])
            images.append(dict(id=image_id, file_name=filename, width=width, height=height, ignore=ignore))
            for x, y, w, h in boxes:
                annotations.append(dict(id=len(annotations)+1, image_id=image_id, category_id=1,
                                        bbox=[x,y,w,h], area=w*h, iscrowd=0))
            hashes.add(digest(file))
            if not (output / filename).exists():
                try:
                    (output / filename).symlink_to(file)
                except OSError:
                    shutil.copyfile(file, output / filename)
        assert not hashes.intersection(all_hashes), "Duplicate frame across splits"
        all_hashes.update(hashes)
        assert annotations, source
        coco = dict(images=images, annotations=annotations, categories=[dict(id=1, name="person", supercategory="person")])
        (output / "_annotations.coco.json").write_text(json.dumps(coco))
        roster[split] = dict(sequence=source.name, images=len(images), boxes=len(annotations), stride=stride,
                             annotation_sha256=digest(label_path))
        print(split, roster[split], flush=True)
    return roster


def overlap(box, boxes):
    inter = np.maximum(0, np.minimum(box[2:], boxes[:,2:])-np.maximum(box[:2],boxes[:,:2])).prod(axis=1)
    union = np.prod(box[2:]-box[:2]) + (boxes[:,2:]-boxes[:,:2]).prod(axis=1) - inter
    return inter / np.maximum(union, 1e-9)


def evaluate(weights, test, device, *, coco_baseline=False):
    if coco_baseline:
        model = RFDETRMedium(device=device, resolution=576)
        weights = Path(model.model_config.pretrain_weights)
        if digest(weights) != COCO_HASH:
            raise RuntimeError("Unexpected RF-DETR Medium COCO baseline weights")
    else:
        model = RFDETR.from_checkpoint(weights, device=device, resolution=576)
        if model.class_names != ["person"]:
            raise RuntimeError("Expected a one-class People checkpoint")
    model.inference(compile=False)
    coco = json.loads((test / "_annotations.coco.json").read_text())
    gt = defaultdict(list)
    for a in coco["annotations"]:
        x,y,w,h = a["bbox"]
        gt[a["image_id"]].append([x,y,x+w,y+h])
    rows = []
    for index, record in enumerate(coco["images"], 1):
        with Image.open(test / record["file_name"]) as image:
            pred = model.predict(image.convert("RGB"),
                                 threshold=float(np.nextafter(np.float32(CONFIDENCE), np.float32(0))))
        person = (np.asarray(pred.data["class_name"]) == "person") & (pred.confidence >= CONFIDENCE)
        pred = pred[person]
        boxes = np.asarray(gt[record["id"]], dtype=float).reshape(-1,4)
        ignore = np.asarray(record["ignore"], dtype=float).reshape(-1,4)
        ignore[:,2:] += ignore[:,:2]
        used, fp, ignored = set(), 0, 0
        for i in np.argsort(-pred.confidence, kind="stable"):
            candidate = pred.xyxy[i]
            ious = overlap(candidate, boxes)
            match = next((j for j in np.argsort(-ious, kind="stable") if ious[j] >= IOU and j not in used), None)
            if match is not None:
                used.add(match)
            elif not np.any(ious >= IOU) and np.any(overlap(candidate, ignore) >= IOU):
                ignored += 1
            else:
                fp += 1
        rows.append(dict(frame=record["id"], tp=len(used), fp=fp, fn=len(boxes)-len(used), ignored=ignored))
        if index % 100 == 0:
            print(weights.name, "test", index, "/", len(coco["images"]), flush=True)
    tp, fp, fn, ignored = (sum(r[key] for r in rows) for key in ("tp","fp","fn","ignored"))
    return dict(tp=tp, fp=fp, fn=fn, ignored=ignored, precision=tp/max(1,tp+fp), recall=tp/max(1,tp+fn),
                f1=2*tp/max(1,2*tp+fp+fn), detection_jaccard=tp/max(1,tp+fp+fn), frames=rows,
                checkpoint_sha256=digest(weights))


def chart(results, output):
    keys = ("precision", "recall", "f1", "detection_jaccard")
    x = np.arange(len(keys))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for model, shift, label in (
        ("before", -.25, "PRW + P-DESTRE"),
        ("after", 0, "Fine-tuned on MOT17"),
        ("coco", .25, "COCO baseline"),
    ):
        result = results[model]
        for ax, metrics, positions in [(axes[0],keys,x), (axes[1],("tp","fp","fn"),np.arange(3))]:
            values = [result[k]*(100 if ax is axes[0] else 1) for k in metrics]
            bars = ax.bar(positions+shift, values, .24, label=label)
            ax.bar_label(bars, labels=[f"{v:.1f}%" if ax is axes[0] else str(v) for v in values], fontsize=8)
    axes[0].set(xticks=x, xticklabels=["Precision","Recall","F1","TP/(TP+FP+FN)"], ylim=(0,116), ylabel="%")
    axes[1].set(xticks=np.arange(3), xticklabels=["Matched","False positives","Missed"])
    axes[1].margins(y=.15)
    axes[0].legend(loc="upper center", ncol=1, frameon=False, fontsize=8)
    fig.suptitle("RF-DETR People | separate MOT17-02 clip | confidence 0.50, IoU 0.50")
    fig.savefig(output / "comparison.png", dpi=170)
    plt.close(fig)


def main():
    inp = Path("/kaggle/input")
    root = Path("/kaggle/temp/mot17-fixed")
    output = Path("/kaggle/working/people-fixed-camera")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "results.json").exists() or any(output.glob("*.pth")):
        raise RuntimeError("Choose a fresh output directory before starting a new training run")
    choices = [p for p in inp.rglob("checkpoint_best_total.pth") if "20261216-133533-2e2bed" in p.parts]
    assert len(choices) == 1 and digest(choices[0]) == START_HASH, choices
    original = choices[0]
    assert torch.cuda.is_available(), "Kaggle GPU is required"
    torch.set_num_threads(2)
    results = dict(confidence=CONFIDENCE, iou=IOU, roster=prepare(inp,root), epochs=EPOCHS,
                   start_checkpoint=dict(path=str(original), sha256=START_HASH,
                                         run="20261216-133533-2e2bed"),
                   selection="validation mAP on MOT17-09; test MOT17-02 after training",
                   gpu=torch.cuda.get_device_name(0))
    path = output / "results.json"
    path.write_text(json.dumps(results, indent=2))
    model = RFDETR.from_checkpoint(original, device="cuda", resolution=576)
    assert model.class_names == ["person"]
    assert Path(model.model_config.pretrain_weights).resolve() == original.resolve()
    model.train(dataset_dir=str(root), dataset_file="roboflow", output_dir=str(output),
                epochs=EPOCHS, batch_size=2, grad_accum_steps=4, lr=5e-5, lr_encoder=5e-6,
                num_workers=2, devices=1, seed=42, warmup_epochs=.5, multi_scale=False,
                amp_dtype="fp16", use_ema=True, skip_best_epochs=0, checkpoint_interval=2,
                early_stopping=False, run_test=False, tensorboard=False,
                wandb=False, compute_val_loss=True)
    del model
    torch.cuda.empty_cache()
    best = output / "checkpoint_best_total.pth"
    assert best.is_file() and best.stat().st_size > 1_000_000, best
    assert digest(best) != START_HASH
    print("CHECKPOINT VERIFIED", digest(best), flush=True)
    for name, weight in (("before", original), ("after", best)):
        results[name] = evaluate(weight, root / "test", "cuda")
        path.write_text(json.dumps(results, indent=2))
        torch.cuda.empty_cache()
    results["coco"] = evaluate(None, root / "test", "cuda", coco_baseline=True)
    path.write_text(json.dumps(results, indent=2))
    chart(results, output)
    print("COMPLETE", [{k:v for k,v in results[n].items() if k!="frames"} for n in ("before","after","coco")], flush=True)


if __name__ == "__main__":
    main()
