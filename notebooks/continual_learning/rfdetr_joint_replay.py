"""Compare joint RF-DETR training and checkpoint initialization with replay."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil

CLASSES = {1: "person", 2: "face", 3: "upper_clothing", 4: "lower_clothing"}
SPLITS = ("train", "valid", "test")
ANNOTATIONS = "_annotations.coco.json"


def read_split(root, split, seen):
    folder = root / split
    path = folder / ANNOTATIONS
    payload = json.loads(path.read_text(encoding="utf-8"))
    if len(payload["categories"]) != len(CLASSES) or {row["id"]: row["name"] for row in payload["categories"]} != CLASSES:
        raise ValueError(f"{path}: expected categories {CLASSES}")
    images = {}
    paths = set()
    for row in payload["images"]:
        image = (folder / row["file_name"]).resolve()
        if not image.is_relative_to(folder.resolve()) or not image.is_file():
            raise ValueError(f"{path}: missing image or invalid path {row['file_name']}")
        if row["id"] in images or image in paths:
            raise ValueError(f"{path}: duplicate image ID or path {row['id']}")
        paths.add(image)
        if row.get("domain") not in {"old", "new"} or row.get("labels_reviewed") is not True:
            raise ValueError(f"{path}: each image needs domain=old/new and labels_reviewed=true")
        group = row.get("group_id")
        if not isinstance(group, str) or not group.strip():
            raise ValueError(f"{path}: each image needs a sequence-level group_id")
        with image.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        for key in (("image", digest), ("group", group)):
            if seen.setdefault(key, split) != split:
                raise ValueError(f"{path}: {key[0]} overlaps {seen[key]} split")
        images[row["id"]] = row
    counts = Counter()
    annotation_ids = set()
    for box in payload["annotations"]:
        image = images.get(box["image_id"])
        category = box["category_id"]
        if image is None or category not in CLASSES or box["id"] in annotation_ids:
            raise ValueError(f"{path}: invalid image, category or duplicate annotation ID")
        annotation_ids.add(box["id"])
        x, y, w, h = box["bbox"]
        if (not all(math.isfinite(v) for v in (x, y, w, h)) or min(x, y) < 0
                or min(w, h) <= 0 or x + w > image["width"] or y + h > image["height"]):
            raise ValueError(f"{path}: box {box['id']} exceeds image bounds or has invalid size")
        if not math.isfinite(box["area"]) or box["area"] <= 0 or box.get("iscrowd") not in (0, 1):
            raise ValueError(f"{path}: box {box['id']} needs positive area and iscrowd=0/1")
        if not box.get("iscrowd", 0):
            counts[category] += 1
    if set(counts) != set(CLASSES):
        raise ValueError(f"{path}: each class needs non-crowd labels")
    print(f"AUDIT | {split} | {len(images)} images | {dict(counts)}", flush=True)
    return payload


def build_replay(root, output, datasets, fraction, seed):
    train = datasets["train"]
    old = [image for image in train["images"] if image["domain"] == "old"]
    new = [image for image in train["images"] if image["domain"] == "new"]
    if not old or not new:
        raise ValueError("Replay requires both old and new domain images in train")
    sampled = random.Random(seed).sample(old, max(1, math.ceil(len(old) * fraction)))
    images = sorted(sampled + new, key=lambda row: row["id"])
    ids = {row["id"] for row in images}
    annotations = [row for row in train["annotations"] if row["image_id"] in ids]
    if {row["category_id"] for row in annotations if not row.get("iscrowd", 0)} != set(CLASSES):
        raise ValueError("Replay subset lacks class coverage. Increase --replay-fraction.")
    for split in SPLITS:
        folder = output / split
        folder.mkdir(parents=True)
        data = {**train, "images": images, "annotations": annotations} if split == "train" else datasets[split]
        for row in data["images"]:
            source = root / split / row["file_name"]
            link = folder / row["file_name"]
            link.parent.mkdir(parents=True, exist_ok=True)
            # Hardlinks keep the dataset portable across Kaggle/Linux and Windows.
            try:
                os.link(source, link)
            except OSError:
                shutil.copyfile(source, link)
        (folder / ANNOTATIONS).write_text(json.dumps(data), encoding="utf-8")
    print(f"REPLAY | {len(sampled)}/{len(old)} old + {len(new)} new images", flush=True)


def train(root, output, epochs, seed, initial_weights=None):
    from rfdetr import RFDETRMedium

    options = {"pretrain_weights": str(initial_weights)} if initial_weights else {}
    model = RFDETRMedium(device="cuda", num_classes=len(CLASSES), **options)
    model.train(dataset_dir=str(root), output_dir=str(output), epochs=epochs,
                batch_size=2, grad_accum_steps=8, lr=1e-4, lr_encoder=1e-5,
                lr_scheduler="step", warmup_epochs=.2, amp_dtype="fp16",
                num_workers=0, seed=seed, multi_scale=False, run_test=False,
                wandb=False, tensorboard=False, eval_max_dets=100)
    best = output / "checkpoint_best_total.pth"
    if not best.is_file():
        raise RuntimeError(f"No best weights exported at {best}")
    return best


def train_stage1(root, output, epochs, seed, person_weights):
    import torch
    from pytorch_lightning import Callback, seed_everything
    from rfdetr.config import RFDETRMediumConfig, TrainConfig
    from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer

    class SaveInitialWeights(Callback):
        def on_train_start(self, trainer, module):
            if trainer.is_global_zero:
                path = output / "stage1-w0.pth"
                temporary = path.with_suffix(".tmp")
                torch.save({"model": module.model.state_dict(),
                            "class_names": list(CLASSES.values())}, temporary)
                temporary.replace(path)
                print(f"STAGE 1 | W0 saved to {path}", flush=True)

    seed_everything(seed, workers=True)
    model_config = RFDETRMediumConfig(device="cuda", num_classes=len(CLASSES),
                                     pretrain_weights=str(person_weights))
    config = TrainConfig(dataset_dir=str(root), output_dir=str(output / "joint"),
                         dataset_file="roboflow", epochs=epochs,
                         batch_size=2, grad_accum_steps=8, lr=1e-4, lr_encoder=1e-5,
                         lr_scheduler="step", warmup_epochs=.2, amp_dtype="fp16",
                         num_workers=0, seed=seed, multi_scale=False, run_test=False,
                         wandb=False, tensorboard=False, eval_max_dets=100)
    module = RFDETRModelModule(model_config, config)
    data = RFDETRDataModule(model_config, config)
    trainer = build_trainer(config, model_config, accelerator="gpu", devices=1,
                            precision="16-mixed", num_sanity_val_steps=0)
    trainer.callbacks.append(SaveInitialWeights())
    trainer.fit(module, data)
    best = output / "joint" / "checkpoint_best_total.pth"
    initial = torch.load(output / "stage1-w0.pth", map_location="cpu", weights_only=True)["model"]
    final = torch.load(best, map_location="cpu", weights_only=False)["model"]
    if {key: value.shape for key, value in initial.items()} != {
            key: value.shape for key, value in final.items()}:
        raise RuntimeError("Stage 1 produced incompatible W0 and W1 layers")
    print(f"STAGE 1 | W1 verified at {best}", flush=True)
    return best


def compare_model(checkpoint, root, datasets, split, classes=CLASSES, instance_output=None,
                  expected_class_names=None, box_metrics=False, color_accuracy=None):
    import numpy as np
    from PIL import Image
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from rfdetr import RFDETR

    model = RFDETR.from_checkpoint(checkpoint, device="cuda")
    if set(model.class_names) != (expected_class_names or set(classes.values())):
        raise ValueError(f"Unexpected checkpoint vocabulary {model.class_names}")
    categories = {name: category for category, name in classes.items()}
    dataset = datasets[split]
    truth = COCO()
    truth.dataset = {"info": {}, **dataset}
    truth.createIndex()
    results = []
    garment_colors = {}
    labeled_colors = {row["id"]: row for row in dataset["annotations"]
                      if row["category_id"] in (3, 4) and row.get("color") and not row["iscrowd"]}
    if labeled_colors:
        from backend.ai.clothing_colors import COLOR_LABELS, dominant_color
        if any(row["color"] not in COLOR_LABELS or row["color"] == "unknown" for row in labeled_colors.values()):
            raise ValueError("Garment color labels must use supported named colors")
    for image in dataset["images"]:
        with Image.open(root / split / image["file_name"]) as source:
            rgb = source.convert("RGB")
        found = model.predict(rgb, threshold=0.001)
        bgr = np.asarray(rgb)[:, :, ::-1] if labeled_colors else None
        for box, score, name in zip(found.xyxy, found.confidence, found.data["class_name"]):
            if name not in categories:
                continue
            x1, y1, x2, y2 = map(float, box)
            results.append(dict(image_id=image["id"], category_id=categories[str(name)],
                                bbox=[x1, y1, x2 - x1, y2 - y1], score=float(score)))
            if bgr is not None and name in ("upper_clothing", "lower_clothing") and score >= .5:
                height, width = bgr.shape[:2]
                left, top, right, bottom = np.clip(box, 0, [width, height, width, height]).astype(int)
                garment_colors[len(results)] = dominant_color(bgr[top:bottom, left:right])["name"]
    if color_accuracy is not None:
        from collections import defaultdict

        targets = defaultdict(dict)
        for ann in dataset["annotations"]:
            if not ann["iscrowd"]:
                targets[ann["image_id"]][ann["id"]] = ann
        correct = matched = 0
        for box in sorted(results, key=lambda row: row["score"], reverse=True):
            if box["score"] < .5:
                break
            remaining = targets[box["image_id"]]
            part = classes[box["category_id"]].split("_", 1)[0]
            x, y, w, h = box["bbox"]
            overlaps = []
            for key, ann in remaining.items():
                if classes[ann["category_id"]].split("_", 1)[0] != part:
                    continue
                a, b, c, d = ann["bbox"]
                intersection = max(0, min(x+w, a+c)-max(x,a)) * max(0, min(y+h,b+d)-max(y,b))
                overlaps.append((intersection / (w*h+c*d-intersection), key))
            if overlaps:
                iou, key = max(overlaps)
                if iou >= .5:
                    matched += 1
                    correct += box["category_id"] == remaining.pop(key)["category_id"]
        color_accuracy.update(correct=correct, matched=matched, labeled=sum(
            not ann["iscrowd"] for ann in dataset["annotations"]))
    if results:
        predicted = truth.loadRes(results)
    else:
        predicted = COCO()
        predicted.dataset = {**truth.dataset, "annotations": []}
        predicted.createIndex()
    report = {}
    for domain in ("all", "old", "new"):
        ids = [row["id"] for row in dataset["images"] if domain in ("all", row["domain"])]
        if not ids:
            continue
        if domain != "all" and len(ids) == len(dataset["images"]):
            report[domain] = report["all"]
            continue
        metric = COCOeval(truth, predicted, "bbox")
        metric.params.imgIds = ids
        metric.params.catIds = sorted(classes)
        metric.evaluate()
        metric.accumulate()
        ap = metric.eval["precision"]
        report[domain] = {}
        for index, cat_id in enumerate(metric.params.catIds):
            all_iou = ap[:, :, index, 0, -1]
            iou50 = ap[0, :, index, 0, -1]
            report[domain][classes[cat_id]] = {
                name: float(np.mean(valid)) if valid.size else None
                for name, values in (("ap50_95", all_iou), ("ap50", iou50))
                for valid in (values[values >= 0],)
            }
            actual = {ann["image_id"] for ann in dataset["annotations"]
                      if ann["category_id"] == cat_id and not ann["iscrowd"]}
            guesses = {box["image_id"] for box in results
                       if box["category_id"] == cat_id and box["score"] >= .5}
            tp = sum(image_id in actual and image_id in guesses for image_id in ids)
            tn = sum(image_id not in actual and image_id not in guesses for image_id in ids)
            positives = sum(image_id in actual for image_id in ids)
            negatives = len(ids) - positives
            report[domain][classes[cat_id]].update(
                frame_accuracy=(tp + tn) / len(ids),
                frame_balanced_accuracy=(tp / positives + tn / negatives) / 2 if positives and negatives else None,
                frame_always_present_accuracy=positives / len(ids),
                frame_tp=tp, frame_tn=tn, frame_fp=negatives - tn, frame_fn=positives - tp,
            )
            if box_metrics and domain == "all":
                tp = fp = fn = 0
                for item in metric.evalImgs:
                    if (item is None or item["category_id"] != cat_id
                            or list(item["aRng"]) != list(metric.params.areaRng[0])):
                        continue
                    eligible = (np.asarray(item["dtScores"]) >= .5) & ~item["dtIgnore"][0]
                    matches = int(np.sum(eligible & (item["dtMatches"][0] > 0)))
                    tp += matches
                    fp += int(eligible.sum()) - matches
                    fn += int((~item["gtIgnore"].astype(bool)).sum()) - matches
                report[domain][classes[cat_id]].update(
                    box_tp=tp, box_fp=fp, box_fn=fn,
                    box_precision=tp / (tp + fp) if tp + fp else None,
                    box_recall=tp / (tp + fn) if tp + fn else None,
                    box_f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
                )
            if instance_output is not None and domain == "all" and classes[cat_id] == "person":
                report[domain]["person"].update(export_person_instances(
                    root / split, dataset, metric, predicted, cat_id, instance_output,
                ))
            labeled = {ann["id"]: ann["color"] for ann in labeled_colors.values()
                       if ann["category_id"] == cat_id and ann["image_id"] in ids}
            if labeled:
                from sklearn.metrics import f1_score

                matched = {}
                # Evaluate color on matched garments at IoU .50 and confidence .50.
                for item in metric.evalImgs:
                    if (item is None or item["category_id"] != cat_id
                            or list(item["aRng"]) != list(metric.params.areaRng[0])):
                        continue
                    for prediction, ground_truth in zip(item["dtIds"], item["dtMatches"][0]):
                        if prediction in garment_colors and ground_truth in labeled:
                            matched[ground_truth] = garment_colors[prediction]
                report[domain][classes[cat_id]].update(
                    color_labels=len(labeled), color_matched=len(matched),
                    color_macro_f1=float(f1_score(
                        [labeled[ann] for ann in matched], list(matched.values()),
                        average="macro", zero_division=0)) if matched else None,
                )
    return report


def export_person_instances(folder, dataset, metric, predicted, category, output):
    """Export one crop per labeled person, with one-to-one scene detection results."""
    from PIL import Image

    crops = output / "person-crops"
    crops.mkdir(parents=True, exist_ok=True)
    ground_truth = {ann["id"]: ann for ann in dataset["annotations"]
                    if ann["category_id"] == category}
    image_names = {image["id"]: image["file_name"] for image in dataset["images"]}
    rows = []
    false_positives = []
    for item in metric.evalImgs:
        if (item is None or item["category_id"] != category
                or list(item["aRng"]) != list(metric.params.areaRng[0])):
            continue
        image_id = int(item["image_id"])
        matched = {}
        for detection, target, score, ignored in zip(
            item["dtIds"], item["dtMatches"][0], item["dtScores"], item["dtIgnore"][0],
        ):
            if score < .5 or ignored:
                continue
            box = [float(value) for value in predicted.anns[detection]["bbox"]]
            if target:
                matched[int(target)] = {"score": float(score), "bbox": box}
            else:
                false_positives.append({"image_id": image_id, "bbox": box, "score": float(score)})
        with Image.open(folder / image_names[image_id]) as source:
            rgb = source.convert("RGB")
            for target, ignored in zip(item["gtIds"], item["gtIgnore"]):
                if ignored:
                    continue
                x, y, w, h = map(float, ground_truth[target]["bbox"])
                name = f"{image_id}-{target}.jpg"
                rgb.crop((math.floor(x), math.floor(y), math.ceil(x + w), math.ceil(y + h))).save(
                    crops / name, quality=90,
                )
                rows.append({"image_id": image_id, "image": image_names[image_id],
                             "annotation_id": int(target), "bbox": [x, y, w, h],
                             "crop": f"person-crops/{name}", "match": matched.get(int(target))})
    tp = sum(row["match"] is not None for row in rows)
    fp = len(false_positives)
    fn = len(rows) - tp
    (output / "person-instances.json").write_text(json.dumps(rows), encoding="utf-8")
    (output / "person-false-positives.json").write_text(json.dumps(false_positives), encoding="utf-8")
    return {
        "persons": len(rows), "box_tp": tp, "box_fp": fp, "box_fn": fn,
        "box_precision": tp / (tp + fp) if tp + fp else None,
        "box_recall": tp / (tp + fn) if tp + fn else None,
        "box_f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--person-weights", type=Path, help="Trusted RF-DETR Medium person weights")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--replay-fraction", type=float, default=.25)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--joint-only", action="store_true", help="Train the joint model without replay")
    parser.add_argument("--joint-weights", type=Path, help="Initialize joint training from a four-class checkpoint")
    parser.add_argument("--stage1", action="store_true")
    args = parser.parse_args()
    root = args.dataset.resolve()
    seen = {}
    datasets = {split: read_split(root, split, seen) for split in SPLITS}
    if args.audit_only:
        return
    if args.output is None:
        parser.error("Training needs --output")
    if args.stage1 and (not args.joint_only or args.person_weights is None or args.joint_weights):
        parser.error("--stage1 requires --joint-only and --person-weights")
    if args.joint_weights is not None and (not args.joint_only or not args.joint_weights.is_file()):
        parser.error("--joint-weights requires --joint-only and a valid four-class checkpoint")
    if ((args.person_weights is None and not args.joint_only)
            or (args.person_weights is not None and not args.person_weights.is_file())):
        parser.error("Replay requires a local trusted --person-weights file")
    if args.epochs < 1 or not 0 < args.replay_fraction <= 1:
        parser.error("Use epochs >= 1 and replay fraction in (0, 1]")
    import torch
    if not torch.cuda.is_available():
        parser.error("Training requires a CUDA device")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    seed = 42
    report = {}
    if not args.joint_only:
        replay = output / "replay-data"
        build_replay(root, replay, datasets, args.replay_fraction, seed)
    if args.person_weights is not None:
        report["baseline_person"] = compare_model(args.person_weights, root, datasets, "valid", {1: "person"})
    checkpoints = {}
    if args.joint_weights is not None:
        checkpoints["initial_joint"] = args.joint_weights
        report["initial_joint"] = compare_model(args.joint_weights, root, datasets, "valid")
    checkpoints["joint"] = (
        train_stage1(root, output, args.epochs, seed, args.person_weights) if args.stage1
        else train(root, output / "joint", args.epochs, seed, args.joint_weights)
    )
    if not args.joint_only:
        checkpoints["continual"] = train(
            replay, output / "continual", args.epochs, seed, args.person_weights.resolve()
        )
    validation = {name: report[name] if name in report else compare_model(checkpoint, root, datasets, "valid")
                  for name, checkpoint in checkpoints.items()}
    selection_classes = ("upper_clothing", "lower_clothing") if args.joint_weights else CLASSES.values()
    winner = max(validation, key=lambda name: sum(
        validation[name]["all"][category]["ap50_95"] for category in selection_classes
    ) / len(selection_classes))
    (output / "validation-comparison.json").write_text(json.dumps(
        {**report, **validation, "selected": winner}, indent=2), encoding="utf-8")
    selected = checkpoints[winner]
    print(f"TEST | selected={winner}", flush=True)
    test = compare_model(selected, root, datasets, "test")
    (output / "test-selected.json").write_text(json.dumps(test, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
