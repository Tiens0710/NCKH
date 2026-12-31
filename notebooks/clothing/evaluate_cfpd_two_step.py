"""Evaluate a crop-based garment color classifier on cached detector boxes."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from sklearn.ensemble import RandomForestClassifier

ANNOTATIONS = "_annotations.coco.json"
CONFIDENCE = .5
MATCH_IOU = .5


def features(image, box):
    x, y, w, h = box
    crop = image.crop((max(0, int(x)), max(0, int(y)),
                       min(image.width, max(int(x) + 1, int(x + w + .99))),
                       min(image.height, max(int(y) + 1, int(y + h + .99)))))
    hsv = np.asarray(crop.resize((48, 48)).convert("HSV"))
    vectors = []
    for region in (hsv, hsv[8:40, 10:38], hsv[13:35, 16:32]):
        h, s, v = region.reshape(-1, 3).T
        for values, bins in ((h, 16), (s, 8), (v, 8),
                             (h[(s >= 45) & (v >= 45)], 16)):
            hist = np.bincount(values.astype(int) * bins // 256, minlength=bins)
            vectors.extend(hist / max(len(values), 1))
        vectors.extend(np.quantile(s, [.25, .5, .75]) / 255)
        vectors.extend(np.quantile(v, [.25, .5, .75]) / 255)
    return vectors


def train(root):
    folder = root / "train"
    data = json.loads((folder / ANNOTATIONS).read_text())
    names = {cat["id"]: cat["name"] for cat in data["categories"]}
    rows = defaultdict(list)
    for box in data["annotations"]:
        rows[box["image_id"]].append(box)
    inputs, labels = defaultdict(list), defaultdict(list)
    for row in data["images"]:
        with Image.open(folder / row["file_name"]) as source:
            image = source.convert("RGB")
        for box in rows[row["id"]]:
            part = names[box["category_id"]].split("_", 1)[0]
            inputs[part].append(features(image, box["bbox"]))
            labels[part].append(box["category_id"])
    return {part: RandomForestClassifier(n_estimators=350, min_samples_leaf=2,
                                         max_features=.6, class_weight="balanced_subsample",
                                         n_jobs=4, random_state=42).fit(values, labels[part])
            for part, values in inputs.items()}


def iou(a, b):
    x, y, w, h = a
    u, v, s, t = b
    overlap = max(0, min(x+w, u+s)-max(x,u)) * max(0,min(y+h,v+t)-max(y,v))
    union = w*h+s*t-overlap
    return overlap / union if union > 0 else 0


def classify_regions(root, truth, boxes, classifiers, *, fallback=False):
    groups = defaultdict(list)
    for row in boxes:
        if row["score"] >= CONFIDENCE:
            groups[row["image_id"]].append(row)
    parts = {cid: row["name"].split("_", 1)[0] for cid, row in truth.cats.items()}
    selected, inputs = defaultdict(list), defaultdict(list)
    for image_id, rows in groups.items():
        regions = []
        for row in sorted(rows, key=lambda box: -box["score"]):
            if all(iou(row["bbox"], other["bbox"]) < .7 for other in regions):
                regions.append(row)
        with Image.open(root / truth.imgs[image_id]["file_name"]) as source:
            image = source.convert("RGB")
        for row in regions:
            part = parts[row["category_id"]]
            selected[part].append(row)
            inputs[part].append(features(image, row["bbox"]))
    detections = []
    for part, rows in selected.items():
        classifier = classifiers[part]
        for row, probability in zip(rows, classifier.predict_proba(inputs[part])):
            idx = probability.argmax()
            if probability[idx] >= CONFIDENCE:
                detections.append({**row, "category_id": int(classifier.classes_[idx]),
                                   "score": min(row["score"], float(probability[idx]))})
            elif fallback:
                detections.append(row)
    return detections


def measure(truth, boxes):
    rows = [row for row in boxes if row["score"] >= CONFIDENCE]
    m = COCOeval(truth, truth.loadRes(rows), "bbox")
    m.params.iouThrs = np.array([MATCH_IOU])
    m.params.areaRng = m.params.areaRng[:1]
    m.params.areaRngLbl = ["all"]
    m.evaluate()
    counts = defaultdict(lambda: np.zeros(3, dtype=int))
    for row in m.evalImgs:
        if row is None:
            continue
        keep = ~row["dtIgnore"][0]
        tp = int((keep & (row["dtMatches"][0] > 0)).sum())
        counts[row["category_id"]] += [tp, int(keep.sum()) - tp, int((row["gtIgnore"] == 0).sum()) - tp]
    result = {}
    for key, (tp, fp, fn) in counts.items():
        result[truth.cats[key]["name"]] = dict(tp=int(tp), fp=int(fp), fn=int(fn),
            precision=float(tp/(tp+fp)) if tp+fp else 0.,
            recall=float(tp/(tp+fn)) if tp+fn else 0.,
            f1=float(2*tp/(2*tp+fp+fn)) if tp+fp+fn else 0.)
    groups = defaultdict(list)
    for row in rows:
        groups[row["image_id"]].append(row)
    duplicates = sum(a["category_id"] != b["category_id"] and iou(a["bbox"], b["bbox"]) >= .7
                     for group in groups.values() for i, a in enumerate(group) for b in group[i+1:])
    parts = {cid: cat["name"].split("_", 1)[0] for cid, cat in truth.cats.items()}
    wrong_part = 0
    for target in truth.dataset["annotations"]:
        hits = [row for row in groups[target["image_id"]] if iou(row["bbox"], target["bbox"]) >= MATCH_IOU]
        wrong_part += bool(hits) and all(parts[row["category_id"]] != parts[target["category_id"]] for row in hits)
    return dict(classes=result, macro={k: mean(row[k] for row in result.values())
                                       for k in ("precision", "recall", "f1")},
                duplicate_pairs=duplicates, wrong_part=wrong_part, predictions=len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "predictions", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    args = parser.parse_args()
    classifiers = train(args.root)
    folder = args.root / args.split
    truth = COCO(str(folder / ANNOTATIONS))
    truth.dataset.setdefault("info", {})
    original = json.loads(args.predictions.read_text(encoding="utf-8"))
    two_step = classify_regions(folder, truth, original, classifiers)
    fallback = classify_regions(folder, truth, original, classifiers, fallback=True)
    result = {"confidence": CONFIDENCE, "match_iou": MATCH_IOU, "split": args.split,
              "original": measure(truth, original), "two_step": measure(truth, two_step),
              "two_step_fallback": measure(truth, fallback)}
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for k in ("original", "two_step", "two_step_fallback"):
        print(k, {x:y for x,y in result[k].items() if x!="classes"}, flush=True)


if __name__ == "__main__":
    main()
