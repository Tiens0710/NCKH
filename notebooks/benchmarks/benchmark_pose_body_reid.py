"""Paired evaluation of clothing regions and cross-camera appearance scores."""
from collections import defaultdict
import json
from pathlib import Path
import re
import subprocess
from time import perf_counter

import cv2
import numpy as np
from scipy.io import loadmat
from sklearn.metrics import accuracy_score, average_precision_score, f1_score

from backend.multicam.appearance import describe_person, normalize
from backend.multicam.clothing import describe_detected_clothing
from backend.multicam.enhancements import BodyReID, ClothingPose, crop_quality
if __package__ or (Path(__file__).resolve().parents[1] / 'clothing').is_dir():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from notebooks.clothing.prepare_cfpd_color import convert
    from notebooks.people.prw_pdestre_prepare import prw_roster
else:
    from prepare_cfpd_color import convert
    from prw_pdestre_prepare import prw_roster


def measure_colors(temp, device):
    from ultralytics import YOLO

    archive = temp / "CFPD.zip"
    subprocess.run(["curl", "-fLsS", "--retry", "3", "--max-time", "600",
                    "https://drive.usercontent.google.com/download?id=0BwIcx4kBjPrcTzlQYi1VbmthVVU&export=download&confirm=t",
                    "-o", str(archive)], check=True)
    dataset = temp / "cfpd"
    convert(archive, dataset)
    test = dataset / "test"
    data = json.loads((test / "_annotations.coco.json").read_text())
    categories = {entry["id"]: entry["name"] for entry in data["categories"]}
    annotations = defaultdict(list)
    for item in data["annotations"]:
        annotations[item["image_id"]].append(item)

    detector, pose = YOLO("yolov8n.pt"), ClothingPose(device)
    rows = []
    missed = 0
    timings = dict(baseline=0., pose_lab=0.)
    for row in data["images"]:
        frame = cv2.imread(str(test / row["file_name"]))
        prediction = detector.predict(frame, device=device, classes=[0], conf=.50, verbose=False)[0]
        boxes = prediction.boxes.xyxy.cpu().numpy()
        if len(boxes):
            # CFPD depicts a primary fashion subject. Use the largest detected person.
            boxes = boxes[[int(np.argmax(np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)))]]
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, frame.shape[1])
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, frame.shape[0])
        predictions = {}
        for variant, model in (("baseline", None), ("pose_lab", pose)):
            start = perf_counter()
            predictions[variant] = (describe_detected_clothing(frame, boxes, {}, pose=model)[0]
                                    if len(boxes) else {})
            timings[variant] += perf_counter() - start
        missed += int(not len(boxes))
        by_part = defaultdict(list)
        for annotation in annotations[row["id"]]:
            part, color = categories[annotation["category_id"]].lower().split("_", 1)
            by_part[part].append(color)
        for part, labels in by_part.items():
            if len(set(labels)) != 1:
                continue
            rows.append(dict(image=row["file_name"], part=part, truth=labels[0],
                             baseline=predictions["baseline"].get(part, {}).get("name", "unknown"),
                             pose_lab=predictions["pose_lab"].get(part, {}).get("name", "unknown"),
                             used_pose=predictions["pose_lab"].get(part, {}).get("region_source") == "pose"))

    scores = {}
    for part in ("upper", "lower"):
        records = [row for row in rows if row["part"] == part]
        truth = [row["truth"] for row in records]
        if not truth:
            raise ValueError(f"No single-color {part} examples")
        labels = sorted(set(truth))
        scores[part] = {"samples": len(truth), "pose_samples": sum(row["used_pose"] for row in records)}
        for variant in timings:
            predicted = [row[variant] for row in records]
            values = f1_score(truth, predicted, labels=labels, average=None, zero_division=0)
            scores[part][variant] = dict(accuracy=accuracy_score(truth, predicted),
                                         macro_f1=float(values.mean()),
                                         f1=dict(zip(labels, values.tolist())),
                                         unknown=predicted.count("unknown"))
    return dict(scores=scores, images=len(data["images"]), no_person=missed, attribute_seconds=timings), rows


def measure_reid(device):
    root = next((path.parent for path in Path("/kaggle/input").rglob("frame_test.mat")
                 if (path.parent / "frames").is_dir() and (path.parent / "annotations").is_dir()), None)
    if root is None:
        raise FileNotFoundError("Mount original PRW with frame_test.mat, frames/, annotations/")
    samples = defaultdict(list)
    for name in prw_roster(root, "test"):
        camera = re.match(r"c\d+", name).group()
        annotation = root / "annotations" / f"{name}.mat"
        if not annotation.exists():
            annotation = root / "annotations" / f"{Path(name).stem}.mat"
        payload = loadmat(annotation)
        values = next(payload[key] for key in ("box_new", "anno_file", "anno_previous") if key in payload)
        boxes = []
        for identity, x, y, w, h in values:
            if w > 0 and h > 0:
                boxes.append((int(identity), (float(x), float(y), float(x+w), float(y+h))))
        for i, (identity, box) in enumerate(boxes):
            if identity >= 1:
                samples[identity, camera].append((name, box, [x[1] for j, x in enumerate(boxes) if i != j]))

    body = BodyReID(device)
    rows = []
    embed_seconds = filter_seconds = hsv_seconds = 0.
    for (identity, camera), records in sorted(samples.items()):
        # Equal bounded candidate pool for both methods, spanning each ID/camera group.
        indices = np.linspace(0, len(records)-1, min(len(records), 8), dtype=int)
        hsv, eligible = [], []
        for index in indices:
            name, raw_box, others = records[index]
            image = cv2.imread(str(root / "frames" / name))
            height, width = image.shape[:2]
            box = np.clip(raw_box, 0, [width, height, width, height]).astype(int)
            tick = perf_counter()
            try:
                hsv.append(describe_person(image, box))
            except ValueError:
                continue
            hsv_seconds += perf_counter() - tick
            tick = perf_counter()
            q = crop_quality(image, box, others)
            if q:
                x, y, right, bottom = box
                eligible.append((q, cv2.resize(image[y:bottom, x:right], (128, 256))))
            filter_seconds += perf_counter() - tick
        if not hsv:
            continue
        crops = [crop for _, crop in sorted(eligible, key=lambda entry: entry[0], reverse=True)[:4]]
        tick = perf_counter()
        new = np.asarray(body.embed(crops), dtype=np.float32) if crops else None
        embed_seconds += perf_counter() - tick
        rows.append((identity, camera, normalize(np.mean(hsv, axis=0)), new))
        if len(rows) % 250 == 0:
            print(f"PRW groups processed: {len(rows)}", flush=True)

    truth, baseline, updated, comparable = [], [], [], []
    for i, (identity, camera, hsv, vectors) in enumerate(rows):
        for other_id, other_camera, other_hsv, other_vectors in rows[i+1:]:
            if camera == other_camera:
                continue
            truth.append(identity == other_id)
            baseline.append(float(hsv @ other_hsv))
            available = vectors is not None and other_vectors is not None
            comparable.append(available)
            updated.append(float((vectors @ other_vectors.T).max()) if available else -1.)
    truth, comparable = np.array(truth), np.array(comparable)
    baseline, updated = np.array(baseline), np.array(updated)
    if not truth.any() or not truth[comparable].any():
        raise ValueError("No positive cross-camera pairs with usable crops")
    scores = {}
    for label, values, threshold in (("hsv", baseline, .90), ("osnet", updated, .75)):
        chosen = values >= threshold
        tp, fp = int((chosen & truth).sum()), int((chosen & ~truth).sum())
        scores[label] = dict(ap=float(average_precision_score(truth, values)),
                             ap_same_usable_pairs=float(average_precision_score(truth[comparable], values[comparable])),
                             threshold=threshold, tp=tp, fp=fp, fn=int((~chosen & truth).sum()),
                             precision=tp / max(tp + fp, 1), recall=tp / int(truth.sum()))
    return dict(scores=scores, groups=len(rows), pairs=len(truth), positive_pairs=int(truth.sum()),
                comparable_pairs=int(comparable.sum()), usable_groups=sum(row[-1] is not None for row in rows),
                hsv_seconds=hsv_seconds, crop_filter_seconds=filter_seconds, osnet_seconds=embed_seconds)


def main():
    import torch

    cv2.setNumThreads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        raise RuntimeError("This benchmark needs a Kaggle GPU")
    output = Path("/kaggle/working/pose-reid-results")
    output.mkdir(exist_ok=True)
    temp = Path("/kaggle/temp/pose-reid")
    temp.mkdir(parents=True, exist_ok=True)
    report = {"device": torch.cuda.get_device_name(), "protocol": {
        "color": "CFPD held-out test, single annotated color per garment region, shared YOLO person boxes",
        "reid": "PRW official test, annotated identity/camera crop groups, cross-camera pair evaluation",
    }}
    tasks = {"color": lambda: measure_colors(temp, device), "reid": lambda: measure_reid(device)}
    for task, run in tasks.items():
        print(f"START {task}", flush=True)
        try:
            result = run()
            if task == "color":
                result, rows = result
                (output / "color-predictions.json").write_text(json.dumps(rows))
            report[task] = result
        except Exception as error:
            import traceback
            traceback.print_exc()
            report[task] = {"error": str(error)}
        (output / "benchmark.json").write_text(json.dumps(report, indent=2))
        print(f"FINISH {task}: {json.dumps(report[task])}", flush=True)
    if any("error" in report[task] for task in tasks):
        raise RuntimeError("One or more benchmark components failed; see benchmark.json and logs")


if __name__ == "__main__":
    main()
