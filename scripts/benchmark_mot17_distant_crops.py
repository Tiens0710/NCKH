"""Compare full-frame and fixed distant crops on all 600 frames of MOT17-02."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

from backend.multicam.adapters import RFDETRDetector
from notebooks.people.rfdetr_fixed_camera import overlap

OUT = Path("outputs/mot17-30-epochs/people-fixed-camera")
FRAMES = Path(".cache/mot17-02-full/MOT17/train/MOT17-02-SDP/img1")
PROBE = Path(".cache/kaggle-people-fixed-camera/input-probe/02")
EXPECTED_SHA = "e2ed41b48c88d9630839949642e4bc4f108eb5effb58731a09047ac241342662"
LABEL_SHA = "2e3ecb488da8886d3200d402b2b08890c6d2879923839444e9b74fa43a551440"
CONFIDENCE = IOU = .50
COUNT = 600


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ground_truth(path):
    if digest(path) != LABEL_SHA:
        raise ValueError("MOT17-02 annotation hash differs from the 30-epoch run")
    frames = defaultdict(lambda: ([], []))
    for line in path.read_text().splitlines():
        frame, _, x, y, width, height, mark, cls, _ = map(float, line.split(",")[:9])
        box = np.clip([x - 1, y - 1, x - 1 + width, y - 1 + height], 0, [1920, 1080, 1920, 1080])
        if width > 0 and height > 0 and np.all(box[2:] > box[:2]):
            frames[int(frame)][0 if mark == cls == 1 else 1].append(box)
    if sum(len(boxes) for boxes, _ in frames.values()) != 18581:
        raise ValueError("Unexpected ground-truth person box count")
    return frames


def score(rows, boxes, ignore):
    matches = set()
    fp = ignored = 0
    for i in np.argsort(-rows[:, 4], kind="stable"):
        box = rows[i, :4]
        ious = overlap(box, boxes)
        match = next((j for j in np.argsort(-ious, kind="stable") if ious[j] >= IOU and j not in matches), None)
        if match is not None:
            matches.add(match)
        elif not np.any(ious >= IOU) and np.any(overlap(box, ignore) >= IOU):
            ignored += 1
        else:
            fp += 1
    return dict(tp=len(matches), fp=fp, fn=len(boxes) - len(matches), ignored=ignored)


def summarize(frames, mode):
    rows = [frame[mode] for frame in frames]
    counts = {key: sum(row[key] for row in rows) for key in ("tp", "fp", "fn", "ignored")}
    tp, fp, fn = (counts[k] for k in ("tp", "fp", "fn"))
    return dict(**counts, precision=tp / (tp + fp), recall=tp / (tp + fn),
                f1=2 * tp / (2 * tp + fp + fn), p50_ms=float(np.median([row["ms"] for row in rows])),
                p95_ms=float(np.percentile([row["ms"] for row in rows], 95)))


def chart(summary):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained")
    for i, (mode, label, color) in enumerate((
        ("full", "Full frame", "#30638e"), ("crop", "Full frame + 2 crops", "#d47b28"),
    )):
        for ax, keys, labels, scale in (
            (axes[0], ("tp", "fp", "fn"), ("Matched", "False positives", "Missed"), 1),
            (axes[1], ("precision", "recall", "f1"), ("Precision", "Recall", "F1"), 100),
        ):
            xs = np.arange(3)
            ys = [summary[mode][k] * scale for k in keys]
            bars = ax.bar(xs + (-.18 if i == 0 else .18), ys, .34, label=label, color=color)
            ax.bar_label(bars, labels=[f"{v:.0f}" if scale == 1 else f"{v:.1f}%" for v in ys], padding=3)
            ax.set_xticks(xs, labels)
            ax.margins(y=.19)
    axes[0].set_ylabel("Boxes across frames")
    axes[0].legend()
    axes[1].set_ylabel("Percent")
    fig.suptitle("MOT17-02 | 600 frames | Same 30-epoch checkpoint | Confidence and IoU 0.50")
    fig.savefig(OUT / "mot17-02-crop-comparison.png", dpi=170)
    plt.close(fig)


def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    checkpoint = OUT / "checkpoint_best_total.pth"
    if digest(checkpoint) != EXPECTED_SHA:
        raise ValueError("Wrong MOT17 checkpoint")
    roi_report = json.loads((OUT / "mot17-02-frame-000001-crop-ab.json").read_text())
    rois = roi_report["rois_normalized"]
    labels = ground_truth(next((PROBE / "gt").rglob("gt.txt")))
    first = next((PROBE / "img1").rglob("000001.jpg"))
    if digest(FRAMES / first.name) != digest(first):
        raise ValueError("First frame differs from the earlier trial")
    detector = RFDETRDetector(device="cpu", checkpoint=checkpoint.resolve(), resolution=576)
    assert detector.model.class_names == ["person"] and detector.person_fallback is None
    cutoff = float(np.nextafter(np.float32(CONFIDENCE), np.float32(0)))
    frames = []
    for index in range(1, COUNT + 1):
        path = FRAMES / f"{index:06d}.jpg"
        image = cv2.imread(str(path))
        if image is None or image.shape[:2] != (1080, 1920):
            raise ValueError(f"Missing or invalid frame {index}")
        boxes, ignore = (np.asarray(rows).reshape(-1, 4) for rows in labels[index])
        start = perf_counter()
        full = detector.predict(image, cutoff)
        full = full[full[:, 4] >= CONFIDENCE]
        full_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        combined = full
        for roi in rois:
            combined = detector.predict_people_roi(image, cutoff, roi, combined)
            combined = combined[combined[:, 4] >= CONFIDENCE]
        crop_ms = (perf_counter() - start) * 1000
        before, after = score(full, boxes, ignore), score(combined, boxes, ignore)
        if index == 1:
            assert before == roi_report["full"] and after == roi_report["full_plus_crops"], (before, after)
        frames.append(dict(frame=index, full=dict(**before, ms=full_ms), crop=dict(**after, ms=full_ms + crop_ms)))
        if index % 50 == 0:
            print(f"Scored {index}/{COUNT}", flush=True)
    summary = {mode: summarize(frames, mode) for mode in ("full", "crop")}
    report = dict(sequence="MOT17-02-SDP", device="cpu", resolution=576, checkpoint_sha256=EXPECTED_SHA,
                  annotation_sha256=LABEL_SHA, confidence=CONFIDENCE, iou=IOU,
                  rois_normalized=rois, metrics=summary, frames=frames)
    (OUT / "mot17-02-crop-comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    chart(summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
