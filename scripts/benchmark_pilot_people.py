"""Compare two explicit RF-DETR checkpoints on the same labeled camera frames."""

import argparse
from contextlib import redirect_stdout
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from time import perf_counter


CONFIDENCE = IOU = 0.50


def read_labels(path):
    """Read COCO boxes keyed by explicit zero-based decoded frame indices."""
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    categories = {row["id"]: row["name"] for row in data["categories"]}
    if "person" not in categories.values():
        raise ValueError(f"{path} must declare a person category")

    images = {}
    frames = {}
    for image in data["images"]:
        image_id, index = image["id"], image["frame_index"]
        width, height = image["width"], image["height"]
        if type(index) is not int or index < 0:
            raise ValueError(f"{path} has an invalid frame_index: {index!r}")
        if any(type(size) is not int or size <= 0 for size in (width, height)):
            raise ValueError(f"{path} has invalid dimensions for frame {index}")
        if image.get("ignore"):
            raise ValueError(f"{path} frame {index} has ignore regions; exhaustive labels are required")
        if image_id in images or index in frames:
            raise ValueError(f"{path} has a duplicate image ID or frame index")
        images[image_id] = index
        frames[index] = (width, height, [])
    if not frames:
        raise ValueError(f"{path} has no labeled frames")

    for annotation in data["annotations"]:
        index = images[annotation["image_id"]]
        if categories[annotation["category_id"]] != "person":
            continue
        if annotation.get("iscrowd") or annotation.get("ignore"):
            raise ValueError(f"{path} frame {index} requires individual, scorable person boxes")
        width, height, boxes = frames[index]
        x, y, w, h = annotation["bbox"]
        if not all(math.isfinite(value) for value in (x, y, w, h)):
            raise ValueError(f"{path} frame {index} has a non-finite person box")
        if not (0 <= x < x + w <= width and 0 <= y < y + h <= height):
            raise ValueError(f"{path} frame {index} has an invalid or out-of-frame person box")
        boxes.append([x, y, x + w, y + h])
    return frames


def match_frame(rows, boxes):
    from backend.ai.tracking.tracking import iou

    # Same confidence-ordered, best-unused-IoU rule as rfdetr_fixed_camera.evaluate.
    eligible = sorted((row for row in rows if row[4] >= CONFIDENCE),
                      key=lambda row: row[4], reverse=True)
    unused = dict(enumerate(boxes))
    for row in eligible:
        best, best_iou = None, IOU
        for index, box in unused.items():
            overlap = iou(row[:4], box)
            if overlap >= IOU and (best is None or overlap > best_iou):
                best, best_iou = index, overlap
        if best is not None:
            del unused[best]
    tp = len(boxes) - len(unused)
    return tp, len(eligible) - tp, len(unused)


def summarize(samples):
    import numpy as np

    tp, fp, fn, _ = map(sum, zip(*samples))
    latencies = [sample[3] for sample in samples]
    return {
        "frames": len(samples), "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "latency_ms": {"mean": sum(latencies) / len(latencies),
                       "p95": float(np.percentile(latencies, 95))},
    }


def source_rows(detections, source_size, resized_size):
    width, height = source_size
    resized_width, resized_height = resized_size
    scale_x, scale_y = width / resized_width, height / resized_height
    for item in detections:
        box, score = item["xyxy"], item["score"]
        if len(box) != 4 or not all(math.isfinite(value) for value in box) or not CONFIDENCE <= score <= 1:
            continue
        x1, y1, x2, y2 = [
            max(0, min(bound, value * scale))
            for value, scale, bound in zip(box, (scale_x, scale_y) * 2, (width, height) * 2)
        ]
        if x2 > x1 and y2 > y1:
            yield x1, y1, x2, y2, score


def benchmark_camera(clip, labels, detector, synchronize):
    import cv2
    import numpy as np
    from backend.realtime_gateway import resize_for_detection

    # RF-DETR uses a strict cutoff. Request the previous FP32 value and score inclusively.
    cutoff = float(np.nextafter(np.float32(CONFIDENCE), np.float32(0)))
    samples = []
    frame_digest = sha256()
    capture = cv2.VideoCapture(str(clip))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open clip {clip}")
        next_index = 0
        for index in sorted(labels):
            while next_index < index:
                if not capture.grab():
                    raise ValueError(f"{clip} ended before labeled frame {index}")
                next_index += 1
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Cannot decode {clip} frame {index}")
            next_index += 1
            width, height, boxes = labels[index]
            if frame.shape[:2] != (height, width):
                raise ValueError(f"{clip} frame {index} does not match label dimensions")
            frame_digest.update(np.ascontiguousarray(frame))
            resized = resize_for_detection(frame)
            resized_height, resized_width = resized.shape[:2]
            if not samples:
                detector.predict(resized, cutoff)
            synchronize()
            start = perf_counter()
            predictions = detector.predict(resized, cutoff)
            synchronize()
            elapsed_ms = (perf_counter() - start) * 1000
            rows = source_rows(predictions, (width, height), (resized_width, resized_height))
            samples.append((*match_frame(rows, boxes), elapsed_ms))
    finally:
        capture.release()
    return samples, frame_digest.hexdigest()


def input_file(value):
    path = Path(value).resolve()
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Expected a nonempty input file: {path}")
    return path


def run(args):
    cameras = {}
    for name, video, annotations in args.camera:
        clip, labels = input_file(video), input_file(annotations)
        if name in cameras or any(
            clip.samefile(previous_clip) or labels.samefile(previous_labels)
            for previous_clip, previous_labels, _ in cameras.values()
        ):
            raise ValueError("Supply distinct camera IDs, clips and annotation files")
        cameras[name] = (clip, labels, read_labels(labels))
    checkpoints = {
        "coco_weights": (input_file(args.coco_weights[0]), args.coco_weights[1]),
        "checkpoint": (input_file(args.checkpoint[0]), args.checkpoint[1]),
    }

    import torch
    from backend.realtime_gateway import Detector

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    def synchronize():
        if device == "cuda":
            torch.cuda.synchronize()

    report = {
        "split": args.split, "confidence": CONFIDENCE, "iou": IOU,
        "matching": "per-frame score-descending greedy match to highest-IoU unused person box",
        "device": device,
        "resize": "The gateway downsizes to a 960 pixel longest side with rounded dimensions "
                  "and no upscaling for ordinary frames. Detector converts BGR to RGB; RF-DETR "
                  "stretches to 576x576 and returns boxes in gateway pixels. Benchmark maps boxes "
                  "to source pixels using the actual width and height ratios.",
        "latency_scope": "gateway Detector.predict, synchronized on CUDA, after one untimed "
                         "warmup per camera/checkpoint; excludes decode, gateway resize and scoring",
        "cameras": {}, "checkpoints": [],
    }
    for name, (clip, annotations, labels) in cameras.items():
        report["cameras"][name] = {
            "clip": str(clip), "annotations": str(annotations),
            "annotations_sha256": sha256(annotations.read_bytes()).hexdigest(),
            "frame_indices": sorted(labels),
            "person_boxes": sum(len(boxes) for _, _, boxes in labels.values()),
        }

    loading_apis = {
        "coco_weights": "RFDETRMedium(device=device, resolution=576, pretrain_weights=str(path))",
        "checkpoint": "RFDETR.from_checkpoint(Path(path), device=device, resolution=576)",
    }
    for key, (path, source) in checkpoints.items():
        print(f"Loading {path.name} ({source})", file=sys.stderr, flush=True)
        detector = Detector({"device": device, key: str(path)})
        print(f"Loaded SHA-256 {detector.metadata['weights_sha256']}", file=sys.stderr, flush=True)
        result = {**detector.metadata, "path": str(path), "source": source,
                  "loading_api": loading_apis[key], "per_camera": {}}
        total = []
        for name, (clip, _, labels) in cameras.items():
            print(f"Scoring {name} on {len(labels)} labeled frames", file=sys.stderr, flush=True)
            samples, digest = benchmark_camera(clip, labels, detector, synchronize)
            previous_digest = report["cameras"][name].setdefault("decoded_frames_sha256", digest)
            if digest != previous_digest:
                raise ValueError(f"{name} decoded frames changed between checkpoints")
            result["per_camera"][name] = summarize(samples)
            total.extend(samples)
        result["overall"] = summarize(total)
        report["checkpoints"].append(result)
        del detector
        if device == "cuda":
            torch.cuda.empty_cache()
    return report


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Labels use COCO images with id, width, height and explicit zero-based "
               "frame_index. Each listed frame must be exhaustively labeled. List "
               "negative frames with no person annotations. Person boxes use source "
               "pixel [x, y, width, height]. JSON report goes to stdout.",
    )
    parser.add_argument("--camera", nargs=3, action="append", required=True,
                        metavar=("ID", "CLIP", "COCO_JSON"), help="Repeat twice")
    parser.add_argument("--coco-weights", nargs=2, required=True, metavar=("PATH", "SOURCE"),
                        help="Local COCO weights and their release or provenance")
    parser.add_argument("--checkpoint", nargs=2, required=True, metavar=("PATH", "SOURCE"),
                        help="Fine-tuned weights and their run, epochs and training split")
    parser.add_argument("--split", default="pilot_test", help="Name of the caller-supplied split")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if len(args.camera) != 2:
        parser.error("Supply exactly two --camera arguments")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    try:
        with redirect_stdout(sys.stderr):
            report = run(args)
    except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
