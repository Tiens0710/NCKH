"""Pinned vendor APIs; neither model imports nor downloads run in the web process."""
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np

from .pipeline import sha256


class RFDETRDetector:
    def __init__(self, device: str = "auto", checkpoint: Path | None = None, resolution: int = 576,
                 person_from_coco: bool = False, person_checkpoint: Path | None = None,
                 precision: str = "fp32"):
        import torch
        from rfdetr import RFDETR, RFDETRMedium

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested, but no CUDA device is available")
        if device == "cpu":
            torch.set_num_threads(min(torch.get_num_threads(), 4))
        if checkpoint is None:
            self.model = RFDETRMedium(device=device, resolution=resolution)
        else:
            self.model = RFDETR.from_checkpoint(checkpoint, device=device, resolution=resolution)
        if precision == "fp16" and device != "cuda":
            raise ValueError("RF-DETR FP16 requires CUDA")
        if precision == "fp16":
            self.model.inference(compile=False, batch_size=1, dtype=torch.float16)
        else:
            self.model.inference(compile=False)
        weights = Path(self.model.model_config.pretrain_weights)
        self.metadata = {"name": "RF-DETR Medium", "device": device, "resolution": resolution,
                         "rfdetr_version": version("rfdetr"), "boxmot_version": version("boxmot"),
                         "torch_version": torch.__version__, "weights_sha256": sha256(weights),
                         "weights": weights.name, "fine_tuned": checkpoint is not None, "precision": precision}
        self.person_detector = None
        self.person_fallback = None
        if person_checkpoint is not None or (person_from_coco and checkpoint is not None):
            self.person_detector = RFDETRDetector(device=device, checkpoint=person_checkpoint,
                                                  resolution=resolution, precision=precision)
            if "person" not in self.person_detector.model.class_names:
                raise ValueError("The People checkpoint must contain the person class")
            self.metadata["person_detector"] = self.person_detector.metadata

        if person_from_coco and person_checkpoint is not None:
            self.person_fallback = RFDETRDetector(device=device, resolution=resolution)
            self.metadata["person_fallback"] = self.person_fallback.metadata

    def predict(self, image: np.ndarray, threshold: float, *, part_threshold: float | None = None,
                detect_parts: bool = True) -> np.ndarray:
        self.part_detections = {}
        if not detect_parts and self.person_detector is not None:
            return self._predict_people(image, threshold, part_threshold)
        prediction = self.model.predict(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), threshold=threshold)
        names = prediction.data.get("class_name")
        if names is None:
            raise RuntimeError("RF-DETR result lacks class_name; cannot safely map person class")
        names = np.asarray(names)
        part_scores = prediction.confidence >= (threshold if part_threshold is None else part_threshold)
        self.part_detections = {
            part: prediction.xyxy[(names == part) & part_scores]
            for part in ("face", "upper_clothing", "lower_clothing")
            if part in self.model.class_names
        }
        if self.person_detector is not None:
            return self._predict_people(image, threshold, part_threshold)
        return self._person_rows(prediction, names, image.shape[:2])

    def _predict_people(self, image, threshold, part_threshold):
        rows = self.person_detector.predict(image, threshold)
        visible_threshold = threshold if part_threshold is None else part_threshold
        if self.person_fallback is not None and not np.any(rows[:, 4] >= visible_threshold):
            fallback = self.person_fallback.predict(image, threshold)
            if np.any(fallback[:, 4] >= visible_threshold):
                return fallback
        return rows

    @staticmethod
    def _person_rows(prediction, names, image_shape):
        selected = names == "person"
        boxes = np.asarray(prediction.xyxy[selected], dtype=np.float32).reshape(-1, 4)
        scores = np.asarray(prediction.confidence[selected], dtype=np.float32).reshape(-1, 1)
        height, width = image_shape
        valid = np.isfinite(boxes).all(axis=1) & np.isfinite(scores[:, 0])
        valid &= (scores[:, 0] >= 0) & (scores[:, 0] <= 1)
        boxes = np.clip(boxes, 0, [width, height, width, height]).astype(np.float32)
        valid &= (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        return np.concatenate((boxes[valid], scores[valid], np.zeros_like(scores[valid])), axis=1)

    def predict_people_roi(self, image, display_threshold, roi, full_rows):
        height, width = image.shape[:2]
        x1, y1, x2, y2 = (np.asarray(roi) * [width, height, width, height]).round().astype(int)
        if min(x2 - x1, y2 - y1) < 4:
            return full_rows
        model = (self.person_detector or self).model
        crop = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
        # Additional boxes from the zoomed view need slightly stronger evidence.
        crop_threshold = max(0.45, display_threshold)
        pred = model.predict(crop, threshold=crop_threshold)
        names = pred.data.get("class_name")
        if names is None:
            raise RuntimeError("RF-DETR result lacks class_name; cannot safely map person class")
        rows = self._person_rows(pred, np.asarray(names), crop.shape[:2])
        # A crop edge can cut off a nearby person. Full-frame predictions cover those edges.
        keep = ((rows[:, 0] > 2) | (x1 == 0)) & ((rows[:, 1] > 2) | (y1 == 0))
        keep &= ((rows[:, 2] < x2 - x1 - 2) | (x2 == width))
        keep &= ((rows[:, 3] < y2 - y1 - 2) | (y2 == height))
        keep &= (rows[:, 3] - rows[:, 1]) <= (140 / 720) * height
        rows = rows[keep]
        rows[:, :4] += [x1, y1, x1, y1]
        # Preserve confident full-frame boxes so a crop cannot displace their track geometry.
        selected = list(full_rows[full_rows[:, 4] >= display_threshold])
        weak = full_rows[full_rows[:, 4] < display_threshold]
        for row in sorted([*rows, *weak], key=lambda row: row[4], reverse=True):
            if selected:
                boxes = np.asarray(selected)[:, :4]
                wh = np.maximum(0, np.minimum(boxes[:, 2:], row[2:4]) - np.maximum(boxes[:, :2], row[:2]))
                overlap = wh.prod(axis=1)
                areas = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
                area = np.prod(row[2:4] - row[:2])
                union = areas + area - overlap
                smaller = np.minimum(areas, area)
                comparable = smaller >= 0.45 * np.maximum(areas, area)
                contained = comparable & (overlap >= 0.75 * np.maximum(smaller, 1e-6))
                if np.any((overlap >= 0.5 * np.maximum(union, 1e-6)) | contained):
                    continue
            selected.append(row)
        return np.asarray(selected, dtype=np.float32).reshape(-1, 6)


class ByteTrackTracker:
    def __init__(self, sample_fps, high_threshold, low_threshold):
        from boxmot import ByteTrack

        # BoxMOT uses strict comparisons on float32 scores. Place each cutoff
        # just below its float32 value to match our inclusive thresholds.
        high_cutoff = np.nextafter(np.float64(np.float32(high_threshold)), -np.inf)
        low_cutoff = np.nextafter(np.float64(np.float32(low_threshold)), -np.inf)
        self.tracker = ByteTrack(track_thresh=high_cutoff, min_conf=low_cutoff,
                                 track_buffer=max(2, round(2 * sample_fps)))

    def update(self, detections, image, features, timestamp):
        return self.tracker.update(detections, image, timestamp_s=timestamp)


class StrongSORTTracker:
    def __init__(self, sample_fps: float):
        from boxmot import StrongSort

        self.tracker = StrongSort(n_init=2, max_age=max(2, round(2 * sample_fps)),
                                  min_conf=0.1, max_cos_dist=0.25)
        self.step = 0

    def update(self, detections: np.ndarray, image: np.ndarray, features: np.ndarray,
               timestamp: float) -> np.ndarray:
        import torch
        from boxmot.structures import Boxes, Detections

        self.step += 1
        values = Detections(
            geometry=Boxes(torch.from_numpy(np.ascontiguousarray(detections[:, :4]))),
            scores=torch.from_numpy(np.ascontiguousarray(detections[:, 4])),
            class_ids=torch.zeros(len(detections), dtype=torch.int64),
            sample_id=f"frame-{self.step}",
            embeddings=torch.from_numpy(np.ascontiguousarray(features)),
        )
        # All batches carry external descriptors, including empty batches.
        # StrongSORT therefore never loads its default neural Re-ID encoder.
        tracks = self.tracker.update(values, image, timestamp_s=timestamp)
        return tracks.to_aabb_rows().numpy()
