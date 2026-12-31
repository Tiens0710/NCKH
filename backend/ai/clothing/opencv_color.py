"""CFPD-trained OpenCV color classifier for a tracked person crop."""
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .clothing_colors import COLOR_LABELS, dominant_color

LABELS = ("beige", "black", "blue", "brown", "gray", "green", "orange", "pink", "purple", "red", "white", "yellow")
REGIONS = {"upper": ((.17, .25, .39, .55), (.61, .25, .83, .55)),
           "lower": ((.25, .65, .75, .82),)}
METHOD = "opencv_grabcut_hsv"


def features(crop):
    """Same histogram representation used in the CFPD training run."""
    sample = cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(sample, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(sample, cv2.COLOR_BGR2LAB)
    values = [cv2.calcHist([hsv], [0, 1], None, [18, 4], [0, 180, 0, 256]).ravel() / 1024]
    for image, channels in ((hsv, (1, 2)), (lab, (0, 1, 2))):
        for c in channels:
            values.append(cv2.calcHist([image], [c], None, [16], [0, 256]).ravel() / 1024)
    values.append(np.array([np.median(lab[:, :, i]) / 255 for i in range(3)], np.float32))
    return np.concatenate(values).astype(np.float32)


def garment_region(person, part):
    h, w = person.shape[:2]
    if h < 32 or w < 12:
        return person[:0, :0]
    regions = []
    for x1, y1, x2, y2 in REGIONS[part]:
        area = person[int(y1*h):int(np.ceil(y2*h)), int(x1*w):int(np.ceil(x2*w))]
        if min(area.shape[:2]) < 2:
            return person[:0, :0]
        regions.append(cv2.resize(area, (16, 32), interpolation=cv2.INTER_AREA))
    return np.concatenate(regions, axis=1)


def foreground(person):
    """Estimate a person foreground, at bounded cost independent of source resolution."""
    if person.size == 0 or person.shape[0] < 32 or person.shape[1] < 12:
        return None
    image = cv2.resize(person, (64, 128), interpolation=cv2.INTER_LINEAR)
    mask = np.full(image.shape[:2], cv2.GC_PR_BGD, np.uint8)
    mask[:, :3] = mask[:, -3:] = cv2.GC_BGD
    mask[:2, :] = mask[-2:, :] = cv2.GC_BGD
    mask[9:116, 8:56] = cv2.GC_PR_FGD
    mask[25:105, 23:41] = cv2.GC_FGD
    cv2.grabCut(image, mask, None, np.zeros((1, 65), np.float64),
                np.zeros((1, 65), np.float64), 2, cv2.GC_INIT_WITH_MASK)
    return image, (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)


def foreground_color(segmentation, part):
    return _masked_region_color(segmentation, REGIONS[part])


def _masked_region_color(segmentation, regions):
    if segmentation is None:
        return GrabCutColorAnalyzer._unknown()
    image, mask = segmentation
    height, width = mask.shape
    region = np.zeros_like(mask)
    for x, y, X, Y in regions:
        region[int(y*height):int(Y*height), int(x*width):int(X*width)] = True
    selected = region & mask
    if selected.sum() < 24:
        return GrabCutColorAnalyzer._unknown()
    return dominant_color(image, mask=selected, method="hsv", enhance_low_light=True)


class GrabCutColorAnalyzer:
    metadata = {"method": METHOD, "inference": "grabcut_hsv_shoulder_vote_v2"}

    @staticmethod
    def _unknown():
        return {"name": "unknown", "label": COLOR_LABELS["unknown"], "dominant_fraction": 0.0,
                "frame_quality": 0.0}

    def describe(self, frame, boxes, backpack_mask=None, target_indices=None):
        """Return per-person attributes for the requested indices, in input order."""
        if backpack_mask is not None:
            raise ValueError("GrabCut color uses its own foreground mask")
        boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
        selected = range(len(boxes)) if target_indices is None else list(target_indices)
        if type(self) is GrabCutColorAnalyzer and os.environ.get("MULTICAM_FAST_INFERENCE") == "1" and len(selected) > 1:
            # Each crop has an independent GrabCut mask and color vote.
            with ThreadPoolExecutor(max_workers=4) as pool:
                return list(pool.map(lambda index: self._describe_box(frame, boxes[index]), selected))
        return [self._describe_box(frame, boxes[index]) for index in selected]

    def _describe_box(self, frame, box):
        height, width = frame.shape[:2]
        result = {"method": METHOD, "approximate": True,
                  "upper": self._unknown(), "lower": self._unknown()}
        if not np.isfinite(box).all():
            return result
        x, y, X, Y = np.clip(box, 0, [width, height, width, height]).astype(int)
        segmentation = foreground(frame[y:Y, x:X])
        for part in ("upper", "lower"):
            color = foreground_color(segmentation, part)
            result[part] = {**color, "frame_quality": float(np.sqrt(max(0, X-x)*max(0, Y-y)))}
        # Shoulders remain visible above many backpacks.
        result["upper"]["shoulder_color"] = _masked_region_color(
            segmentation, ((.17, .18, .40, .34), (.60, .18, .83, .34)))
        # A continuous brown/orange region may be a long coat or dress.
        if result["upper"]["name"] == result["lower"]["name"] and result["upper"]["name"] in {"brown", "orange"}:
            result["lower"] = self._unknown()
        return result


class OpenCVColorAnalyzer(GrabCutColorAnalyzer):
    def __init__(self, upper_checkpoint, lower_checkpoint):
        self.models = {}
        self.metadata = {**self.metadata, "checkpoint_feature": "hsv_lab_histogram_155_v1", "checkpoint_training_dataset": "CFPD"}
        for part, path in (("upper", upper_checkpoint), ("lower", lower_checkpoint)):
            path = Path(path)
            model = cv2.ml.KNearest_load(str(path))
            if not model.isTrained() or model.getVarCount() != 155:
                raise ValueError(f"Invalid OpenCV {part} color checkpoint")
            if model.getDefaultK() != (5 if part == "upper" else 11):
                raise ValueError(f"Unexpected OpenCV {part} KNN configuration")
            self.models[part] = model
            with path.open("rb") as handle:
                self.metadata[f"{part}_sha256"] = hashlib.file_digest(handle, "sha256").hexdigest()

    def classify(self, crop, part):
        if not crop.size or min(crop.shape[:2]) < 4:
            return self._unknown()
        model = self.models[part]
        label, _, neighbors, _ = model.findNearest(features(crop)[None], model.getDefaultK())
        label = int(label)
        if not 0 <= label < len(LABELS):
            raise ValueError("OpenCV classifier returned an invalid class")
        name = LABELS[label]
        fraction = float(np.mean(neighbors == label))
        # Correct neutral-color collapse only when pixels strongly support a hue.
        direct = dominant_color(crop, method="hsv")
        if (name in {"black", "gray", "unknown"} and
                direct["name"] not in {"black", "gray", "white", "unknown"} and
                direct["dominant_fraction"] >= .50):
            return direct
        return {"name": name, "label": COLOR_LABELS[name], "dominant_fraction": fraction}
