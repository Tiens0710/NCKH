"""Estimate clothing colours with K-means in CIELAB.

This is an image heuristic, not a clothing segmentation model. Dominant fraction
describes pixel agreement and must not be interpreted as model confidence.
"""

from __future__ import annotations

import math
from typing import Literal

import cv2
import numpy as np


COLOR_LABELS = {
    "black": "đen/tối", "white": "trắng", "gray": "xám", "red": "đỏ",
    "orange": "cam", "brown": "nâu", "yellow": "vàng", "green": "xanh lá",
    "blue": "xanh dương", "purple": "tím", "pink": "hồng",
    "beige": "be", "unknown": "chưa rõ",
}


_LIGHTNESS_LUT = np.rint(255 * (np.arange(256) / 255) ** .85).astype(np.uint8)


def dominant_color(region: np.ndarray, *, mask: np.ndarray | None = None,
                   enhance_low_light: bool = False, method: Literal["lab", "hsv"] = "lab") -> dict:
    unknown = {"name": "unknown", "label": COLOR_LABELS["unknown"], "dominant_fraction": 0.0}
    if region.size == 0 or min(region.shape[:2]) < 4:
        return unknown
    if mask is None:
        pixels = cv2.resize(region, (32, 32), interpolation=cv2.INTER_AREA)
    else:
        if mask.shape != region.shape[:2] or mask.dtype != np.bool_:
            raise ValueError("Clothing mask must be boolean and match the image size")
        selected = region[mask]
        if len(selected) < 4:
            return unknown
        indices = np.arange(1024, dtype=np.int64) * len(selected) // 1024
        pixels = selected[indices].reshape(32, 32, 3)
    if method == "hsv":
        def classify(image):
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).reshape(-1, 3)
            return _vote_hsv(hsv, np.ones(len(hsv), dtype=np.int32))
    elif method == "lab":
        classify = _classify_pixels
    else:
        raise ValueError(f"Unsupported clothing color method: {method}")
    result = classify(pixels)
    if enhance_low_light and result["name"] == "black":
        lab = cv2.cvtColor(pixels, cv2.COLOR_BGR2LAB)
        # Require an existing color signal before lifting shadows. This keeps
        # a mild cast on neutral dark fabric from being promoted to a hue.
        if np.median(lab[..., 0]) <= 95 and np.median(np.ptp(pixels, axis=2)) >= 20:
            lab[..., 0] = _LIGHTNESS_LUT[lab[..., 0]]
            candidate = classify(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR))
            if (candidate["name"] not in {"black", "gray", "white", "unknown"}
                    and candidate["dominant_fraction"] >= .45):
                return candidate
    return result


def _classify_pixels(pixels: np.ndarray) -> dict:
    lab = cv2.cvtColor(pixels.astype(np.float32) / 255, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    distinct = np.unique(lab, axis=0)
    k = min(5, len(distinct))
    if k == 1:
        hsv = cv2.cvtColor(pixels[:1, :1], cv2.COLOR_BGR2HSV)
        counts = np.array([len(lab)])
    else:
        # Deterministic initialization without changing OpenCV's global RNG.
        order = np.lexsort((lab[:, 2], lab[:, 1], lab[:, 0]))
        initial = np.empty(len(lab), dtype=np.int32)
        initial[order] = np.arange(len(lab)) * k // len(lab)
        _, clusters, centers = cv2.kmeans(
            lab, k, initial, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 20, .2),
            1, cv2.KMEANS_USE_INITIAL_LABELS,
        )
        bgr = cv2.cvtColor(centers[None], cv2.COLOR_LAB2BGR)
        hsv = cv2.cvtColor(np.rint(np.clip(bgr, 0, 1) * 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
        counts = np.bincount(clusters.ravel(), minlength=k)
    return _vote_hsv(hsv, counts)


def _vote_hsv(hsv: np.ndarray, counts: np.ndarray) -> dict:
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    names = np.full(h.shape, "unknown", dtype="<U7")
    # Preserve a dark hue when the cluster has a strong absolute color signal.
    # The absolute spread prevents weak tints on near-black fabric from
    # appearing strongly saturated due to HSV's relative saturation.
    channel_spread = s.astype(np.int32) * v.astype(np.int32) / 255
    dark_chromatic = (v >= 32) & (v < 75) & (s >= 100) & (channel_spread >= 14)
    names[(v < 75) & ~dark_chromatic] = "black"
    neutral = (s < 45) & (v >= 75)
    names[neutral & (v >= 205)] = "white"
    names[neutral & (v < 205)] = "gray"
    chromatic = ((s >= 45) & (v >= 75)) | dark_chromatic
    for name, mask in (
        ("red", (h < 10) | (h >= 170)),
        ("orange", (h >= 10) & (h < 23)),
        ("yellow", (h >= 23) & (h < 35)),
        ("green", (h >= 35) & (h < 85)),
        ("blue", (h >= 85) & (h < 130)),
        ("purple", (h >= 130) & (h < 155)),
        ("pink", (h >= 155) & (h < 170)),
    ):
        names[chromatic & mask] = name
    names[chromatic & (h >= 5) & (h < 30) & (v < 150)] = "brown"
    # Shades assigned to the same name vote together.
    values, codes = np.unique(names, return_inverse=True)
    totals = np.bincount(codes.ravel(), weights=counts)
    winner = int(totals.argmax())
    fraction = float(totals[winner] / counts.sum())
    name = str(values[winner]) if fraction >= 0.35 else "unknown"
    return {"name": name, "label": COLOR_LABELS[name], "dominant_fraction": round(fraction, 3)}


def estimate_clothing_colors(frame: np.ndarray, xyxy: list[float], *,
                             enhance_low_light: bool = False) -> dict:
    """Use box-relative torso/leg regions, avoiding head, edges and feet."""
    result = {"method": "central_body_lab_kmeans_v1", "approximate": True}
    empty = frame[:0, :0]
    if len(xyxy) != 4 or not all(math.isfinite(float(c)) for c in xyxy):
        return {**result, "upper": dominant_color(empty), "lower": dominant_color(empty)}
    x1, y1, x2, y2 = map(float, xyxy)
    width, height = x2 - x1, y2 - y1
    # Hip / upper-thigh sampling also works with shorts; sampling down to the
    # calves makes exposed skin dominate the clothing estimate.
    for key, start, end in (("upper", 0.23, 0.52), ("lower", 0.52, 0.70)):
        left = max(0, min(frame.shape[1], math.floor(x1 + width * 0.25)))
        right = max(0, min(frame.shape[1], math.ceil(x1 + width * 0.75)))
        top = max(0, min(frame.shape[0], math.floor(y1 + height * start)))
        bottom = max(0, min(frame.shape[0], math.ceil(y1 + height * end)))
        region = frame[top:bottom, left:right] if width >= 12 and height >= 32 and right > left and bottom > top else empty
        result[key] = dominant_color(region, enhance_low_light=enhance_low_light)
    return result
