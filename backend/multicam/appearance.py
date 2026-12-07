"""Clothing-color baseline, explicitly NOT a trained person Re-ID network."""
import cv2
import numpy as np

METHOD = "upper_lower_hsv_histogram_v1"
DIMENSION = 64


def normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32)
    norm = np.linalg.norm(vector)
    if not np.isfinite(vector).all() or norm < 1e-8:
        raise ValueError("Appearance vector is empty or non-finite")
    return vector / norm


def describe_person(image: np.ndarray, box: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    x1, y1, x2, y2 = np.asarray(box).astype(int)
    x1, x2 = max(0, x1), min(width, x2)
    y1, y2 = max(0, y1), min(height, y2)
    crop = image[y1:y2, x1:x2]
    if crop.shape[0] < 4 or crop.shape[1] < 4:
        raise ValueError("Person crop is too small")
    h, w = crop.shape[:2]
    parts = []
    for top, bottom in ((0.2, 0.55), (0.55, 0.9)):
        region = crop[int(h * top):max(int(h * bottom), int(h * top) + 1), int(w * .2):max(int(w * .8), int(w * .2) + 1)]
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        for channel, bins, maximum in ((0, 16, 180), (1, 8, 256), (2, 8, 256)):
            hist = cv2.calcHist([hsv], [channel], None, [bins], [0, maximum]).ravel()
            parts.append(hist / max(float(hist.sum()), 1))
    return normalize(np.concatenate(parts))
