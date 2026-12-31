"""Bounded face sampling and quality gates; no model imports or downloads here."""
from collections import Counter

import cv2
import numpy as np

from .appearance import normalize

REFERENCE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                      [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float64)


def carry_face_boxes(last, observed, people, seconds, max_age):
    """Carry display boxes only while their track remains visible between scans."""
    tracked = {p["track_key"]: np.asarray(p["xyxy"]) for p in people if p.get("eligible", True)}
    if observed is not None:
        last.clear()
        for box in observed:
            x1, y1, x2, y2 = box
            if not np.isfinite(box).all() or x2 <= x1 or y2 <= y1:
                continue
            owners = []
            for person in people:
                left, top, right, bottom = person["xyxy"]
                height = bottom - top
                if (left <= x1 < x2 <= right and top - .08 * height <= y1 < y2 <= top + .45 * height
                        and y2 - y1 <= .35 * height):
                    owners.append(person["track_key"])
            if len(owners) == 1 and owners[0] in tracked:
                key = owners[0]
                last.setdefault(key, []).append((seconds, np.asarray(box), tracked[key]))
    boxes = []
    for key, entries in list(last.items()):
        if key not in tracked or seconds - entries[0][0] > max_age:
            del last[key]
            continue
        # Multiple proposals in the same head region are ambiguous.
        if len(entries) != 1:
            continue
        _, box, original = entries[0]
        current = tracked[key]
        scale = (current[2:] - current[:2]) / (original[2:] - original[:2])
        boxes.append((box - np.tile(original[:2], 2)) * np.tile(scale, 2) + np.tile(current[:2], 2))
    return boxes


def align_face(image: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """Five-point similarity transform, original BGR pixels, 112x112 output."""
    points = np.asarray(landmarks, dtype=np.float64).reshape(5, 2)
    if not np.isfinite(points).all() or np.linalg.norm(points[1] - points[0]) < 8:
        raise ValueError("Invalid face landmarks")
    source_mean, target_mean = points.mean(0), REFERENCE.mean(0)
    source, target = points - source_mean, REFERENCE - target_mean
    variance = (source ** 2).sum() / len(points)
    u, singular, vt = np.linalg.svd(target.T @ source / len(points))
    signs = np.ones(2)
    if np.linalg.det(u @ vt) < 0:
        signs[-1] = -1
    rotation = u @ np.diag(signs) @ vt
    scale = float(singular @ signs) / max(variance, 1e-12)
    linear = scale * rotation
    offset = target_mean - linear @ source_mean
    transformed = points @ linear.T + offset
    if np.sqrt(np.mean(np.sum((transformed - REFERENCE) ** 2, axis=1))) > 6:
        raise ValueError("Face pose/alignment residual too large")
    matrix = np.column_stack((linear, offset)).astype(np.float32)
    return cv2.warpAffine(image, matrix, (112, 112), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def unit_face_embedding(value):
    vector = np.asarray(value, dtype=np.float32)
    if vector.shape != (512,) or not np.isfinite(vector).all():
        return None
    with np.errstate(over="ignore"):
        norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm < 1e-8:
        return None
    return vector / norm


def select_faces(image: np.ndarray, rows: np.ndarray, people: list[dict], config) -> dict:
    """Accept only unambiguous face-to-person assignments and original-pixel quality."""
    candidates = {person["track_key"]: [] for person in people}
    height, width = image.shape[:2]
    for row in rows:
        if len(row) != 15 or not np.isfinite(row).all() or row[4] < config.face_detection_threshold:
            continue
        x1, y1, x2, y2 = row[:4]
        if x1 < 0 or y1 < 0 or x2 > width or y2 > height or min(x2-x1, y2-y1) < config.face_min_size:
            continue
        landmarks = row[5:].reshape(5, 2)
        if np.any(landmarks < [x1, y1]) or np.any(landmarks > [x2, y2]):
            continue
        center = np.array([(x1+x2)/2, (y1+y2)/2])
        owners = []
        for person in people:
            px1, py1, px2, py2 = person["xyxy"]
            if px1 <= x1 and x2 <= px2 and py1 <= y1 and y2 <= py2 and center[1] <= py1 + .6*(py2-py1):
                owners.append(person["track_key"])
        if len(owners) != 1:
            continue
        crop = image[int(y1):int(y2), int(x1):int(x2)]
        sharpness = float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        if sharpness < config.face_min_sharpness:
            continue
        try:
            aligned = align_face(image, landmarks)
        except (ValueError, np.linalg.LinAlgError):
            continue
        candidates[owners[0]].append({"aligned": aligned, "detection_score": float(row[4]),
                                      "sharpness": sharpness, "size_pixels": float(min(x2-x1, y2-y1))})
    return {key: values[0] for key, values in candidates.items() if len(values) == 1}


class FaceSampler:
    def __init__(self, config, analyzer):
        self.config, self.analyzer, self.states, self.next_scan = config, analyzer, {}, {}

    def observe(self, image: np.ndarray, people: list[dict], timestamp: float, camera_id: str):
        if timestamp + 1e-6 < self.next_scan.get(camera_id, 0.):
            return
        eligible = []
        for person in people:
            if person.get("eligible") is False:
                continue
            state = self.states.setdefault(person["track_key"], {"samples": [], "attempts": 0, "next": 0., "rejections": Counter()})
            if (timestamp + 1e-6 >= state["next"] and state["attempts"] < self.config.face_max_attempts
                    and len(state["samples"]) < self.config.face_max_samples):
                eligible.append(person)
        if not eligible:
            return
        self.next_scan[camera_id] = timestamp + self.config.face_sample_interval_seconds
        # Detect faces once per sampled frame. Include all visible people for ownership checks.
        observations = self.analyzer.analyze(image, people, {p["track_key"] for p in eligible})
        for person in eligible:
            state = self.states[person["track_key"]]
            state["attempts"] += 1
            state["next"] = timestamp + self.config.face_sample_interval_seconds
            item = observations.get(person["track_key"])
            if item is None:
                state["rejections"]["no_unambiguous_quality_face"] += 1
                continue
            vector = unit_face_embedding(item["embedding"])
            if vector is None:
                state["rejections"]["invalid_embedding"] += 1
                continue
            if any(float(vector @ sample["embedding"]) < self.config.face_consistency_threshold
                   for sample in state["samples"]):
                state["rejections"]["inconsistent_face"] += 1
                continue
            sample = {**item, "embedding": vector}
            aligned = sample.pop("aligned", None)
            if self.config.face_save_crops and aligned is not None:
                best = state.get("best_crop")
                if best is None or item["sharpness"] > best["sharpness"]:
                    state["best_crop"] = {"image": aligned, "sharpness": item["sharpness"],
                                          "time_seconds": round(timestamp, 6)}
            state["samples"].append(sample)

    def best_crop(self, key: str):
        return self.states.get(key, {}).get("best_crop")

    def summary(self, key: str) -> dict:
        state = self.states.get(key, {"samples": [], "attempts": 0, "rejections": {}})
        samples = state["samples"]
        usable = len(samples) >= self.config.face_min_samples
        result = {"status": "available" if usable else "insufficient_quality", "accepted_samples": len(samples),
                  "attempts": state["attempts"], "rejections": dict(state["rejections"])}
        if samples:
            result["best_sharpness"] = round(max(s["sharpness"] for s in samples), 2)
            result["best_size_pixels"] = round(max(s["size_pixels"] for s in samples), 1)
        if usable:
            result["embedding"] = normalize(np.sum([s["embedding"] for s in samples], axis=0)).round(7).tolist()
        return result


def public_face_summary(value: dict) -> dict:
    """Allowlist: never export a biometric template to the public demo or JSON download."""
    return {key: value[key] for key in ("status", "accepted_samples", "attempts", "rejections",
                                        "best_sharpness", "best_size_pixels") if key in value}
