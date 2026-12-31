"""Optional pose fallback and bounded whole-body Re-ID sampling."""
from __future__ import annotations

import cv2
import numpy as np

from backend.ai.appearance.reid import embed_images, load_extractor


class ClothingPose:
    def __init__(self, device="auto"):
        from ultralytics import YOLO
        self.model = YOLO("yolov8n-pose.pt")
        self.device = None if device == "auto" else device

    def regions(self, image, box):
        x, y, right, bottom = map(int, box)
        crop = image[y:bottom, x:right]
        if min(crop.shape[:2]) < 16 or crop.shape[0] < 48:
            return {}
        result = self.model.predict(crop, device=self.device, imgsz=192, conf=.4, verbose=False)[0]
        if result.keypoints is None or len(result.keypoints) != 1:
            return {}
        return pose_masks(result.keypoints.data[0].cpu().numpy(), crop.shape[:2])


def pose_masks(points, shape):
    """Select only interior torso and thigh pixels with visible landmarks."""
    if points.shape != (17, 3) or not np.isfinite(points).all():
        return {}
    regions = {}
    for part, groups in (("upper", [(5, 6, 11, 12)]), ("lower", [(11, 13), (12, 14)])):
        mask = np.zeros(shape, np.uint8)
        for ids in groups:
            keypoints = points[list(ids)]
            if np.any(keypoints[:, 2] < .55):
                continue
            if part == "upper":
                left, right, hip_left, hip_right = keypoints[:, :2]
                corners = np.array([left, right, hip_right, hip_left])
                corners = corners.mean(axis=0) + .64 * (corners - corners.mean(axis=0))
            else:
                hip, knee = keypoints[:, :2]
                direction = knee - hip
                length = np.linalg.norm(direction)
                if length < 8:
                    continue
                side = np.array([-direction[1], direction[0]]) * .11
                start, end = hip + .20 * direction, hip + .70 * direction
                corners = np.array([start + side, end + side, end - side, start - side])
            cv2.fillConvexPoly(mask, corners.round().astype(np.int32), 1)
        if mask.sum() >= 24:
            regions[part] = mask.astype(bool)
    return regions


def crop_quality(image, box, others):
    x, y, right, bottom = box
    h, w = image.shape[:2]
    width, height = right - x, bottom - y
    if height < 48 or width < 16 or not .18 <= width / height <= .9:
        return 0.
    if min(x, y, w - right, h - bottom) < 2:
        return 0.
    area = width * height
    if any(max(0, min(right, bx) - max(x, ax)) * max(0, min(bottom, by) - max(y, ay)) > .3 * area
           for ax, ay, bx, by in others):
        return 0.
    left, top, right, bottom = map(int, box)
    gray = cv2.cvtColor(image[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
    sharpness = min(cv2.Laplacian(gray, cv2.CV_32F).var() / 100, 1)
    return float(np.sqrt(area) * (.5 + .5 * sharpness))


class BodyReID:
    def __init__(self, device="auto"):
        self.extractor = load_extractor(device)

    def embed(self, crops):
        # Torchreid accepts RGB NumPy images alongside paths.
        rgb = [cv2.cvtColor(image, cv2.COLOR_BGR2RGB) for image in crops]
        return embed_images(self.extractor, rgb)
