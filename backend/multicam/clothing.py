"""Human-readable clothing attributes and temporal agreement, not identity confidence."""
from collections import Counter
import math

import cv2
import numpy as np

from backend.ai.clothing.clothing_colors import COLOR_LABELS, dominant_color, estimate_clothing_colors

METHOD = "central_body_lab_kmeans_temporal_vote_v1"


def describe_clothing(image: np.ndarray, box: list[float]) -> dict:
    return estimate_clothing_colors(image, box, enhance_low_light=True)


def _region_quality(image, region, other_boxes):
    height, width = image.shape[:2]
    left, top, right, bottom = region
    x, y, end_x, end_y = np.clip(region, 0, [width, height, width, height]).astype(int)
    crop = image[y:end_y, x:end_x]
    if min(crop.shape[:2]) < 4:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    visibility = np.ones(gray.shape, dtype=bool)
    for ox, oy, oX, oY in other_boxes:
        lx, ly = max(x, math.floor(ox)), max(y, math.floor(oy))
        rx, ry = min(end_x, math.ceil(oX)), min(end_y, math.ceil(oY))
        if lx < rx and ly < ry:
            visibility[ly-y:ry-y, lx-x:rx-x] = False
    visible = float(visibility.sum()) / max((right-left)*(bottom-top), 1)
    # Score geometry and texture independently of the predicted color.
    sharpness = min(float(cv2.Laplacian(gray, cv2.CV_32F).var()) / 100, 1)
    return float(np.sqrt(gray.size) * visible**2 * (.55 + .45*sharpness))


def describe_detected_clothing(image, people, parts, backpack_mask=None, pose=None):
    """Color each garment box only when it has a single plausible person owner."""
    results = [describe_clothing(image, box.tolist()) for box in people]
    height, width = image.shape[:2]
    upper_regions = []
    for index, (x, y, X, Y) in enumerate(people):
        others = np.delete(people, index, axis=0)
        w, h = X-x, Y-y
        for part, start, end in (("upper", .23, .52), ("lower", .52, .70)):
            region = (math.floor(x+w*.25), math.floor(y+h*start),
                      math.ceil(x+w*.75), math.ceil(y+h*end))
            if part == "upper":
                upper_regions.append(region)
            results[index][part]["frame_quality"] = _region_quality(image, region, others)
    garment_matches = set()
    for part in ("upper", "lower"):
        matches = {}
        for garment in parts.get(f"{part}_clothing", ()):
            if not np.isfinite(garment).all():
                continue
            x1, y1, x2, y2 = garment
            area = (x2 - x1) * (y2 - y1)
            if x2 <= x1 or y2 <= y1:
                continue
            owners = []
            for index, (px1, py1, px2, py2) in enumerate(people):
                overlap = max(0, min(px2, x2) - max(px1, x1)) * max(0, min(py2, y2) - max(py1, y1))
                if overlap / area >= .8:
                    owners.append(index)
            if len(owners) == 1:
                matches.setdefault(owners[0], []).append(garment)
        for index, boxes in matches.items():
            if len(boxes) == 1:
                garment_matches.add((index, part))
                x1, y1, x2, y2 = np.clip(boxes[0], 0, [width, height, width, height]).astype(int)
                results[index][part] = dominant_color(image[y1:y2, x1:x2], enhance_low_light=True)
                results[index][part]["frame_quality"] = _region_quality(
                    image, boxes[0], np.delete(people, index, axis=0))
                if part == "upper":
                    upper_regions[index] = boxes[0]
                results[index]["method"] = "garment_lab_kmeans_with_body_region_fallback"
    if backpack_mask is not None:
        if backpack_mask.shape != image.shape[:2] or backpack_mask.dtype != np.bool_:
            raise ValueError("Backpack mask must be boolean and match the video frame")
        for index, region in enumerate(upper_regions):
            x, y, X, Y = np.clip(region, 0, [width, height, width, height]).astype(int)
            blocked = backpack_mask[y:Y, x:X]
            results[index]["upper"]["backpack_fraction"] = 0.0
            if not blocked.any():
                continue
            remaining = ~blocked
            fraction = float(remaining.mean())
            crop = image[y:Y, x:X]
            previous_quality = results[index]["upper"]["frame_quality"]
            reject = bool(fraction < .40 or remaining.sum() < 24)
            color = dominant_color(crop, mask=remaining if not reject else np.zeros_like(remaining),
                                   enhance_low_light=True)
            results[index]["upper"] = {
                **color, "frame_quality": previous_quality * fraction**2 if not reject else 0.0,
                "backpack_fraction": round(1-fraction, 3), "excluded_from_vote": reject,
            }
    if pose is not None:
        for index, box in enumerate(people):
            missing = [part for part in ("upper", "lower") if (index, part) not in garment_matches]
            if not missing:
                continue
            x, y, right, bottom = map(int, box)
            regions = pose.regions(image, box)
            for part in missing:
                mask = regions.get(part)
                if mask is None:
                    continue
                total = mask.sum()
                if part == "upper" and backpack_mask is not None:
                    mask = mask & ~backpack_mask[y:bottom, x:right]
                retained = mask.sum() / total
                if mask.sum() < 24 or retained < .40:
                    continue
                color = dominant_color(image[y:bottom, x:right], mask=mask, enhance_low_light=True)
                prior = results[index][part]
                results[index][part] = {
                    **prior, **color, "frame_quality": prior["frame_quality"] * retained**2,
                    "excluded_from_vote": False, "region_source": "pose",
                }
                if part == "upper" and backpack_mask is not None:
                    results[index][part]["backpack_fraction"] = round(1 - retained, 3)
    return results


def _select_frames(samples, part):
    if len(samples) < 3 or any("time_seconds" not in s or "frame_quality" not in s[part] for s in samples):
        return samples
    chosen = []
    for sample in sorted(samples, key=lambda s: s[part]["frame_quality"], reverse=True):
        if sample[part]["frame_quality"] <= 0:
            continue
        if all(abs(sample["time_seconds"] - s["time_seconds"]) >= .25 for s in chosen):
            chosen.append(sample)
        if len(chosen) == 8:
            break
    return chosen if len(chosen) >= 3 else samples


def _upper_track_evidence(samples, eligible):
    """Discount missing masks near frames with verified torso occlusion."""
    blocked = [s for s in samples if s["upper"].get("excluded_from_vote", False)]
    if len(blocked) < 2:
        return eligible
    checked = sum("backpack_fraction" in s["upper"] for s in samples)
    if len(blocked) * 2 >= checked:
        # Repeated heavy occlusion needs positive evidence of visible fabric.
        partial = [s for s in eligible if s["upper"].get("backpack_fraction", 0) >= .10
                   and s["upper"]["name"] != "unknown" and "time_seconds" in s]
        if len(partial) < 2 or max(s["time_seconds"] for s in partial) - min(
                s["time_seconds"] for s in partial) < .25:
            return []
        return partial
    times = [s["time_seconds"] for s in blocked if "time_seconds" in s]
    return [s for s in eligible if s["upper"].get("backpack_fraction", 0) > 0
            or "time_seconds" not in s
            or all(abs(s["time_seconds"] - t) > .60 for t in times)]


def summarize_clothing(samples: list[dict], *, select_frames: bool = True,
                       require_track_evidence: bool = True) -> dict:
    """Vote separately for each garment, counting uncertain observations."""
    method = ("garment_lab_kmeans_with_body_region_fallback_temporal_vote"
              if any(sample["method"] in (
                  "garment_lab_kmeans_with_body_region_fallback",
                  "detected_garment_with_body_region_fallback",
              ) for sample in samples)
              else METHOD)
    if any(sample["method"] == "schp_predicted_mask_cnn" for sample in samples):
        method = "schp_predicted_mask_cnn_temporal_vote"
    if any(sample["method"] == "opencv_knn" for sample in samples):
        method = "opencv_knn_temporal_vote"
    if any(sample["method"] == "opencv_grabcut_hsv" for sample in samples):
        method = "opencv_grabcut_hsv_temporal_vote"
    summary = {"method": method, "approximate": True, "observations": len(samples)}
    for part in ("upper", "lower"):
        eligible = [sample for sample in samples if not sample[part].get("excluded_from_vote", False)]
        before_track_filter = len(eligible)
        if part == "upper" and require_track_evidence:
            eligible = _upper_track_evidence(samples, eligible)
        selected = _select_frames(eligible, part) if select_frames else eligible
        observations = [sample[part] for sample in selected]
        counts = Counter(item["name"] for item in observations if item["name"] != "unknown")
        ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        name, count = ranked[0] if ranked else ("unknown", 0)
        agreement = count / max(len(selected), 1)
        tied = len(ranked) > 1 and ranked[1][1] == count
        if agreement < .5 or tied:
            name = "unknown"
        region = "garment"
        if part == "upper" and name == "unknown" and method == "opencv_grabcut_hsv_temporal_vote":
            shoulders = [item.get("shoulder_color", {}) for item in observations]
            strong = [item for item in shoulders if item.get("name") != "unknown"
                      and item.get("dominant_fraction", 0) >= .70]
            shoulder_counts = Counter(item["name"] for item in strong)
            shoulder_ranked = shoulder_counts.most_common()
            if shoulder_ranked:
                candidate, support = shoulder_ranked[0]
                if support >= 3 and support / max(len(selected), 1) >= .80:
                    name, count = candidate, support
                    agreement = support / len(selected)
                    observations = [item for item in shoulders if item.get("name") is not None]
                    counts = shoulder_counts
                    ranked = shoulder_ranked
                    region = "shoulders"
        summary[part] = {
            "region": region,
            "name": name, "label": COLOR_LABELS[name],
            "vote_fraction": round(agreement, 3) if name != "unknown" else 0.0,
            "supporting_observations": count if name != "unknown" else 0,
            "valid_observations": sum(counts.values()),
            "selected_observations": len(selected),
            "excluded_observations": len(samples) - len(eligible),
            "track_evidence_exclusions": before_track_filter - len(eligible),
            "selected_frames": [sample["frame_index"] for sample in selected if "frame_index" in sample],
            "mean_dominant_fraction": round(float(np.mean([
                item["dominant_fraction"] for item in observations if item["name"] == name
            ])), 3) if name != "unknown" else 0.0,
            "alternatives": [{"name": color, "label": COLOR_LABELS[color], "count": number}
                             for color, number in ranked],
        }
        if method == "schp_predicted_mask_cnn_temporal_vote":
            scores = [item["model_score"] for item in observations if item["name"] == name and item.get("model_score") is not None]
            summary[part]["mean_model_score"] = round(float(np.mean(scores)), 3) if scores else None
    return summary
