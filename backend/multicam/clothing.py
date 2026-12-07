"""Human-readable clothing attributes and temporal agreement, not identity confidence."""
from collections import Counter

import numpy as np

from backend.ai.clothing_colors import COLOR_LABELS, estimate_clothing_colors

METHOD = "central_body_hsv_temporal_vote_v2"


def describe_clothing(image: np.ndarray, box: list[float]) -> dict:
    return estimate_clothing_colors(image, box)


def summarize_clothing(samples: list[dict]) -> dict:
    """Require a majority over all observations, including uncertain observations."""
    summary = {"method": METHOD, "approximate": True, "observations": len(samples)}
    for part in ("upper", "lower"):
        observations = [sample[part] for sample in samples]
        counts = Counter(item["name"] for item in observations if item["name"] != "unknown")
        ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        name, count = ranked[0] if ranked else ("unknown", 0)
        agreement = count / max(len(samples), 1)
        tied = len(ranked) > 1 and ranked[1][1] == count
        if agreement < .5 or tied:
            name = "unknown"
        summary[part] = {
            "name": name, "label": COLOR_LABELS[name],
            "vote_fraction": round(agreement, 3) if name != "unknown" else 0.0,
            "supporting_observations": count if name != "unknown" else 0,
            "valid_observations": sum(counts.values()),
            "mean_dominant_fraction": round(float(np.mean([
                item["dominant_fraction"] for item in observations if item["name"] == name
            ])), 3) if name != "unknown" else 0.0,
            "alternatives": [{"name": color, "label": COLOR_LABELS[color], "count": number}
                             for color, number in ranked],
        }
    return summary
