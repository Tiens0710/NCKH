"""Export a self-contained viewer package from one completed experiment."""
import json
import zipfile
from pathlib import Path

from .face import public_face_summary
from .ranking import build_search_index


def export_public_demo(result: dict, output: Path, source: dict | None = None) -> Path:
    """Only include viewer data, rendered clips and overview; never worker files."""
    camera_keys = ("camera_id", "name", "width", "height", "fps", "duration_seconds",
                   "timeline_start_seconds", "frames_sampled", "frames")
    track_keys = ("track_key", "camera_id", "local_track_id", "global_person_id",
                  "association_status", "started_seconds", "ended_seconds", "sample_count",
                  "best_score", "best_similarity", "clothing_colors")
    payload = {key: result[key] for key in ("schema_version", "simulation", "provenance",
                                            "appearance_method", "links", "metrics")}
    payload["mode"] = "recorded_inference"
    payload["face_analysis"] = result.get("face_analysis", {"enabled": False})
    payload["detector"] = {key: result["detector"][key] for key in ("name", "device", "fine_tuned")}
    if "resolution" in result["detector"]:
        payload["detector"]["resolution"] = result["detector"]["resolution"]
    payload["config"] = {key: result["config"][key] for key in ("frame_stride", "detection_threshold", "match_threshold")}
    payload["source"] = source or {"name": "MARS", "url": "https://zheng-lab.cecs.anu.edu.au/Project/project_mars.html"}
    payload["cameras"], payload["tracks"] = [], []
    assets = []
    for camera in result["cameras"]:
        item = {key: camera[key] for key in camera_keys}
        for key in ("timeline_known", "location", "source_kind"):
            if key in camera:
                item[key] = camera[key]
        item["media_path"] = f"{camera['camera_id']}.mp4"
        payload["cameras"].append(item)
        assets.append((output / camera["annotated_media_path"], item["media_path"]))
        item["raw_media_path"] = f"{camera['camera_id']}-raw.mp4"
        assets.append((output / camera["media_path"], item["raw_media_path"]))
    for track in result["tracks"]:
        item = {key: track[key] for key in track_keys if key in track}
        if "face" in track:
            item["face"] = public_face_summary(track["face"])
        if "association_method" in track:
            item["association_method"] = track["association_method"]
        payload["tracks"].append(item)
    payload["search_index"] = build_search_index(payload["tracks"])
    target = output / "public-demo.zip"
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("result.json", json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2))
        for path, name in assets:
            archive.write(path, name)
        archive.write(output / "previews" / "clothing-overview.jpg", "overview.jpg")
    return target
