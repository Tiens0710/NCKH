"""Export a self-contained viewer package from one completed experiment."""
import json
import zipfile
from pathlib import Path

from .face import public_face_summary
from .ranking import build_search_index


def build_public_demo_result(result: dict, source: dict | None = None) -> dict:
    """Build the sanitized viewer JSON independently from its optional media files."""
    camera_keys = ("camera_id", "name", "width", "height", "fps", "duration_seconds",
                   "timeline_start_seconds", "frames_sampled", "frames")
    track_keys = ("track_key", "camera_id", "local_track_id", "global_person_id",
                  "association_status", "started_seconds", "ended_seconds", "sample_count",
                  "best_score", "best_similarity", "clothing_colors")
    payload = {key: result[key] for key in ("schema_version", "simulation", "provenance",
                                            "appearance_method", "links", "metrics")}
    payload["mode"] = "recorded_inference"
    payload["clothing_analysis"] = result.get("clothing_analysis", {"method": "lab"})
    payload["face_analysis"] = result.get("face_analysis", {"enabled": False})
    payload["detector"] = {key: result["detector"][key] for key in ("name", "device", "fine_tuned")}
    if "resolution" in result["detector"]:
        payload["detector"]["resolution"] = result["detector"]["resolution"]
    if person := result["detector"].get("person_detector"):
        payload["detector"]["person_detector"] = {
            key: person[key] for key in ("name", "weights_sha256", "fine_tuned")
        }
        if "precision" in person:
            payload["detector"]["person_detector"]["precision"] = person["precision"]
    payload["config"] = {key: result["config"][key] for key in ("frame_stride", "detection_threshold", "match_threshold")}
    payload["source"] = source or {"name": "MARS", "url": "https://zheng-lab.cecs.anu.edu.au/Project/project_mars.html"}
    payload["cameras"], payload["tracks"] = [], []
    for camera in result["cameras"]:
        item = {key: camera[key] for key in camera_keys}
        for key in ("timeline_known", "location", "source_kind"):
            if key in camera:
                item[key] = camera[key]
        item["media_path"] = f"{camera['camera_id']}.mp4"
        payload["cameras"].append(item)
        item["raw_media_path"] = f"{camera['camera_id']}-raw.mp4"
    for track in result["tracks"]:
        item = {key: track[key] for key in track_keys if key in track}
        if "face" in track:
            item["face"] = public_face_summary(track["face"])
        if "association_method" in track:
            item["association_method"] = track["association_method"]
        payload["tracks"].append(item)
    payload["search_index"] = build_search_index(payload["tracks"])
    return payload


def export_public_demo(result: dict, output: Path, source: dict | None = None) -> Path:
    """Build a portable ZIP after all annotated media is ready."""
    payload = build_public_demo_result(result, source)
    target = output / "public-demo.zip"
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("result.json", json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2))
        for private_camera, camera in zip(result["cameras"], payload["cameras"], strict=True):
            archive.write(output / private_camera["annotated_media_path"], camera["media_path"])
            archive.write(output / private_camera["media_path"], camera["raw_media_path"])
        archive.write(output / "previews" / "clothing-overview.jpg", "overview.jpg")
    return target
