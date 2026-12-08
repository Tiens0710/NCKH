"""Video-to-tracklets pipeline, with dependency injection for verification."""
from __future__ import annotations

import hashlib
import logging
import shutil
import time
from pathlib import Path
from typing import Callable, Protocol

import cv2
import numpy as np

from .appearance import METHOD, describe_person, normalize
from .association import associate_tracks
from .clothing import describe_clothing, summarize_clothing
from .config import PipelineConfig
from .face import FaceSampler
from .storage import write_json
from .video_io import H264Writer

LOGGER = logging.getLogger(__name__)


class Detector(Protocol):
    metadata: dict

    def predict(self, image: np.ndarray, threshold: float) -> np.ndarray:
        """Return float32 Nx6 [x1,y1,x2,y2,score,class=0], source pixels."""


class Tracker(Protocol):
    def update(self, detections: np.ndarray, image: np.ndarray, features: np.ndarray,
               timestamp: float) -> np.ndarray:
        """Return Nx8 [xyxy,track_id,score,class,detection_index]."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def process_experiment(config: PipelineConfig, output: Path, detector: Detector,
                       tracker_factory: Callable[[float], Tracker],
                       progress: Callable[[dict], None] = lambda state: None,
                       face_analyzer=None, copy_input_media: bool = False) -> dict:
    if config.face_enabled and face_analyzer is None:
        raise ValueError("Face analysis enabled but the RetinaFace/AdaFace adapter was not loaded")
    face_sampler = FaceSampler(config, face_analyzer) if config.face_enabled else None
    output.mkdir(parents=True, exist_ok=True)
    (output / "crops").mkdir(exist_ok=True)
    (output / "media").mkdir(exist_ok=True)
    start = time.perf_counter()
    cameras, all_tracks = [], []
    processed, inference_seconds = 0, 0.0
    for camera_index, source in enumerate(config.cameras):
        capture = cv2.VideoCapture(str(source.video_path))
        if not capture.isOpened():
            capture.release()
            raise ValueError(f"Cannot decode {source.camera_id}: {source.video_path.name}")
        fps, total = capture.get(cv2.CAP_PROP_FPS), int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width, height = int(capture.get(3)), int(capture.get(4))
        if not np.isfinite(fps) or fps <= 0 or min(width, height, total) <= 0:
            capture.release()
            raise ValueError(f"Invalid video metadata: {source.camera_id}")
        tracks, frames = {}, []
        last_report = 0.0
        writer = None
        try:
            tracker = tracker_factory(fps / config.frame_stride)
            media_path = output / "media" / f"{source.camera_id}.mp4"
            if copy_input_media:
                shutil.copyfile(source.video_path, media_path)
            else:
                writer = H264Writer(media_path, fps, width, height)
            index = 0
            while True:
                ok, image = capture.read()
                if not ok:
                    break
                if writer is not None:
                    writer.write(image)
                if index % config.frame_stride:
                    index += 1
                    continue
                timestamp = index / fps
                inference_start = time.perf_counter()
                rows = np.asarray(detector.predict(image, config.detection_threshold), dtype=np.float32).reshape(-1, 6)
                inference_seconds += time.perf_counter() - inference_start
                valid, features, clothing = [], [], []
                for row in rows:
                    if not np.isfinite(row).all() or row[5] != 0 or row[4] < config.detection_threshold:
                        continue
                    row = row.copy()
                    row[[0, 2]] = np.clip(row[[0, 2]], 0, width)
                    row[[1, 3]] = np.clip(row[[1, 3]], 0, height)
                    try:
                        feature = describe_person(image, row[:4])
                    except ValueError:
                        continue
                    valid.append(row)
                    features.append(feature)
                    clothing.append(describe_clothing(image, row[:4].tolist()))
                detections = np.asarray(valid, dtype=np.float32).reshape(-1, 6)
                vectors = np.asarray(features, dtype=np.float32).reshape(-1, 64)
                # Update on empty frames as well: motion prediction and expiry must advance.
                tracked = tracker.update(detections, image, vectors, timestamp)
                observations = []
                face_people = []
                tracked_detection_indices = set()
                for row in np.asarray(tracked).reshape(-1, 8):
                    local_id, detection_index = int(row[4]), int(row[7])
                    if detection_index < 0 or detection_index >= len(detections):
                        continue
                    tracked_detection_indices.add(detection_index)
                    key = f"{source.camera_id}:{local_id}"
                    score = float(row[5])
                    box = detections[detection_index, :4].tolist()
                    global_time = source.timeline_start_seconds + timestamp
                    track = tracks.setdefault(local_id, {
                        "track_key": key, "camera_id": source.camera_id, "local_track_id": local_id,
                        "started_seconds": global_time, "ended_seconds": global_time,
                        "sample_count": 0, "best_score": -1.0, "_feature_sum": np.zeros(64, np.float32),
                        "_clothing_samples": [],
                    })
                    track["ended_seconds"] = global_time
                    track["sample_count"] += 1
                    track["_feature_sum"] += vectors[detection_index] * score
                    track["_clothing_samples"].append(clothing[detection_index])
                    face_people.append({"track_key": key, "xyxy": box})
                    if score > track["best_score"]:
                        x1, y1, x2, y2 = map(int, box)
                        crop_path = output / "crops" / f"{source.camera_id}-{local_id}.jpg"
                        if not cv2.imwrite(str(crop_path), image[y1:y2, x1:x2]):
                            raise OSError(f"Cannot write crop {crop_path.name}")
                        track.update(best_score=score, best_frame=index, best_box=box,
                                     crop_path=f"crops/{crop_path.name}")
                    observations.append({"xyxy": box, "score": round(score, 5),
                                         "local_track_id": local_id, "track_key": key,
                                         "clothing_colors": clothing[detection_index]})
                # Show detections during StrongSORT confirmation, without inventing an ID.
                for detection_index, row in enumerate(detections):
                    if detection_index not in tracked_detection_indices:
                        face_people.append({"track_key": f"pending:{detection_index}", "xyxy": row[:4].tolist(), "eligible": False})
                        observations.append({"xyxy": row[:4].tolist(), "score": round(float(row[4]), 5),
                                             "local_track_id": None, "track_key": None,
                                             "clothing_colors": clothing[detection_index]})
                if face_sampler is not None:
                    face_sampler.observe(image, face_people, timestamp, source.camera_id)
                frames.append({"frame_index": index, "time_seconds": round(timestamp, 6), "detections": observations})
                processed += 1
                now = time.perf_counter()
                if now - last_report >= 2 or index + config.frame_stride >= total:
                    progress({"stage": "tracking", "camera_id": source.camera_id,
                              "frames_processed": processed, "camera_frame": index + 1,
                              "camera_frames_total": total,
                              "progress": round((camera_index + min((index + 1) / total, 1)) / len(config.cameras), 4),
                              "processing_elapsed_seconds": round(now - start, 2)})
                    LOGGER.info("%s frame %s/%s | %s sampled frames | %.1fs", source.camera_id, index + 1, total, processed, now - start)
                    last_report = now
                index += 1
            if not frames:
                raise ValueError(f"No readable frames in {source.camera_id}")
            for track in tracks.values():
                track["appearance"] = normalize(track.pop("_feature_sum")).round(7).tolist()
                track["clothing_colors"] = summarize_clothing(track.pop("_clothing_samples"))
                track["face"] = (face_sampler.summary(track["track_key"]) if face_sampler is not None
                                 else {"status": "disabled", "accepted_samples": 0, "attempts": 0})
            cameras.append({"camera_id": source.camera_id, "name": source.name,
                            "timeline_start_seconds": source.timeline_start_seconds,
                            "fps": fps, "width": width, "height": height,
                            "duration_seconds": index / fps, "frames_sampled": len(frames),
                            "source_frames_decoded": index, "metadata_frame_count": total,
                            "input_sha256": sha256(source.video_path),
                            "media_path": f"media/{media_path.name}", "frames": frames})
            all_tracks.extend(tracks.values())
        finally:
            capture.release()
            if writer is not None:
                writer.close()
    links = associate_tracks(all_tracks, config)
    by_key = {track["track_key"]: track for track in all_tracks}
    for camera in cameras:
        for frame in camera["frames"]:
            for detection in frame["detections"]:
                track = by_key.get(detection["track_key"], {})
                detection.update(global_person_id=track.get("global_person_id"),
                                 association_status=track.get("association_status", "confirming"))
    duration = time.perf_counter() - start
    face_metadata = {**face_analyzer.metadata, "tracks_with_face": sum(t["face"]["status"] == "available" for t in all_tracks),
                     "tracks_total": len(all_tracks)} if face_sampler is not None else {"enabled": False}
    result = {"schema_version": "1.2", "simulation": config.simulation,
              "provenance": config.provenance, "config": config.model_dump(mode="json"),
              "detector": detector.metadata, "tracker": "BoxMOT StrongSORT with external HSV descriptors",
              "appearance_method": METHOD,
              "face_analysis": face_metadata,
              "limitations": ["Color appearance is not biometric identity or trained Re-ID.",
                              "Clothing colors are HSV estimates; vote_fraction is temporal agreement, not probability.",
                              "Cross-camera IDs and links are candidates; thresholds are not calibrated accuracy.",
                              "Face matching uses quality-gated AdaFace samples; missing faces provide no identity evidence.",
                              "Simulated camera timelines are user-configured, not measured travel times."],
              "cameras": cameras, "tracks": all_tracks, "links": links,
              "metrics": {"sampled_frames": processed, "processing_seconds": round(duration, 3),
                          "inference_seconds": round(inference_seconds, 3),
                          "processing_fps": round(processed / max(duration, 1e-9), 3),
                          "inference_fps": round(processed / max(inference_seconds, 1e-9), 3)}}
    write_json(output / "result.json", result)
    progress({"stage": "completed", "progress": 1, "frames_processed": processed})
    return result
