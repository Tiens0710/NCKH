"""Video-to-tracklets pipeline, with dependency injection for verification."""
from __future__ import annotations

import hashlib
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Callable, Protocol

import cv2
import numpy as np

from .appearance import METHOD, describe_person, normalize
from .association import associate_tracks
from .clothing import describe_detected_clothing, summarize_clothing
from .config import PipelineConfig
from .face import FaceSampler, carry_face_boxes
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
                       face_analyzer=None, copy_input_media: bool = False, clothing_analyzer=None) -> dict:
    if config.face_enabled and face_analyzer is None:
        raise ValueError("Face analysis enabled but the configured face adapter was not loaded")
    if config.clothing_method != "lab" and clothing_analyzer is None:
        raise ValueError("Configured color adapter was not loaded")
    face_sampler = FaceSampler(config, face_analyzer) if config.face_enabled else None
    people_only = (os.environ.get("MULTICAM_FAST_INFERENCE") == "1"
                   and config.person_checkpoint is not None and not config.person_from_coco
                   and config.face_recognizer == "adaface" and hasattr(face_analyzer, "display_boxes")
                   and config.clothing_method == "opencv_grabcut_hsv" and clothing_analyzer is not None)
    from .enhancements import BodyReID, ClothingPose, crop_quality

    pose = ClothingPose(config.device) if config.clothing_pose else None
    body = BodyReID(config.device) if config.body_reid else None
    backpack_masker = None
    attribute_interval = config.attribute_interval_seconds or (0.5 if clothing_analyzer is not None else 0.0)
    if os.environ.get("MULTICAM_MASK_BACKPACK") == "1":
        from .backpack import BackpackMasker
        backpack_masker = BackpackMasker(device=config.device)
    output.mkdir(parents=True, exist_ok=True)
    (output / "crops").mkdir(exist_ok=True)
    (output / "media").mkdir(exist_ok=True)
    start = time.perf_counter()
    cameras, all_tracks = [], []
    processed, inference_seconds = 0, 0.0
    body_seconds = 0.0
    clothing_seconds = face_seconds = 0.0
    clothing_calls = backpack_calls = 0
    input_threshold = config.track_low_threshold if config.tracker == "bytetrack" else config.detection_threshold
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
        body_samples = {}
        last_face_boxes = {}
        last_clothing = {}
        last_clothing_scan = {}
        next_clothing_scan = 0.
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
                if people_only:
                    rows = detector.predict(image, input_threshold, part_threshold=config.detection_threshold,
                                            detect_parts=False)
                elif config.tracker == "bytetrack":
                    rows = detector.predict(image, input_threshold, part_threshold=config.detection_threshold)
                else:
                    rows = detector.predict(image, input_threshold)
                for region in source.distant_regions:
                    rows = detector.predict_people_roi(image, config.detection_threshold, region, rows)
                rows = np.asarray(rows, dtype=np.float32).reshape(-1, 6)
                inference_seconds += time.perf_counter() - inference_start
                valid, features = [], []
                for row in rows:
                    if not np.isfinite(row).all() or row[5] != 0 or row[4] < input_threshold:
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
                detections = np.asarray(valid, dtype=np.float32).reshape(-1, 6)
                parts = getattr(detector, "part_detections", {})
                visible_indices = np.flatnonzero(detections[:, 4] >= config.detection_threshold)
                vectors = np.asarray(features, dtype=np.float32).reshape(-1, 64)
                # Update on empty frames as well: motion prediction and expiry must advance.
                tracked = tracker.update(detections, image, vectors, timestamp)
                visible_set = set(visible_indices.tolist())
                assigned = {int(row[7]): int(row[4]) for row in np.asarray(tracked).reshape(-1, 8)
                            if int(row[7]) in visible_set}
                clothing = {}
                fresh_clothing = set()
                attribute_start = time.perf_counter()
                due = timestamp + 1e-6 >= next_clothing_scan
                new_tracks = any(local_id not in last_clothing for local_id in assigned.values())
                if clothing_analyzer is not None:
                    # Only refresh new or due tracked people; all visible boxes still participate in mask matching.
                    selected = [i for i, detection_index in enumerate(visible_indices)
                                if detection_index in assigned and
                                timestamp-last_clothing_scan.get(assigned[detection_index], float("-inf"))+1e-6 >= attribute_interval]
                    if selected:
                        backpack_mask = backpack_masker(image) if backpack_masker is not None else None
                        backpack_calls += int(backpack_masker is not None)
                        clothing_calls += 1
                        descriptions = clothing_analyzer.describe(image, detections[visible_indices,:4], backpack_mask,
                                                                  target_indices=selected)
                        if len(descriptions) != len(selected):
                            raise RuntimeError("Clothing adapter returned an incorrect result count")
                        for i, description in zip(selected, descriptions):
                            detection_index = visible_indices[i]
                            local_id = assigned[detection_index]
                            last_clothing[local_id] = description
                            last_clothing_scan[local_id] = timestamp
                            fresh_clothing.add(detection_index)
                    for detection_index, local_id in assigned.items():
                        if local_id in last_clothing:
                            clothing[detection_index] = last_clothing[local_id]
                elif len(visible_indices) and (attribute_interval == 0 or due or new_tracks):
                    backpack_mask = backpack_masker(image) if backpack_masker is not None else None
                    backpack_calls += int(backpack_masker is not None)
                    clothing_calls += 1
                    descriptions = describe_detected_clothing(image, detections[visible_indices,:4], parts, backpack_mask, pose)
                    clothing = dict(zip(visible_indices, descriptions))
                    fresh_clothing.update(clothing)
                    next_clothing_scan = timestamp + attribute_interval
                    for detection_index, local_id in assigned.items():
                        last_clothing[local_id] = clothing[detection_index]
                else:
                    for detection_index, local_id in assigned.items():
                        if local_id in last_clothing:
                            clothing[detection_index] = last_clothing[local_id]
                clothing_seconds += time.perf_counter() - attribute_start
                observations = []
                face_people = []
                tracked_detection_indices = set()
                for row in np.asarray(tracked).reshape(-1, 8):
                    local_id, detection_index = int(row[4]), int(row[7])
                    if detection_index not in visible_set:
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
                    if body is not None:
                        body_start = time.perf_counter()
                        others = [detections[i, :4] for i in visible_indices if i != detection_index]
                        quality = crop_quality(image, box, others)
                        if quality > 0:
                            bucket = int(timestamp / .5)
                            candidates = body_samples.setdefault(local_id, {})
                            if bucket not in candidates or quality > candidates[bucket][0]:
                                x1, y1, x2, y2 = map(int, box)
                                candidates[bucket] = (quality, cv2.resize(image[y1:y2, x1:x2], (128, 256)))
                                if len(candidates) > 4:
                                    del candidates[min(candidates, key=lambda value: candidates[value][0])]
                        body_seconds += time.perf_counter() - body_start
                    if detection_index in fresh_clothing:
                        track["_clothing_samples"].append({
                            **clothing[detection_index], "frame_index": index, "time_seconds": timestamp,
                        })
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
                                         "clothing_colors": clothing.get(detection_index, {})})
                # Show high-confidence detections during tracker confirmation.
                for detection_index in visible_indices:
                    row = detections[detection_index]
                    if detection_index not in tracked_detection_indices:
                        face_people.append({"track_key": f"pending:{detection_index}", "xyxy": row[:4].tolist(), "eligible": False})
                        observations.append({"xyxy": row[:4].tolist(), "score": round(float(row[4]), 5),
                                             "local_track_id": None, "track_key": None,
                                             "clothing_colors": clothing.get(detection_index, {})})
                face_boxes = parts.get("face")
                if face_sampler is not None:
                    face_start = time.perf_counter()
                    if hasattr(face_analyzer, "display_boxes"):
                        face_analyzer.display_boxes = None
                    set_face_boxes = getattr(face_analyzer, "set_face_boxes", None)
                    if set_face_boxes is not None:
                        set_face_boxes(parts.get("face"))
                    face_sampler.observe(image, face_people, timestamp, source.camera_id)
                    if hasattr(face_analyzer, "display_boxes"):
                        face_boxes = carry_face_boxes(last_face_boxes, face_analyzer.display_boxes, face_people,
                                                     timestamp, config.face_sample_interval_seconds)
                    face_seconds += time.perf_counter() - face_start
                frame = {"frame_index": index, "time_seconds": round(timestamp, 6), "detections": observations}
                if face_boxes is not None:
                    frame["face_boxes"] = [
                        [float(x1), float(y1), float(x2), float(y2)]
                        for x1, y1, x2, y2 in np.clip(np.asarray(face_boxes).reshape(-1, 4), 0, [width, height, width, height])
                        if np.isfinite([x1, y1, x2, y2]).all() and x2 > x1 and y2 > y1
                    ]
                frames.append(frame)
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
            if body is not None:
                body_start = time.perf_counter()
                pending = [(local_id, crop) for local_id, values in body_samples.items()
                           for _, crop in values.values()]
                for start_index in range(0, len(pending), 32):
                    batch = pending[start_index:start_index + 32]
                    for (local_id, _), vector in zip(batch, body.embed([crop for _, crop in batch]), strict=True):
                        tracks[local_id].setdefault("_body_embeddings", []).append(vector)
                for track in tracks.values():
                    if "_body_embeddings" in track:
                        track["_body_embeddings"] = np.asarray(track["_body_embeddings"], np.float32)
                body_seconds += time.perf_counter() - body_start
            for track in tracks.values():
                track["appearance"] = normalize(track.pop("_feature_sum")).round(7).tolist()
                track["clothing_colors"] = summarize_clothing(track.pop("_clothing_samples"))
                track["face"] = (face_sampler.summary(track["track_key"]) if face_sampler is not None
                                 else {"status": "disabled", "accepted_samples": 0, "attempts": 0})
                if face_sampler is not None and config.face_save_crops:
                    best = face_sampler.best_crop(track["track_key"])
                    if best is not None:
                        relative = Path("face-crops") / f"{source.camera_id}-{track['local_track_id']}.jpg"
                        path = output / relative
                        path.parent.mkdir(exist_ok=True)
                        if not cv2.imwrite(str(path), best["image"]):
                            raise OSError(f"Cannot write face crop {path.name}")
                        track["face_crop"] = {"path": relative.as_posix(), "time_seconds": best["time_seconds"]}
                match_face = getattr(face_analyzer, "match", None)
                if match_face is not None:
                    embedding = track["face"].get("embedding")
                    track["face_id"] = (match_face(np.asarray(embedding, dtype=np.float32))
                                        if embedding is not None else "Unknown")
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
    for track in all_tracks:
        track.pop("_body_embeddings", None)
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
              "detector": detector.metadata,
              "tracker": ("BoxMOT ByteTrack" if config.tracker == "bytetrack"
                          else "BoxMOT StrongSORT with external HSV descriptors"),
              "appearance_method": "osnet_ain_x1_0_with_quality_filtered_crops" if body is not None else METHOD,
              "face_analysis": face_metadata,
              "clothing_analysis": clothing_analyzer.metadata if clothing_analyzer is not None else {"method": "lab"},
              "limitations": ["Color appearance is not biometric identity or trained Re-ID.",
                              "Clothing vote_fraction is temporal agreement, not probability.",
                              "Cross-camera IDs and links are candidates; thresholds are not calibrated accuracy.",
                              "Face matching requires quality-gated samples; missing faces provide no identity evidence.",
                              "Simulated camera timelines are user-configured, not measured travel times."],
              "cameras": cameras, "tracks": all_tracks, "links": links,
              "metrics": {"sampled_frames": processed, "processing_seconds": round(duration, 3),
                          "inference_seconds": round(inference_seconds, 3),
                          "clothing_seconds": round(clothing_seconds, 3),
                          "face_seconds": round(face_seconds, 3), "body_reid_seconds": round(body_seconds, 3),
                          "clothing_calls": clothing_calls, "backpack_calls": backpack_calls,
                          "clothing_interval_seconds": attribute_interval,
                          "processing_fps": round(processed / max(duration, 1e-9), 3),
                          "inference_fps": round(processed / max(inference_seconds, 1e-9), 3)}}
    write_json(output / "result.json", result)
    progress({"stage": "completed", "progress": 1, "frames_processed": processed})
    return result
