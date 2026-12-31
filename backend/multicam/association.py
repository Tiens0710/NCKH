"""Conservative tracklet linking. Similarity is not identity probability."""
import numpy as np

from .appearance import normalize
from .config import PipelineConfig
from .face import unit_face_embedding


def face_vector(track: dict, config: PipelineConfig):
    face = track.get("face", {})
    if not config.face_enabled or face.get("status") != "available" or face.get("accepted_samples", 0) < config.face_min_samples:
        return None
    return unit_face_embedding(face.get("embedding", []))


def associate_tracks(tracks: list[dict], config: PipelineConfig) -> list[dict]:
    gallery: dict[str, list[dict]] = {}
    links: list[dict] = []
    for track in sorted(tracks, key=lambda item: (item["started_seconds"], item["camera_id"], item["local_track_id"])):
        track["global_person_id"] = None
        track["association_status"] = "insufficient_evidence"
        track["association_method"] = None
        track["best_similarity"] = None
        if track["sample_count"] < config.min_track_samples or not track.get("appearance"):
            continue
        vector = normalize(np.array(track["appearance"]))
        current_face = face_vector(track, config)
        candidates = []
        for person_id, history in gallery.items():
            # Never assign two overlapping tracks in the same camera to one identity.
            if any(old["camera_id"] == track["camera_id"] and
                   old["ended_seconds"] >= track["started_seconds"] for old in history):
                continue
            block_fallback = False
            if current_face is not None:
                for old in history:
                    if track["started_seconds"] - old["ended_seconds"] > config.max_transition_seconds:
                        continue
                    previous_face = face_vector(old, config)
                    if previous_face is not None and (
                        old["camera_id"] != track["camera_id"]
                        or float(current_face @ previous_face) < config.face_match_threshold
                    ):
                        block_fallback = True
                        break
            for old in history:
                if old["camera_id"] == track["camera_id"]:
                    continue
                gap = track["started_seconds"] - old["ended_seconds"]
                previous_face = face_vector(old, config)
                clothing_score = float(vector @ normalize(np.array(old["appearance"])))
                if current_face is not None and previous_face is not None:
                    # Simultaneous observations are possible across physical cameras.
                    if gap > config.max_transition_seconds:
                        continue
                    score = float(current_face @ previous_face)
                    candidates.append((score, person_id, old, "face", clothing_score))
                    # A disagreement between adequate face templates must not be
                    # overridden by the same-colour clothes on this pair.
                elif not block_fallback and gap <= config.max_transition_seconds:
                    if config.body_reid:
                        current_body = track.get("_body_embeddings")
                        previous_body = old.get("_body_embeddings")
                        if current_body is not None and previous_body is not None:
                            score = float((current_body @ previous_body.T).max())
                            if np.isfinite(score):
                                candidates.append((score, person_id, old, "body_reid", clothing_score))
                    elif gap >= 0:
                        candidates.append((clothing_score, person_id, old, "clothing", clothing_score))
        # Keep below-threshold competitors for the ambiguity margin, but only
        # prioritize face evidence when a face candidate meets its match threshold.
        if any(item[3] == "face" and item[0] >= config.face_match_threshold for item in candidates):
            candidates = [item for item in candidates if item[3] == "face"]
            threshold = config.face_match_threshold
        else:
            candidates = [item for item in candidates if item[3] != "face"]
            threshold = config.body_match_threshold if config.body_reid else config.match_threshold
        if not any(item[0] >= threshold for item in candidates):
            candidates = []
        # Compare different identity candidates, not multiple tracklets of one person.
        best_per_person = {}
        for item in candidates:
            if item[1] not in best_per_person or item[0] > best_per_person[item[1]][0]:
                best_per_person[item[1]] = item
        candidates = list(best_per_person.values())
        candidates.sort(key=lambda item: item[0], reverse=True)
        best_score = candidates[0][0] if candidates else None
        margin = candidates[0][0] - candidates[1][0] if len(candidates) > 1 else 1.0
        track["best_similarity"] = best_score
        required_margin = config.face_ambiguity_margin if candidates and candidates[0][3] == "face" else config.ambiguity_margin
        if candidates and margin < required_margin:
            track["association_status"] = "ambiguous"
            continue
        if candidates:
            score, person_id, previous, method, clothing_score = candidates[0]
            track["association_status"] = "candidate"
            track["association_method"] = method
            links.append({"from_track": previous["track_key"], "to_track": track["track_key"],
                          "global_person_id": person_id, "similarity": round(score, 5),
                          "method": method, "clothing_similarity": round(clothing_score, 5),
                          "status": "candidate", "gap_seconds": round(track["started_seconds"] - previous["ended_seconds"], 3)})
        else:
            person_id = f"P{len(gallery) + 1:04d}"
            gallery[person_id] = []
            track["association_status"] = "new_candidate"
        track["global_person_id"] = person_id
        gallery[person_id].append(track)
    return links
