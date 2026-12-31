"""Quality gates, association decisions and privacy boundaries without model downloads."""
from contextlib import nullcontext
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

import numpy as np

from backend.multicam.association import associate_tracks
from backend.multicam.config import PipelineConfig
from backend.multicam.face import FaceSampler, REFERENCE, align_face, carry_face_boxes, public_face_summary, select_faces
from backend.multicam.face_models import RetinaFaceAdaFace, RetinaFaceArcFace


def options(**fields):
    return PipelineConfig(cameras=[dict(camera_id=c, name=c, video_path=f"{c}.mp4") for c in ("A", "B")],
                          face_enabled=True, face_checkpoint=Path("test.ckpt"), **fields)


def vector(index=0):
    value = np.zeros(512, np.float32)
    value[index] = 1
    return value


def temporary_workspace():
    root = Path(__file__).resolve().parents[1] / ".cache" / "face-tests"
    root.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=root)


def track(camera, key, start, face=None, appearance=None):
    return dict(camera_id=camera, local_track_id=key, track_key=f"{camera}:{key}", started_seconds=start,
                ended_seconds=start+3, sample_count=4, appearance=appearance or [1., 0.],
                face=dict(status="available", accepted_samples=2, embedding=face.tolist()) if face is not None else {})


class FaceQualityTests(unittest.TestCase):
    def test_face_evidence_survives_video_pipeline_but_not_public_export(self):
        from backend.multicam.pipeline import process_experiment
        from backend.multicam.video_io import H264Writer
        from backend.multicam.public_demo import export_public_demo
        import json
        import zipfile

        class Detector:
            metadata = dict(name="fixture", device="cpu", fine_tuned=False)
            def predict(self, image, threshold):
                return np.array([[0, 0, 112, 112, .99, 0]], np.float32)
        class Tracker:
            def update(self, detections, image, features, timestamp):
                return np.array([[0, 0, 112, 112, 1, .99, 0, 0]], np.float32)
        class Analyzer:
            metadata = dict(enabled=True, recognizer="test-only")
            def analyze(self, image, people, keys):
                return {key: dict(embedding=vector(), sharpness=100., size_pixels=64.) for key in keys}

        with temporary_workspace() as directory:
            root = Path(directory)
            video = root / "input.mp4"
            writer = H264Writer(video, 2, 112, 112)
            for _ in range(6):
                writer.write(np.full((112, 112, 3), (40, 80, 120), np.uint8))
            writer.close()
            config = options(frame_stride=1)
            for camera in config.cameras:
                camera.video_path = video
            output = root / "result"
            result = process_experiment(config, output, Detector(), lambda fps: Tracker(), face_analyzer=Analyzer())
            self.assertEqual(result["face_analysis"]["tracks_with_face"], 2)
            self.assertEqual(result["links"][0]["method"], "face")
            self.assertEqual(len(result["tracks"][0]["face"]["embedding"]), 512)
            (output / "previews").mkdir()
            (output / "previews/clothing-overview.jpg").write_bytes(b"fixture")
            for camera in result["cameras"]:
                camera["annotated_media_path"] = camera["media_path"]
            with zipfile.ZipFile(export_public_demo(result, output)) as archive:
                payload = json.loads(archive.read("result.json"))
                self.assertNotIn("embedding", payload["tracks"][0]["face"])

    def test_alignment_preserves_official_reference_and_bgr(self):
        image = np.full((112, 112, 3), (25, 90, 160), np.uint8)
        np.testing.assert_array_equal(align_face(image, REFERENCE), image)

    def test_rejects_tiny_blurred_ambiguous_or_multi_face_person(self):
        config = options(face_min_sharpness=0)
        image = np.full((160, 160, 3), 100, np.uint8)
        row = np.r_[20, 20, 100, 110, .99, REFERENCE.ravel()].astype(np.float32)
        person = dict(track_key="A:1", xyxy=[0, 0, 160, 160])
        self.assertEqual(set(select_faces(image, [row], [person], config)), {"A:1"})
        self.assertEqual(select_faces(image, [row], [person], options()), {})
        other = dict(track_key="A:2", xyxy=[0, 0, 150, 160])
        self.assertEqual(select_faces(image, [row], [person, other], config), {})
        self.assertEqual(select_faces(image, [row, row], [person], config), {})
        tiny = row.copy(); tiny[2:4] = [35, 40]
        self.assertEqual(select_faces(image, [tiny], [person], config), {})

    def test_landmarks_must_belong_to_detected_face(self):
        image = np.full((240, 240, 3), 100, np.uint8)
        row = np.r_[20, 20, 100, 110, .99, (REFERENCE + 100).ravel()]
        person = dict(track_key="A:1", xyxy=[0, 0, 110, 200])
        self.assertEqual(select_faces(image, [row], [person], options(face_min_sharpness=0)), {})

    def test_consistency_checks_each_accepted_sample(self):
        embeddings = iter([vector(), .8 * vector() + .6 * vector(1),
                           .4 * vector() + np.sqrt(.84) * vector(1)])
        class Analyzer:
            def analyze(self, image, people, keys):
                return {key: dict(embedding=next(embeddings), sharpness=100., size_pixels=64.) for key in keys}
        sampler = FaceSampler(options(), Analyzer())
        person = [dict(track_key="A:1", xyxy=[0, 0, 100, 100])]
        for timestamp in (0, 1, 2):
            sampler.observe(np.zeros((100, 100, 3), np.uint8), person, timestamp, "A")
        self.assertEqual(sampler.summary("A:1")["accepted_samples"], 2)

    def test_arcface_required_proposal_cannot_be_missing(self):
        adapter = RetinaFaceArcFace.__new__(RetinaFaceArcFace)
        adapter.config = SimpleNamespace(face_require_rfdetr=True, face_detection_threshold=.9)
        adapter.face_boxes = None
        adapter.detector = SimpleNamespace(detect_faces=lambda *args, **kwargs: self.fail("unexpected detection"))
        with patch.dict("sys.modules", {"torch": SimpleNamespace(inference_mode=nullcontext)}):
            self.assertEqual(adapter.analyze(None, [], set()), {})

    def test_arcface_invalid_query_is_unknown(self):
        adapter = RetinaFaceArcFace.__new__(RetinaFaceArcFace)
        adapter.config = options()
        adapter.gallery = {"person": vector()}
        self.assertEqual(adapter.match(np.full(512, np.nan)), "Unknown")

    def test_sampling_rate_budgets_consistency_and_finite_templates(self):
        class Fake:
            calls = 0
            def analyze(self, image, people, keys):
                self.calls += 1
                embedding = vector(1 if self.calls == 2 else 0)
                return {key: dict(embedding=embedding, sharpness=100., size_pixels=64.) for key in keys}
        fake = Fake(); sampler = FaceSampler(options(face_max_samples=2, face_max_attempts=3), fake)
        person = [dict(track_key="A:1", xyxy=[0, 0, 100, 100])]
        for time in (0, .1, .5, 1, 1.5, 2, 3, 4):
            sampler.observe(np.zeros((100, 100, 3), np.uint8), person, time, "A")
        result = sampler.summary("A:1")
        self.assertEqual(fake.calls, 3)
        self.assertEqual(result["status"], "available")
        self.assertEqual(result["accepted_samples"], 2)
        self.assertEqual(result["rejections"]["inconsistent_face"], 1)
        self.assertNotIn("embedding", public_face_summary(result))
        # Another camera starts at zero and has its own sampling clock.
        sampler.observe(np.zeros((100, 100, 3), np.uint8), [dict(track_key="B:1", xyxy=[0, 0, 100, 100])], 0, "B")
        self.assertEqual(fake.calls, 4)

    def test_missing_face_stays_insufficient_and_no_model_is_silently_disabled(self):
        class Empty:
            def analyze(self, *args): return {}
        sampler = FaceSampler(options(), Empty())
        sampler.observe(np.zeros((100, 100, 3), np.uint8), [dict(track_key="A:1", xyxy=[0, 0, 100, 100])], 0, "A")
        self.assertEqual(sampler.summary("A:1")["status"], "insufficient_quality")
        self.assertNotIn("embedding", sampler.summary("A:1"))
        from backend.multicam.pipeline import process_experiment
        with temporary_workspace() as directory:
            with self.assertRaisesRegex(ValueError, "adapter was not loaded"):
                process_experiment(options(), Path(directory), None, None)

    def test_head_crop_uses_source_pixels_for_quality_and_alignment(self):
        import torch

        adapter = RetinaFaceAdaFace.__new__(RetinaFaceAdaFace)
        adapter.device = "cpu"
        adapter.config = options(face_min_sharpness=0)
        adapter.recognizer = lambda tensor: (torch.ones((len(tensor), 512)), None)
        person = {"track_key": "A:1", "xyxy": [0, 0, 120, 300]}
        frame = np.zeros((300, 120, 3), np.uint8)

        def analyze(scale):
            # Head crop is 120x126, enlarged exactly three times.
            row = np.r_[np.array([22, 32, 90, 105]) * scale, .99, (REFERENCE * scale).ravel()]
            adapter.detector = SimpleNamespace(detect_faces=lambda image, **_: [np.r_[row[:4]*3, row[4], row[5:]*3]]
                                               if image.shape[:2] == (378, 360) else [])
            return adapter.analyze(frame, [person], {"A:1"})

        self.assertEqual(analyze(1)["A:1"]["size_pixels"], 68)
        self.assertEqual(analyze(.5), {})


class FaceAssociationTests(unittest.TestCase):
    def test_face_overlay_follows_track_between_scans_without_surviving_a_gap(self):
        cache = {}
        person = {"track_key": "A:1", "xyxy": [10, 20, 70, 220]}
        face = [25, 25, 52, 55]
        np.testing.assert_array_equal(carry_face_boxes(cache, [face], [person], 0, 1), [face])
        person["xyxy"] = [20, 25, 80, 225]
        np.testing.assert_array_equal(carry_face_boxes(cache, None, [person], .9, 1), [[35, 30, 62, 60]])
        self.assertEqual(carry_face_boxes(cache, None, [], .95, 1), [])
        self.assertEqual(carry_face_boxes(cache, None, [person], .97, 1), [])

    def test_face_matches_despite_different_clothes_and_overlapping_camera_time(self):
        tracks = [track("A", 1, 0, vector()), track("B", 1, 1, vector(), [0., 1.])]
        links = associate_tracks(tracks, options())
        self.assertEqual(len(links), 1)
        self.assertEqual(links[0]["method"], "face")
        self.assertEqual(links[0]["status"], "candidate")

    def test_matching_clothes_cannot_override_conflicting_faces(self):
        tracks = [track("A", 1, 0, vector()), track("B", 1, 8, vector(1))]
        self.assertEqual(associate_tracks(tracks, options()), [])
        self.assertNotEqual(tracks[0]["global_person_id"], tracks[1]["global_person_id"])

    def test_missing_face_can_only_produce_explicit_clothing_candidate(self):
        tracks = [track("A", 1, 0), track("B", 1, 8, vector())]
        self.assertEqual(associate_tracks(tracks, options())[0]["method"], "clothing")

    def test_two_similar_face_identities_remain_ambiguous(self):
        tracks = [track("A", 1, 0, vector()), track("A", 2, 0, vector()), track("B", 1, 8, vector())]
        self.assertEqual(associate_tracks(tracks, options()), [])
        self.assertEqual(tracks[-1]["association_status"], "ambiguous")

    def test_same_camera_overlap_never_merges(self):
        tracks = [track("A", 1, 0, vector()), track("B", 1, 1, vector()), track("B", 2, 2, vector())]
        associate_tracks(tracks, options())
        self.assertNotEqual(tracks[1]["global_person_id"], tracks[2]["global_person_id"])

    def test_faceless_history_cannot_bypass_an_existing_face_disagreement(self):
        tracks = [track("A", 1, 0, vector()), track("B", 1, 8), track("C", 1, 16, vector(1))]
        links = associate_tracks(tracks, options())
        self.assertEqual(len(links), 1)
        self.assertNotEqual(tracks[1]["global_person_id"], tracks[2]["global_person_id"])

    def test_below_threshold_runner_up_still_counts_for_ambiguity(self):
        near = .54 * vector() + np.sqrt(1 - .54**2) * vector(1)
        best = .56 * vector() + np.sqrt(1 - .56**2) * vector(2)
        tracks = [track("A", 1, 0, best), track("A", 2, 0, near), track("B", 1, 8, vector())]
        self.assertEqual(associate_tracks(tracks, options()), [])
        self.assertEqual(tracks[-1]["association_status"], "ambiguous")

    def test_fallback_methods_consider_runner_up_below_threshold(self):
        for body_reid in (False, True):
            with self.subTest(body_reid=body_reid):
                config = options(body_reid=body_reid)
                threshold = config.body_match_threshold if body_reid else config.match_threshold
                high, low = threshold + .01, threshold - .01
                features = [[high, np.sqrt(1 - high**2)], [low, np.sqrt(1 - low**2)], [1., 0.]]
                tracks = [track("A", 1, 0, appearance=features[0]),
                          track("A", 2, 0, appearance=features[1]),
                          track("B", 1, 8, appearance=features[2])]
                if body_reid:
                    for item, feature in zip(tracks, features):
                        item["_body_embeddings"] = np.array([feature], dtype=np.float32)
                self.assertEqual(associate_tracks(tracks, config), [])
                self.assertEqual(tracks[-1]["association_status"], "ambiguous")

    def test_face_below_threshold_does_not_suppress_other_identity_fallback(self):
        tracks = [track("A", 1, 0, vector(1)), track("A", 2, 0), track("B", 1, 8, vector())]
        links = associate_tracks(tracks, options())
        self.assertEqual(len(links), 1)
        self.assertEqual(links[0]["from_track"], "A:2")
        self.assertEqual(links[0]["method"], "clothing")

    def test_reassociation_clears_stale_similarity(self):
        tracks = [track("A", 1, 0), track("B", 1, 8)]
        associate_tracks(tracks, options())
        self.assertIsNotNone(tracks[1]["best_similarity"])
        tracks[1]["sample_count"] = 1
        associate_tracks(tracks, options())
        self.assertIsNone(tracks[1]["best_similarity"])

    def test_same_camera_face_conflict_cannot_be_bypassed_by_faceless_history(self):
        tracks = [track("A", 1, 0, vector()), track("B", 1, 8), track("A", 2, 16, vector(1))]
        self.assertEqual(len(associate_tracks(tracks, options())), 1)
        self.assertNotEqual(tracks[0]["global_person_id"], tracks[2]["global_person_id"])

    def test_overflowing_embedding_does_not_create_face_evidence(self):
        tracks = [track("A", 1, 0, vector()), track("B", 1, 8, np.full(512, 1e30, np.float32))]
        self.assertEqual(associate_tracks(tracks, options())[0]["method"], "clothing")

    def test_invalid_embedding_is_not_face_evidence(self):
        tracks = [track("A", 1, 0, vector()), track("B", 1, 8, np.full(512, np.nan))]
        self.assertEqual(associate_tracks(tracks, options())[0]["method"], "clothing")


if __name__ == "__main__":
    unittest.main()
