"""Quality gates, association decisions and privacy boundaries without model downloads."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from backend.multicam.association import associate_tracks
from backend.multicam.config import PipelineConfig
from backend.multicam.face import FaceSampler, REFERENCE, align_face, public_face_summary, select_faces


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


class FaceAssociationTests(unittest.TestCase):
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

    def test_invalid_embedding_is_not_face_evidence(self):
        tracks = [track("A", 1, 0, vector()), track("B", 1, 8, np.full(512, np.nan))]
        self.assertEqual(associate_tracks(tracks, options())[0]["method"], "clothing")


if __name__ == "__main__":
    unittest.main()
