import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from backend.multicam.appearance import describe_person
from backend.multicam.association import associate_tracks
from backend.multicam.config import CameraSource, PipelineConfig
from backend.multicam.storage import write_json


def config() -> PipelineConfig:
    return PipelineConfig(cameras=[CameraSource(camera_id="A", name="A", video_path="a.mp4"),
                                   CameraSource(camera_id="B", name="B", video_path="b.mp4")])


def track(camera, local_id, start, end, feature, count=4):
    return {"track_key": f"{camera}:{local_id}", "camera_id": camera, "local_track_id": local_id,
            "started_seconds": start, "ended_seconds": end, "appearance": feature, "sample_count": count}


class AssociationTests(unittest.TestCase):
    def test_same_appearance_later_camera_links_candidate(self):
        tracks = [track("A", 1, 0, 3, [1, 0]), track("B", 1, 8, 10, [1, 0])]
        links = associate_tracks(tracks, config())
        self.assertEqual(len(links), 1)
        self.assertEqual(links[0]["status"], "candidate")
        self.assertEqual(tracks[0]["global_person_id"], tracks[1]["global_person_id"])

    def test_similar_people_ambiguous_match_remains_unassigned(self):
        tracks = [track("A", 1, 0, 3, [1, 0]), track("A", 2, 0, 3, [1, .01]),
                  track("B", 1, 8, 10, [1, 0])]
        self.assertEqual(associate_tracks(tracks, config()), [])
        self.assertIsNone(tracks[2]["global_person_id"])
        self.assertEqual(tracks[2]["association_status"], "ambiguous")

    def test_overlapping_same_camera_tracks_do_not_share_global_id(self):
        tracks = [track("A", 1, 0, 3, [1, 0]), track("B", 1, 8, 12, [1, 0]),
                  track("B", 2, 9, 12, [1, 0])]
        associate_tracks(tracks, config())
        self.assertNotEqual(tracks[1]["global_person_id"], tracks[2]["global_person_id"])

    def test_temporally_impossible_transition_is_rejected(self):
        for start in (1, 200):
            tracks = [track("A", 1, 0, 3, [1, 0]), track("B", 1, start, start + 2, [1, 0])]
            self.assertEqual(associate_tracks(tracks, config()), [])

    def test_low_similarity_and_short_track_rejected(self):
        tracks = [track("A", 1, 0, 3, [1, 0]), track("B", 1, 8, 10, [0, 1]),
                  track("B", 2, 11, 12, [1, 0], count=1)]
        self.assertEqual(associate_tracks(tracks, config()), [])
        self.assertIsNone(tracks[2]["global_person_id"])

    def test_descriptor_is_finite_normalized_and_color_discriminative(self):
        blue = np.full((100, 50, 3), (255, 0, 0), dtype=np.uint8)
        red = np.full((100, 50, 3), (0, 0, 255), dtype=np.uint8)
        first = describe_person(blue, np.array([0, 0, 50, 100]))
        second = describe_person(red, np.array([0, 0, 50, 100]))
        self.assertEqual(first.shape, (64,))
        self.assertAlmostEqual(float(np.linalg.norm(first)), 1, places=5)
        self.assertLess(float(first @ second), config().match_threshold)


class StrongSORTTests(unittest.TestCase):
    def test_external_features_track_and_expire_without_loading_reid(self):
        from backend.multicam.adapters import StrongSORTTracker

        tracker = StrongSORTTracker(sample_fps=2)
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        image[20:90, 20:60] = (50, 80, 120)
        detection = np.array([[20, 20, 60, 90, .95, 0]], dtype=np.float32)
        feature = describe_person(image, detection[0, :4]).reshape(1, -1)
        with patch("boxmot.trackers.common.appearance.resolve_batch_embeddings", side_effect=AssertionError("Unexpected lazy feature extraction")):
            # Supplied embeddings take the direct code path; no weight download is allowed.
            tracker.update(detection, image, feature, 0)
            rows = tracker.update(detection, image, feature, .5)
            self.assertEqual(len(rows), 1)
            for index in range(6):
                rows = tracker.update(np.empty((0, 6), np.float32), image, np.empty((0, 64), np.float32), index + 1)
            self.assertEqual(len(rows), 0)


class PipelineTests(unittest.TestCase):
    def test_empty_videos_produce_no_identity_and_playable_outputs(self):
        import av
        from backend.multicam.adapters import StrongSORTTracker
        from backend.multicam.pipeline import process_experiment
        from backend.multicam.video_io import H264Writer

        class EmptyDetector:
            metadata = {"name": "test-only empty detector"}

            def predict(self, image, threshold):
                return np.empty((0, 6), np.float32)

        root = Path(__file__).resolve().parents[1] / ".cache" / "multicam-tests"
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as directory:
            path = Path(directory)
            video = path / "blank.mp4"
            writer = H264Writer(video, 6, 100, 80)
            for _ in range(6):
                writer.write(np.zeros((80, 100, 3), np.uint8))
            writer.close()
            options = config()
            for camera in options.cameras:
                camera.video_path = video
            result = process_experiment(options, path / "result", EmptyDetector(), StrongSORTTracker)
            self.assertEqual(result["tracks"], [])
            self.assertEqual(result["links"], [])
            self.assertEqual(result["metrics"]["sampled_frames"], 6)
            with av.open(str(path / "result" / result["cameras"][0]["media_path"])) as encoded:
                self.assertEqual(encoded.streams.video[0].codec_context.name, "h264")
                self.assertEqual(len(list(encoded.decode(video=0))), 6)


class APITests(unittest.TestCase):
    def setUp(self):
        from backend.app.main import app
        self.client = TestClient(app)
        temporary_root = Path(__file__).resolve().parents[1] / ".cache" / "multicam-tests"
        temporary_root.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=temporary_root)
        self.root = Path(self.temporary.name)
        self.run_id = "32bb7146-af60-43aa-ac6e-f96dfed152d1"
        self.run_dir = self.root / self.run_id
        write_json(self.run_dir / "status.json", {"run_id": self.run_id, "status": "running"})
        self.patcher = patch("backend.app.routers.multicam.ROOT", self.root)
        self.patcher.start()

    def tearDown(self):
        self.client.close()
        self.patcher.stop()
        self.temporary.cleanup()

    def test_unfinished_result_and_invalid_uuid(self):
        self.assertEqual(self.client.get(f"/api/multicam/runs/{self.run_id}/result").status_code, 409)
        self.assertEqual(self.client.get("/api/multicam/runs/not-a-uuid").status_code, 422)

    def test_assets_only_allow_media_and_crops(self):
        (self.run_dir / "private.txt").write_text("not served")
        self.assertEqual(self.client.get(f"/api/multicam/runs/{self.run_id}/assets/private.txt").status_code, 404)

    def test_result_does_not_expose_face_template(self):
        write_json(self.run_dir / "status.json", {"status": "completed"})
        write_json(self.run_dir / "result.json", {"tracks": [{"face": {
            "status": "available", "accepted_samples": 2, "embedding": [.1] * 512}}]})
        response = self.client.get(f"/api/multicam/runs/{self.run_id}/result")
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("embedding", response.json()["tracks"][0]["face"])

    def test_duplicate_worker_launch_blocked_atomically(self):
        (self.root / "active.lock").write_text(self.run_id)
        self.assertEqual(self.client.post("/api/multicam/demo").status_code, 409)

    def test_upload_rejects_bad_offsets_and_wrong_extensions(self):
        files = [("files", ("a.mp4", b"x", "video/mp4")), ("files", ("b.mp4", b"x", "video/mp4"))]
        self.assertEqual(self.client.post("/api/multicam/upload", files=files, data={"offsets": "[]"}).status_code, 400)
        files[1] = ("files", ("b.exe", b"x", "application/octet-stream"))
        self.assertEqual(self.client.post("/api/multicam/upload", files=files, data={"offsets": "[0,8]"}).status_code, 400)

    def test_rejected_upload_leaves_no_partial_experiment(self):
        before = {path for path in self.root.iterdir() if path.name != ".jobs.guard"}
        files = [("files", ("a.mp4", b"oversized", "video/mp4")),
                 ("files", ("b.mp4", b"valid", "video/mp4"))]
        with patch("backend.app.routers.multicam.LIMIT", 3):
            response = self.client.post("/api/multicam/upload", files=files, data={"offsets": "[0,8]"})
        self.assertEqual(response.status_code, 413)
        self.assertEqual({path for path in self.root.iterdir() if path.name != ".jobs.guard"}, before)

    def test_empty_upload_and_busy_queue_clean_up_staging(self):
        before = {path for path in self.root.iterdir() if path.name != ".jobs.guard"}
        files = [("files", ("a.mp4", b"", "video/mp4")), ("files", ("b.mp4", b"x", "video/mp4"))]
        self.assertEqual(self.client.post("/api/multicam/upload", files=files, data={"offsets": "[0,8]"}).status_code, 400)
        self.assertEqual({path for path in self.root.iterdir() if path.name != ".jobs.guard"}, before)
        (self.root / "active.lock").write_text(self.run_id)
        before = {path for path in self.root.iterdir() if path.name != ".jobs.guard"}
        files[0] = ("files", ("a.mp4", b"x", "video/mp4"))
        self.assertEqual(self.client.post("/api/multicam/upload", files=files, data={"offsets": "[0,8]"}).status_code, 409)
        self.assertEqual({path for path in self.root.iterdir() if path.name != ".jobs.guard"}, before)

    def test_storage_error_cannot_leave_worker_lock(self):
        with patch("backend.app.routers.multicam.write_json", side_effect=OSError("Disk full")):
            self.assertEqual(self.client.post("/api/multicam/demo").status_code, 503)
        self.assertFalse((self.root / "active.lock").exists())

    def test_boolean_offsets_are_rejected(self):
        files = [("files", ("a.mp4", b"x", "video/mp4")), ("files", ("b.mp4", b"x", "video/mp4"))]
        self.assertEqual(self.client.post("/api/multicam/upload", files=files, data={"offsets": "[false,8]"}).status_code, 400)

    def test_dead_worker_is_marked_failed_and_releases_lock(self):
        write_json(self.run_dir / "owner.json", {"pid": 987654321})
        (self.root / "active.lock").write_text(self.run_id)
        with patch("backend.multicam.jobs.process_alive", return_value=False):
            response = self.client.get(f"/api/multicam/runs/{self.run_id}")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "failed")
        self.assertFalse((self.root / "active.lock").exists())

    def test_live_or_unverifiable_worker_keeps_its_lock(self):
        write_json(self.run_dir / "owner.json", {"pid": 123})
        for alive in (True, None):
            (self.root / "active.lock").write_text(self.run_id)
            with patch("backend.multicam.jobs.process_alive", return_value=alive):
                response = self.client.get(f"/api/multicam/runs/{self.run_id}")
            self.assertEqual(response.json()["status"], "running")
            self.assertTrue((self.root / "active.lock").exists())

    def test_missing_completed_result_is_an_actionable_error(self):
        write_json(self.run_dir / "status.json", {"run_id": self.run_id, "status": "completed"})
        self.assertEqual(self.client.get(f"/api/multicam/runs/{self.run_id}/result").status_code, 409)


class WorkerLifecycleTests(unittest.TestCase):
    def test_progress_cannot_reset_total_elapsed_clock(self):
        from backend.multicam.run import execute
        from backend.multicam.storage import read_json

        root = Path(__file__).resolve().parents[1] / ".cache" / "multicam-tests"
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as directory:
            directory = Path(directory)
            first, second = directory / "a.mp4", directory / "b.mp4"
            first.touch()
            second.touch()
            options = config()
            options.cameras[0].video_path = first
            options.cameras[1].video_path = second
            manifest = directory / "manifest.json"
            write_json(manifest, options.model_dump(mode="json"))
            run_id = "411a584e-33a7-4a59-954a-1fd30d272a5e"
            observed = []

            def process(options, output, detector, factory, progress, face_analyzer=None, copy_input_media=True):
                self.assertIsNone(face_analyzer)
                for elapsed in (-100, 1000, 0):
                    progress({"elapsed_seconds": elapsed, "stage": "tracking"})
                    observed.append(read_json(output / "status.json")["elapsed_seconds"])
                return {"tracks": [], "links": []}

            with patch("backend.multicam.run.ROOT", directory), \
                 patch("backend.multicam.adapters.RFDETRDetector"), \
                 patch("backend.multicam.pipeline.process_experiment", side_effect=process):
                self.assertEqual(execute(run_id, manifest), 0)
            self.assertTrue(all(0 <= elapsed < 60 for elapsed in observed))
            self.assertEqual(observed, sorted(observed))
            self.assertFalse((directory / "active.lock").exists())


if __name__ == "__main__":
    unittest.main()
