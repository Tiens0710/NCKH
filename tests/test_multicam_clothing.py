import json
import tempfile
import unittest
from pathlib import Path

import av
import numpy as np

from backend.multicam.clothing import describe_clothing, describe_detected_clothing, summarize_clothing
from backend.multicam.config import CameraSource, PipelineConfig
from backend.multicam.pipeline import process_experiment
from backend.multicam.report import render_overview, render_videos, track_rows
from backend.multicam.video_io import H264Writer


class ClothingTests(unittest.TestCase):
    def test_opencv_uncertain_torso_uses_consistent_visible_shoulders(self):
        samples = [
            {"method": "opencv_grabcut_hsv",
             "upper": {"name": "unknown", "dominant_fraction": .30,
                       "shoulder_color": {"name": "black", "dominant_fraction": .85}},
             "lower": {"name": "white", "dominant_fraction": .80}}
            for _ in range(5)
        ]
        result = summarize_clothing(samples)
        self.assertEqual(result["upper"]["name"], "black")
        self.assertEqual(result["upper"]["region"], "shoulders")
        self.assertEqual(result["lower"]["name"], "white")
        for sample in samples[:2]:
            sample["upper"]["shoulder_color"]["dominant_fraction"] = .60
        self.assertEqual(summarize_clothing(samples)["upper"]["name"], "unknown")

    def test_persistent_backpack_occlusion_does_not_vote_from_missing_masks(self):
        samples = []
        for i in range(6):
            upper = {"name": "unknown" if i < 4 else "black",
                     "dominant_fraction": .8, "backpack_fraction": .8 if i < 4 else 0.,
                     "excluded_from_vote": i < 4}
            lower = {"name": "blue", "dominant_fraction": .8}
            samples.append({"method": "test", "upper": upper, "lower": lower,
                            "time_seconds": i * .3, "frame_index": i})
        self.assertEqual(summarize_clothing(samples, require_track_evidence=False)["upper"]["name"], "black")
        result = summarize_clothing(samples)
        self.assertEqual(result["upper"]["name"], "unknown")
        self.assertEqual(result["upper"]["track_evidence_exclusions"], 2)
        self.assertEqual(result["lower"]["name"], "blue")

    def test_backpack_mask_recovers_fabric_and_excludes_fully_hidden_upper(self):
        image = np.zeros((100, 80, 3), np.uint8)
        image[23:52, 20:60] = (0, 0, 255)
        people = np.array([[0, 0, 80, 100]], dtype=float)
        mask = np.zeros(image.shape[:2], dtype=bool)
        mask[23:52, 20:44] = True
        image[mask] = 0
        baseline = describe_detected_clothing(image, people, {})[0]
        corrected = describe_detected_clothing(image, people, {}, mask)[0]
        self.assertEqual(baseline["upper"]["name"], "black")
        self.assertEqual(corrected["upper"]["name"], "red")
        self.assertEqual(baseline["lower"], corrected["lower"])
        mask[23:52, 20:60] = True
        hidden = describe_detected_clothing(image, people, {}, mask)[0]
        result = summarize_clothing([hidden])
        self.assertEqual(result["upper"]["name"], "unknown")
        self.assertEqual(result["upper"]["excluded_observations"], 1)

    def test_upper_and_lower_rank_frames_independently(self):
        samples = []
        for i in range(10):
            upper = {"name": "blue", "dominant_fraction": .8, "frame_quality": 10 - i}
            lower = {"name": "black", "dominant_fraction": .8, "frame_quality": i + 1}
            samples.append({"method": "test", "upper": upper, "lower": lower,
                            "time_seconds": float(i), "frame_index": i})
        result = summarize_clothing(samples)
        self.assertEqual(result["upper"]["selected_frames"], list(range(8)))
        self.assertEqual(result["lower"]["selected_frames"], list(range(9, 1, -1)))
        self.assertEqual(summarize_clothing(samples, select_frames=False)["upper"]["selected_frames"],
                         list(range(10)))

    def test_temporal_vote_keeps_uncertainty_and_ties(self):
        blue = describe_clothing(np.full((100, 50, 3), (255, 0, 0), np.uint8), [0, 0, 50, 100])
        red = describe_clothing(np.full((100, 50, 3), (0, 0, 255), np.uint8), [0, 0, 50, 100])
        unknown = describe_clothing(np.zeros((10, 10, 3), np.uint8), [0, 0, 3, 3])
        self.assertEqual(summarize_clothing([blue, red])["upper"]["name"], "unknown")
        summary = summarize_clothing([blue, blue, red, unknown])
        self.assertEqual(summary["upper"]["name"], "blue")
        self.assertEqual(summary["upper"]["vote_fraction"], .5)
        self.assertEqual(summary["upper"]["valid_observations"], 3)
        self.assertEqual(summarize_clothing([])["lower"]["name"], "unknown")

    def test_pipeline_exports_frame_and_track_colors_and_playable_overlays(self):
        class Detector:
            metadata = {"name": "synthetic-test"}

            def __init__(self):
                self.regions = []

            def predict(self, image, threshold):
                return np.array([[10, 10, 90, 110, .95, 0]], np.float32)

            def predict_people_roi(self, image, threshold, region, rows):
                self.regions.append(region)
                return rows

        class Tracker:
            def __init__(self, fps):
                pass

            def update(self, detections, image, features, timestamp):
                return np.array([[10, 10, 90, 110, 0, .95, 0, 0]], np.float32)

        temporary_root = Path(__file__).resolve().parents[1] / ".cache" / "multicam-tests"
        temporary_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as root:
            root = Path(root)
            image = np.zeros((120, 100, 3), np.uint8)
            image[10:70, 10:90] = (255, 0, 0)
            video = root / "input.mp4"
            writer = H264Writer(video, 6, 100, 120)
            for _ in range(6):
                writer.write(image)
            writer.close()
            regions = [(0.19, 0.32, 0.52, 0.68), (0.45, 0.32, 0.72, 0.63)]
            config = PipelineConfig(frame_stride=1, cameras=[
                CameraSource(camera_id="A", name="A", video_path=video, far_rois=regions),
                CameraSource(camera_id="B", name="B", video_path=video, timeline_start_seconds=8),
            ])
            output = root / "result"
            detector = Detector()
            result = process_experiment(config, output, detector, Tracker)
            self.assertEqual(detector.regions, regions * 6)
            self.assertEqual(result["schema_version"], "1.2")
            track = result["tracks"][0]
            self.assertEqual(track["clothing_colors"]["upper"]["name"], "blue")
            self.assertEqual(track["clothing_colors"]["lower"]["name"], "black")
            self.assertEqual(track["clothing_colors"]["observations"], 6)
            optimized = process_experiment(
                config.model_copy(update={"attribute_interval_seconds": .5}),
                root / "optimized", Detector(), Tracker)
            self.assertEqual(optimized["metrics"]["sampled_frames"], result["metrics"]["sampled_frames"])
            self.assertLess(optimized["metrics"]["clothing_calls"], result["metrics"]["clothing_calls"])
            self.assertEqual(optimized["tracks"][0]["clothing_colors"]["upper"]["name"], "blue")
            self.assertEqual(optimized["tracks"][0]["clothing_colors"]["observations"], 2)
            self.assertEqual(result["cameras"][0]["frames"][0]["detections"][0]["clothing_colors"]["upper"]["name"], "blue")
            self.assertFalse(any(key.startswith("_") for key in track))
            json.dumps(result, allow_nan=False)
            self.assertEqual(track_rows(result)[0]["Track"], 0)
            self.assertTrue(render_overview(result, output).is_file())
            render_videos(result, output)
            with av.open(str(output / result["cameras"][0]["annotated_media_path"])) as encoded:
                frames = list(encoded.decode(video=0))
                self.assertEqual(len(frames), 6)
                self.assertEqual(encoded.streams.video[0].codec_context.name, "h264")


if __name__ == "__main__":
    unittest.main()
