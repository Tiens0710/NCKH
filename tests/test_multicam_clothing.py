import json
import tempfile
import unittest
from pathlib import Path

import av
import numpy as np

from backend.multicam.clothing import describe_clothing, summarize_clothing
from backend.multicam.config import CameraSource, PipelineConfig
from backend.multicam.pipeline import process_experiment
from backend.multicam.report import render_overview, render_videos, track_rows
from backend.multicam.video_io import H264Writer


class ClothingTests(unittest.TestCase):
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

            def predict(self, image, threshold):
                return np.array([[10, 10, 90, 110, .95, 0]], np.float32)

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
            config = PipelineConfig(frame_stride=1, cameras=[
                CameraSource(camera_id="A", name="A", video_path=video),
                CameraSource(camera_id="B", name="B", video_path=video, timeline_start_seconds=8),
            ])
            output = root / "result"
            result = process_experiment(config, output, Detector(), Tracker)
            self.assertEqual(result["schema_version"], "1.1")
            track = result["tracks"][0]
            self.assertEqual(track["clothing_colors"]["upper"]["name"], "blue")
            self.assertEqual(track["clothing_colors"]["lower"]["name"], "black")
            self.assertEqual(track["clothing_colors"]["observations"], 6)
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
