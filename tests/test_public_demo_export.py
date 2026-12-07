import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from backend.multicam.public_demo import export_public_demo


class PublicDemoExportTests(unittest.TestCase):
    def test_clean_video_and_annotated_video_are_separate_assets(self):
        cache = Path(__file__).resolve().parents[1] / ".cache" / "worker-tests"
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as folder:
            output = Path(folder)
            (output / "previews").mkdir()
            (output / "previews/clothing-overview.jpg").write_bytes(b"overview")
            (output / "clean.mp4").write_bytes(b"clean-video")
            (output / "annotated.mp4").write_bytes(b"annotated-video")
            camera = dict(camera_id="CAM-1", name="Camera", width=960, height=540, fps=6,
                          duration_seconds=1, timeline_start_seconds=0, frames_sampled=3,
                          frames=[], media_path="clean.mp4", annotated_media_path="annotated.mp4")
            result = dict(schema_version=1, simulation=True, provenance="test", appearance_method="test",
                          links=[], metrics={}, detector=dict(name="test", device="cpu", fine_tuned=False),
                          config=dict(frame_stride=2, detection_threshold=.5, match_threshold=.8),
                          cameras=[camera], tracks=[dict(track_key="CAM-1:1", appearance=[1, 0],
                              face=dict(status="available", accepted_samples=2, embedding=[.1] * 512),
                              association_method="face")])
            with zipfile.ZipFile(export_public_demo(result, output)) as archive:
                payload = json.loads(archive.read("result.json"))
                self.assertEqual(archive.read(payload["cameras"][0]["raw_media_path"]), b"clean-video")
                self.assertEqual(archive.read(payload["cameras"][0]["media_path"]), b"annotated-video")
                self.assertNotIn("embedding", payload["tracks"][0]["face"])
                self.assertNotIn("appearance", payload["tracks"][0])
                self.assertEqual(payload["tracks"][0]["face"]["accepted_samples"], 2)
                self.assertEqual(payload["tracks"][0]["association_method"], "face")
