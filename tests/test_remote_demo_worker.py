"""CPU-only tests for public upload preprocessing; no external services."""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from backend.multicam.remote_worker import normalize_video
from backend.multicam.video_io import H264Writer


class RemoteVideoTests(unittest.TestCase):
    def setUp(self):
        self.temp_root = Path(__file__).resolve().parents[1] / ".cache" / "worker-tests"
        self.temp_root.mkdir(parents=True, exist_ok=True)

    def test_normalize_limits_resolution_and_sampling(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as directory:
            source, target = Path(directory) / "input.mp4", Path(directory) / "output.mp4"
            writer = H264Writer(source, 12, 1280, 720)
            try:
                for _ in range(12): writer.write(np.full((720, 1280, 3), 120, dtype=np.uint8))
            finally: writer.close()
            normalize_video(source, target)
            capture = cv2.VideoCapture(str(target))
            try:
                self.assertEqual(capture.get(cv2.CAP_PROP_FPS), 10)
                self.assertEqual(capture.get(cv2.CAP_PROP_FRAME_COUNT), 10)
                self.assertEqual(capture.get(cv2.CAP_PROP_FRAME_WIDTH), 1280)
                self.assertEqual(capture.get(cv2.CAP_PROP_FRAME_HEIGHT), 720)
            finally: capture.release()

    def test_rejects_non_video(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as directory:
            source = Path(directory) / "bad.bin"
            source.write_bytes(b"not a video")
            with self.assertRaises(ValueError): normalize_video(source, Path(directory) / "out.mp4")

    def test_low_fps_video_is_not_upsampled(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as directory:
            source, target = Path(directory) / "input.mp4", Path(directory) / "output.mp4"
            writer = H264Writer(source, 4, 160, 90)
            try:
                for _ in range(8): writer.write(np.zeros((90, 160, 3), dtype=np.uint8))
            finally: writer.close()
            normalize_video(source, target)
            capture = cv2.VideoCapture(str(target))
            try:
                self.assertEqual(capture.get(cv2.CAP_PROP_FPS), 4)
                self.assertEqual(capture.get(cv2.CAP_PROP_FRAME_COUNT), 8)
                self.assertEqual(capture.get(cv2.CAP_PROP_FRAME_WIDTH), 160)
            finally: capture.release()

    def test_large_video_is_capped_at_1280(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as directory:
            source, target = Path(directory) / "input.mp4", Path(directory) / "output.mp4"
            writer = H264Writer(source, 4, 1600, 900)
            try:
                for _ in range(4): writer.write(np.zeros((900, 1600, 3), dtype=np.uint8))
            finally: writer.close()
            normalize_video(source, target)
            capture = cv2.VideoCapture(str(target))
            try:
                self.assertEqual(capture.get(cv2.CAP_PROP_FRAME_WIDTH), 1280)
                self.assertEqual(capture.get(cv2.CAP_PROP_FRAME_HEIGHT), 720)
            finally: capture.release()


if __name__ == "__main__": unittest.main()
