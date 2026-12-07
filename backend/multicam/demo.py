"""Build three H.264 camera simulations from one real person video."""
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from .storage import write_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEMO_ROOT = PROJECT_ROOT / "test_data" / "multicam"


def create_demo(output: Path = DEMO_ROOT, source: Path | None = None) -> Path:
    import av

    source = source or PROJECT_ROOT / "test_data" / "people-detection.mp4"
    if not source.is_file():
        raise FileNotFoundError(source)
    output.mkdir(parents=True, exist_ok=True)
    cameras = []
    for index, name in enumerate(("Cổng vào", "Hành lang", "Sân trường")):
        capture = cv2.VideoCapture(str(source))
        container = None
        try:
            if not capture.isOpened():
                raise ValueError(f"Cannot open {source}")
            fps = capture.get(cv2.CAP_PROP_FPS)
            width, height = int(capture.get(3)), int(capture.get(4))
            if not np.isfinite(fps) or fps <= 0 or min(width, height) <= 0:
                raise ValueError("Invalid source video metadata")
            path = output / f"CAM-{index + 1:02d}.mp4"
            container = av.open(str(path), mode="w")
            stream = container.add_stream("libx264", rate=Fraction(fps).limit_denominator(1000))
            stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
            stream.options = {"crf": "22", "preset": "fast"}
            capture.set(cv2.CAP_PROP_POS_FRAMES, round(2 * fps))
            count = 0
            for _ in range(round(3 * fps)):
                ok, image = capture.read()
                if not ok:
                    raise ValueError("Demo source ended before expected clip")
                if index == 1:
                    image = cv2.convertScaleAbs(image, alpha=.9, beta=12)
                elif index == 2:
                    image = cv2.flip(image, 1)
                frame = av.VideoFrame.from_ndarray(image, format="bgr24")
                for packet in stream.encode(frame):
                    container.mux(packet)
                count += 1
            for packet in stream.encode():
                container.mux(packet)
            cameras.append({"camera_id": f"CAM-{index + 1:02d}", "name": name,
                            "video_path": path.name, "timeline_start_seconds": index * 8})
        finally:
            capture.release()
            if container is not None:
                container.close()
    manifest = output / "manifest.json"
    write_json(manifest, {"cameras": cameras, "simulation": True, "frame_stride": 2,
                         "provenance": "Three transformed copies of source seconds 2–5 of people-detection.mp4; artificial camera labels and timeline. Same source person, not independent camera footage or a Re-ID benchmark."})
    return manifest


if __name__ == "__main__":
    print(create_demo())
