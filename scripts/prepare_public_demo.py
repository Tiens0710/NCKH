"""Import a viewer-only Kaggle bundle and create video posters for the public site."""
import argparse
import json
import zipfile
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]


def prepare(bundle: Path) -> None:
    target = ROOT / "frontend" / "public" / "demo" / "mars"
    with zipfile.ZipFile(bundle) as archive:
        data = json.loads(archive.read("result.json"))
        allowed = {"result.json", "overview.jpg"}
        for camera in data["cameras"]:
            name = camera["media_path"]
            if Path(name).name != name or not name.endswith(".mp4"):
                raise ValueError("Unexpected media filename in public bundle")
            allowed.add(name)
        if set(archive.namelist()) != allowed:
            raise ValueError("Public bundle contains unexpected files")
        target.mkdir(parents=True, exist_ok=True)
        for name in allowed:
            (target / name).write_bytes(archive.read(name))
    for camera in data["cameras"]:
        capture = cv2.VideoCapture(str(target / camera["media_path"]))
        try:
            capture.set(cv2.CAP_PROP_POS_MSEC, 800)
            ok, frame = capture.read()
        finally:
            capture.release()
        if not ok or not cv2.imwrite(str(target / f"{camera['camera_id']}.jpg"), frame):
            raise RuntimeError(f"Could not render poster for {camera['camera_id']}")
    print(f"Prepared {len(data['cameras'])} camera videos and posters at {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    prepare(parser.parse_args().bundle)
