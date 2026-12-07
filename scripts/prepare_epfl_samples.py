"""Extract bounded raw research clips from official EPFL multi-camera videos.

Uses HTTP range-aware PyAV seeking; no bounding boxes or AI output are embedded.
Copyright CVLab EPFL, research use: https://www.epfl.ch/labs/cvlab/data/data-pom-index-php/
"""
import argparse
import concurrent.futures
import json
import sys
from pathlib import Path

import av
import cv2
import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.multicam.video_io import H264Writer

SOURCE_PAGE = "https://www.epfl.ch/labs/cvlab/data/data-pom-index-php/"
BASE = "https://documents.epfl.ch/groups/c/cv/"
SCENES = [
    {"id": "epfl-campus", "title": "EPFL Campus · người đi bộ ngoài khuôn viên", "folder": "cvlab-pom-video1", "video": "campus4", "start": 35,
     "description": "Ba camera thật, đồng thời trong khuôn viên EPFL; người đi bộ nhỏ trong ảnh và góc nhìn khác nhau.", "challenge": "Ngoài trời · người nhỏ · góc nhìn"},
    {"id": "epfl-laboratory", "title": "EPFL Laboratory · nhiều người trong phòng", "folder": "cvlab-pom-video1", "video": "6p", "start": 70,
     "description": "Ba camera thật trong phòng thí nghiệm; cảnh nhiều người đi lại và che khuất nhau.", "challenge": "Trong nhà · nhiều người · che khuất"},
    {"id": "epfl-terrace", "title": "EPFL Terrace · sân ngoài trời", "folder": "cvlab-pom-video3", "video": "terrace1", "start": 45,
     "description": "Ba camera thật quan sát cùng sân ngoài trời, nhiều hướng di chuyển và kích thước người khác nhau.", "challenge": "Ngoài trời · giao cắt · thay đổi tỷ lệ"},
    {"id": "epfl-passageway", "title": "EPFL Passageway · đường hầm thiếu sáng", "folder": "cvlab-pom-video2", "video": "passageway1", "start": 40,
     "description": "Ba camera thật ở lối đi ngầm; ánh sáng yếu và chất lượng video thấp là thử thách cho phát hiện người, màu trang phục.", "challenge": "Thiếu sáng · nhiễu · video thấp phân giải"},
    {"id": "epfl-basketball", "title": "EPFL Basketball · chuyển động nhanh", "folder": "cvlab-pom-video2", "video": "match5", "start": 35,
     "description": "Ba camera thật quay buổi tập bóng rổ; nhiều người chuyển động nhanh và trang phục có thể giống nhau.", "challenge": "Thể thao · chuyển động nhanh · đồng phục"},
]


def extract(scene, camera, duration):
    # Research-only clips stay out of the public web directory.
    directory = ROOT / "artifacts/epfl-research-samples" / scene["id"]
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"CAM-{camera + 1}.mp4"
    url = BASE + scene["folder"] + f"/www/{scene['video']}-c{camera}.avi"
    if not target.exists():
        print(f"Extracting {scene['id']} camera {camera}...", flush=True)
        writer = None
        try:
            with av.open(url, timeout=(25, 25)) as container:
                stream = container.streams.video[0]
                container.seek(int(scene["start"] * av.time_base), backward=True)
                next_time = float(scene["start"])
                count = 0
                for frame in container.decode(stream):
                    timestamp = frame.time
                    if timestamp is None: continue
                    if timestamp + 1e-4 < next_time: continue
                    if timestamp >= scene["start"] + duration or count >= duration * 6: break
                    image = frame.to_ndarray(format="bgr24")
                    height, width = image.shape[:2]
                    scale = min(1, 768 / max(width, height))
                    size = tuple(max(2, int(value * scale) // 2 * 2) for value in (width, height))
                    if writer is None: writer = H264Writer(target, 6, *size)
                    writer.write(cv2.resize(image, size)); count += 1
                    next_time += 1 / 6
                if count < 18: raise ValueError(f"Not enough frames from {url}: {count}")
        finally:
            if writer: writer.close()
    with av.open(str(target)) as clip:
        frames = list(clip.decode(video=0))
        if len(frames) < 18: raise ValueError("Invalid prepared sample")
        midpoint = frames[len(frames)//2].to_ndarray(format="bgr24")
        cv2.imwrite(str(directory / f"CAM-{camera + 1}.jpg"), midpoint)
    print(f"Ready {scene['id']} CAM-{camera + 1}: {len(frames)} frames", flush=True)
    return {"name": f"Camera {camera + 1} (nguồn c{camera})", "file": f"{scene['id']}/CAM-{camera + 1}.mp4",
            "size": target.stat().st_size, "source_url": url, "timeline_start_seconds": 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=[scene["id"] for scene in SCENES])
    parser.add_argument("--duration", type=int, default=12, choices=range(3, 21))
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    selected = [scene for scene in SCENES if not args.only or scene["id"] == args.only]
    prepared = []
    for scene in selected:
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            cameras = list(pool.map(lambda camera: extract(scene, camera, args.duration), range(3)))
        prepared.append({"id": scene["id"], "title": scene["title"], "description": scene["description"],
                         "challenge": scene["challenge"], "source_name": "CVLab – EPFL", "source_url": SOURCE_PAGE,
                         "license": "Copyright CVLab EPFL · research use only", "simulation": False,
                         "duration_seconds": args.duration, "start_seconds": scene["start"], "cameras": cameras})
    catalog_path = ROOT / "frontend/lib/demo-datasets.generated.json"
    existing = json.loads(catalog_path.read_text(encoding="utf-8")) if catalog_path.exists() else []
    combined = [scene for scene in existing if scene["id"] not in {item["id"] for item in prepared}] + prepared
    catalog_path.write_text(json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.publish:
        values = json.loads((ROOT / ".cache/live-demo-credentials.json").read_text())
        key = values["SUPABASE_SECRET_KEY"]
        with httpx.Client(timeout=60, headers={"apikey": key, "Authorization": f"Bearer {key}"}) as client:
            for scene in prepared:
                for camera in scene["cameras"]:
                    path = ROOT / "artifacts/epfl-research-samples" / camera["file"]
                    response = client.post(values["SUPABASE_URL"] + "/storage/v1/object/multicam-demo/samples/" + camera["file"],
                                           content=path.read_bytes(), headers={"Content-Type": "video/mp4", "x-upsert": "true"})
                    if not response.is_success: raise RuntimeError(f"Sample publish failed: HTTP {response.status_code}")
                    print(f"Published {camera['file']}", flush=True)


if __name__ == "__main__": main()
