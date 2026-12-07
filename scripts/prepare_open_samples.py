"""Prepare attributed CC BY-NC research-demo inputs, excluding EPFL entirely.

PersonPath22 core videos only (not external sources requiring separate rights).
i.c.sens samples use genuine views aligned by their supplied GPS timestamps.
"""
import argparse
import concurrent.futures
import io
import json
import sys
import zipfile
from pathlib import Path

import cv2
import httpx
import numpy as np

from http_range_zip import HTTPRangeReader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.multicam.video_io import H264Writer

PUBLIC = ROOT / "frontend/public/demo/samples"
CACHE = ROOT / ".cache/open-dataset-preview"
PERSONPATH = [
    ("00186", "Trung tâm thương mại", "Trong nhà · nhiều người · góc cao"),
    ("00176", "Đường phố chạng vạng", "Ánh sáng yếu · nhiều hướng di chuyển"),
    ("00194", "Lối đi ven sông", "Ngoài trời · nhiều trang phục · che khuất"),
    ("00196", "Quảng trường chiều tối", "Người nhỏ · thiếu sáng · cảnh rộng"),
    ("00209", "Lối vào tòa nhà", "Người đi bộ xa/gần · bối cảnh giống khuôn viên"),
    ("00191", "Giao thông đô thị", "Người nhỏ · phương tiện · che khuất"),
]


def fitted(image):
    height, width = image.shape[:2]
    scale = min(1, 960 / max(width, height))
    return cv2.resize(image, (int(width * scale)//2*2, int(height * scale)//2*2))


def personpath_clip(uid, title, challenge):
    source = CACHE / f"uid_vid_{uid}.mp4"
    if not source.exists(): raise FileNotFoundError("Run preview_open_samples.py first to fetch selected core videos")
    identifier = f"personpath-{uid}"
    directory = PUBLIC / identifier
    directory.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(source))
    writers, cameras = [], []
    try:
        fps, total = capture.get(cv2.CAP_PROP_FPS), int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        start = max(0, (total / fps - 8) / 2)
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(start * fps))
        next_time, index, written = 0., 0, 0
        while written < 48:
            ok, image = capture.read()
            if not ok: break
            timestamp = index / fps
            index += 1
            if timestamp + 1e-5 < next_time: continue
            height, width = image.shape[:2]
            # Same people from the same original source; explicitly simulated, not true cameras.
            views = [fitted(image), fitted(image[:,int(width*.12):int(width*.92)])]
            if not writers:
                for view_index, view in enumerate(views, 1):
                    writers.append(H264Writer(directory / f"CAM-{view_index}.mp4", 6, view.shape[1], view.shape[0]))
            for view_index, (writer, view) in enumerate(zip(writers, views), 1):
                writer.write(view)
                if written == 18: cv2.imwrite(str(directory / f"CAM-{view_index}.jpg"), view)
            written += 1; next_time += 1 / 6
    finally:
        capture.release()
        for writer in writers: writer.close()
    if written < 36: raise ValueError("Clip too short")
    for camera in [1,2]:
        path = directory / f"CAM-{camera}.mp4"
        cameras.append({"name": f"Góc {camera} giả lập", "file": f"{identifier}/{path.name}", "size": path.stat().st_size,
                        "timeline_start_seconds": (camera - 1) * 30})
    print(f"Prepared {identifier}: {written} frames per simulated view", flush=True)
    return {"id":identifier, "title":f"PersonPath22 · {title}", "description": "Hai góc giả lập từ cùng một video thật. Đây là dữ liệu thử detection/tracking; không phải hai camera độc lập và không so khớp danh tính giữa các video gốc.",
            "challenge":challenge, "source_name":"PersonPath22 — Amazon Science, Shuai et al. (ECCV 2022)",
            "source_url":"https://amazon-science.github.io/tracking-dataset/personpath22.html", "license":"CC BY-NC 4.0 · ghi nguồn, phi thương mại",
            "license_url":"https://creativecommons.org/licenses/by-nc/4.0/", "attribution":"Bing Shuai, Alessandro Bergamo, Uta Buechler, Andrew Berneshawi, Alyssa Boden, Joseph Tighe. Large Scale Real-world Multi-Person Tracking, ECCV 2022.",
            "changes":f"Trích video core uid_vid_{uid}.mp4; cắt 8 giây từ {start:.2f}s, giảm còn 6 FPS, thu nhỏ và cắt góc thứ hai. Không thêm bounding box. Không dùng nhận diện danh tính hoặc đặc trưng sinh trắc học.",
            "simulation":True,"duration_seconds":round(written/6,2), "cameras":cameras}


def icsens_view(view):
    url = f"https://data.uni-hannover.de/vault/icsens/nguyen/multi-view-pedestrian-tracking/view{view}.zip"
    cameras = {}
    with HTTPRangeReader(url) as stream, zipfile.ZipFile(stream) as archive:
        for sequence in ["0000", "0004"]:
            identifier = f"icsens-{sequence}"
            directory = PUBLIC / identifier
            directory.mkdir(parents=True, exist_ok=True)
            target = directory / f"CAM-{view}.mp4"
            timestamps = np.loadtxt(io.BytesIO(archive.read(f"view{view}/{sequence}/time_stamp.csv")))
            # Views begin within 60 ms of each other. Common absolute origin uses view2's latest start.
            origin = (1544005976.9682 if sequence == "0000" else 1544006428.64735) + 5
            desired = origin + np.arange(24) / 4
            indices = [int(np.argmin(abs(timestamps - timestamp))) for timestamp in desired]
            error = max(abs(float(timestamps[index]) - timestamp) for index,timestamp in zip(indices,desired))
            if error > .06: raise ValueError("Cannot align sample within 60 ms")
            existing_count = 0
            if target.exists():
                existing = cv2.VideoCapture(str(target))
                existing_count = int(existing.get(cv2.CAP_PROP_FRAME_COUNT))
                existing.release()
            if existing_count != 24:
                writer = None
                try:
                    for output_index, index in enumerate(indices):
                        raw = archive.read(f"view{view}/{sequence}/left/{index:06d}.png")
                        image = fitted(cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),cv2.IMREAD_COLOR))
                        if writer is None: writer = H264Writer(target,4,image.shape[1],image.shape[0])
                        writer.write(image)
                        if output_index == 12: cv2.imwrite(str(directory / f"CAM-{view}.jpg"),image)
                finally:
                    if writer: writer.close()
            cameras[sequence] = {"name":f"Camera thật {view}","file":f"{identifier}/{target.name}","size":target.stat().st_size,
                                 "timeline_start_seconds":0,"sync_max_error_seconds":round(error,5)}
            print(f"Prepared {identifier} view {view}: timestamp alignment <= {error:.3f}s",flush=True)
    return cameras


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    prepared = [personpath_clip(*item) for item in PERSONPATH]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        views = list(pool.map(icsens_view,[1,2,3]))
    for sequence in ['0000','0004']:
        prepared.insert(0,{"id":f"icsens-{sequence}","title":f"i.c.sens MuVi · giao lộ {sequence} · 3 camera thật",
            "description":"Ba góc quay thật của cùng một giao lộ; cùng người đi qua nhiều góc nhìn. Ảnh trái stereo được ghép thành clip, căn theo GPS timestamp với sai lệch dưới 60 ms.",
            "challenge":"Nhiều người · góc nhìn khác nhau · ngược sáng · giao cắt", "source_name":"Uyen Nguyen (2020) — i.c.sens / LUIS, Leibniz Universität Hannover",
            "source_url":"https://data.uni-hannover.de/en/dataset/multi-view-pedestrian-tracking", "license":"CC BY-NC 3.0 · ghi nguồn, phi thương mại",
            "license_url":"https://creativecommons.org/licenses/by-nc/3.0/", "attribution":"Uyen Nguyen (2020). i.c.sens Multi-view pedestrian tracking dataset. LUIS. DOI:10.25835/0082741.",
            "changes":f"Trích chuỗi {sequence}, camera trái các view 1/2/3; căn timestamp gần nhất, 24 ảnh trong 6 giây, mã hóa H.264 4 FPS và thu nhỏ tối đa 960px. Không thêm bounding box; giữ nguyên làm mờ mặt sẵn có của nguồn.",
            "simulation":False,"duration_seconds":6,"cameras":[view[sequence] for view in views]})
    campus = PUBLIC / 'pdestre-campus/ATTRIBUTION.json'
    if campus.exists():
        prepared.insert(0, json.loads(campus.read_text(encoding='utf8'))['dataset'])
    (ROOT/'frontend/lib/demo-open-datasets.generated.json').write_text(json.dumps(prepared,ensure_ascii=False,indent=2),encoding='utf8')
    notice = {"purpose":"Non-commercial research demonstration; not biometric identification", "datasets":prepared}
    (PUBLIC/'OPEN-DATA-ATTRIBUTION.json').write_text(json.dumps(notice,ensure_ascii=False,indent=2),encoding='utf8')
    if args.publish:
        values = json.loads((ROOT/'.cache/live-demo-credentials.json').read_text())
        key=values['SUPABASE_SECRET_KEY']
        with httpx.Client(timeout=60,headers={'apikey':key,'Authorization':f'Bearer {key}'}) as client:
            for scene in prepared:
                for camera in scene['cameras']:
                    path=PUBLIC/camera['file']
                    response=client.post(values['SUPABASE_URL']+'/storage/v1/object/multicam-demo/samples/'+camera['file'],
                        content=path.read_bytes(),headers={'Content-Type':'video/mp4','x-upsert':'true'})
                    if not response.is_success: raise RuntimeError(f'Publish failed HTTP {response.status_code}')
                    print('Published',camera['file'],flush=True)


if __name__=='__main__': main()
