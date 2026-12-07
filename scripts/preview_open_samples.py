import concurrent.futures
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

from http_range_zip import HTTPRangeReader

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache/open-dataset-preview"
CACHE.mkdir(parents=True, exist_ok=True)


def multiview(view):
    url = f"https://data.uni-hannover.de/vault/icsens/nguyen/multi-view-pedestrian-tracking/view{view}.zip"
    with HTTPRangeReader(url) as stream, zipfile.ZipFile(stream) as archive:
        names = archive.namelist()
        print(f"View {view} folders:", sorted({name.split('/')[1] for name in names if name.count('/') >= 2}))
        for sequence in ["0000", "0004"]:
            timestamp = f"view{view}/{sequence}/time_stamp.csv"
            if timestamp in names: print(view, sequence, archive.read(timestamp).decode()[:250])
            files = sorted(name for name in names if f"/{sequence}/left/" in name and name.endswith('.png'))
            if files:
                data = archive.read(files[len(files)//2])
                image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
                image = cv2.resize(image, (768, int(image.shape[0]*768/image.shape[1])))
                cv2.imwrite(str(CACHE / f"icsens-{sequence}-view{view}.jpg"), image)
        print(f"View {view}: read {stream.downloaded/1024/1024:.1f} MiB, not full archive", flush=True)


def personpath():
    url = "https://tracking-dataset-eccv-2022.s3.amazonaws.com/dataset/raw_data/videos.zip"
    with HTTPRangeReader(url) as stream, zipfile.ZipFile(stream) as archive:
        for name in ["uid_vid_00194.mp4", "uid_vid_00176.mp4", "uid_vid_00191.mp4", "uid_vid_00196.mp4", "uid_vid_00209.mp4", "uid_vid_00186.mp4"]:
            path = CACHE / name
            if not path.exists(): path.write_bytes(archive.read(name))
            capture = cv2.VideoCapture(str(path))
            try:
                count, fps = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), capture.get(cv2.CAP_PROP_FPS)
                capture.set(cv2.CAP_PROP_POS_FRAMES, int(count*.4))
                ok, image = capture.read()
                if not ok: raise ValueError(name)
                image = cv2.resize(image,(768,int(image.shape[0]*768/image.shape[1])))
                cv2.imwrite(str(CACHE / (path.stem + '.jpg')),image)
                print(name, 'seconds',round(count/fps,2),flush=True)
            finally: capture.release()


with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    futures = [pool.submit(multiview, view) for view in [1,2,3]] + [pool.submit(personpath)]
    for future in futures: future.result()
