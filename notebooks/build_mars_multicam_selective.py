"""Build a Kaggle notebook that downloads a small, selected MARS subset."""
import json
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "notebooks" / "mars_multicam_selective.ipynb"


def cell(kind: str, source: str) -> dict:
    item = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        item.update(execution_count=None, outputs=[])
    return item


def build(*, overwrite: bool = False) -> Path:
    if TARGET.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing notebook: {TARGET}")

    files = {"backend/__init__.py": ""}
    files["backend/ai/__init__.py"] = ""
    files["backend/ai/clothing_colors.py"] = (ROOT / "backend/ai/clothing_colors.py").read_text(encoding="utf-8")
    for path in sorted((ROOT / "backend" / "multicam").glob("*.py")):
        files[path.relative_to(ROOT).as_posix()] = path.read_text(encoding="utf-8")

    setup = """from pathlib import Path
import json, os, subprocess, sys
from importlib.metadata import PackageNotFoundError, version

PROJECT = Path('/kaggle/working/mars-multicam-project')
PROJECT.mkdir(parents=True, exist_ok=True)
os.environ['MULTICAM_OUTPUT_ROOT'] = '/kaggle/working/mars-multicam-results'
os.environ['RF_HOME'] = '/kaggle/working/model-cache'
required = {'rfdetr': '1.11.2', 'boxmot': '25.0.0', 'av': '19.0.1', 'kagglehub': None, 'facexlib': '0.3.0', 'gdown': '5.2.0'}
missing = []
for package, expected in required.items():
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = None
    if installed is None or (expected is not None and installed != expected):
        missing.append(f'{package}=={expected}' if expected else package)
if missing:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check', *missing], check=True)
else:
    print('Dependencies already installed at the requested versions.')
"""
    setup += "\nFILES = " + repr(files) + "\n"
    setup += """for relative, source in FILES.items():
    target = PROJECT / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding='utf-8')
    compile(source, str(target), 'exec')
print(f'Pipeline ready: {len(FILES)} source files embedded; no Kaggle dataset is attached.')
"""

    select_and_run = r'''# Bypass Kaggle's automatic dataset attachment/cache. Ask KaggleHub for exact files only.
import os
os.environ['DISABLE_KAGGLE_CACHE'] = 'true'

import concurrent.futures
import cv2
import kagglehub
import numpy as np
import re
import shutil
import torch
from pathlib import Path, PurePosixPath
from uuid import uuid4

if not torch.cuda.is_available():
    raise RuntimeError('Bật GPU trong Settings → Accelerator rồi chạy lại cell này.')
print('GPU:', torch.cuda.get_device_name(0), '| số GPU:', torch.cuda.device_count())

HANDLE = 'saquelainmokhtar/person-reidentification'
OWNER, DATASET = HANDLE.split('/')
IDENTITY_DIR = 'train/0005'
MAX_FRAMES_PER_TRACK = 12
PAGE_SIZE = 500
DOWNLOAD_ROOT = Path('/kaggle/working/mars-selected')
DOWNLOAD_ROOT.mkdir(parents=True, exist_ok=True)

# List file metadata for one identity only; do not attach or download the 1.02M-file dataset.
from kagglehub.clients import build_kaggle_client
from kagglehub.exceptions import handle_call
from kagglesdk.datasets.types.dataset_api_service import (
    ApiGetDatasetRequest,
    ApiListTreeDatasetFilesRequest,
)

with build_kaggle_client() as api:
    dataset_request = ApiGetDatasetRequest()
    dataset_request.owner_slug = OWNER
    dataset_request.dataset_slug = DATASET
    dataset = handle_call(lambda: api.datasets.dataset_api_client.get_dataset(dataset_request))
    version = int(dataset.current_version_number)
    print(f'Dataset version {version}; listing {IDENTITY_DIR} only...', flush=True)

    remote_files = []
    page_token = ''
    pages = 0
    while True:
        request = ApiListTreeDatasetFilesRequest()
        request.owner_slug = OWNER
        request.dataset_slug = DATASET
        request.dataset_version_number = version
        request.path = IDENTITY_DIR
        request.page_size = PAGE_SIZE
        request.page_token = page_token
        response = handle_call(lambda: api.datasets.dataset_api_client.list_tree_dataset_files(request))
        remote_files.extend(item.relative_url for item in response.files)
        pages += 1
        if pages % 10 == 0:
            print(f'Listed {len(remote_files):,} file entries ({pages} pages)...', flush=True)
        if len(remote_files) >= 20_000:
            print('Metadata listing capped at 20,000 entries; using only this subset.', flush=True)
            break
        next_token = getattr(response, 'next_page_token', '') or ''
        if not next_token:
            break
        if next_token == page_token:
            raise RuntimeError('Kaggle returned the same pagination token twice; stopping safely.')
        page_token = next_token

pattern = re.compile(r'^(?P<pid>\d{4})C(?P<camera>\d+)T(?P<track>\d+)F(?P<frame>\d+)\.jpg$', re.IGNORECASE)
tracklets = {}
for remote_path in remote_files:
    normalized = PurePosixPath(remote_path)
    if '..' in normalized.parts or normalized.as_posix().split('/')[:2] != ['train', '0005']:
        continue
    match = pattern.match(normalized.name)
    if not match or match.group('pid') != '0005':
        continue
    camera = int(match.group('camera'))
    track = int(match.group('track'))
    frame = int(match.group('frame'))
    tracklets.setdefault((camera, track), []).append((frame, normalized.as_posix()))

if not tracklets:
    raise RuntimeError(f'No MARS image names matched under {IDENTITY_DIR}. Check the dataset file naming.')

# Pick the longest tracklet for each camera, then the three cameras with the most usable frames.
best_by_camera = {}
for (camera, track), frames in tracklets.items():
    frames.sort(key=lambda item: item[0])
    if camera not in best_by_camera or len(frames) > len(best_by_camera[camera][1]):
        best_by_camera[camera] = (track, frames)
selected_tracks = sorted(best_by_camera.items(), key=lambda item: (-len(item[1][1]), item[0]))[:3]
if len(selected_tracks) < 2:
    raise RuntimeError(f'Need at least 2 source cameras; found {len(selected_tracks)} for identity 0005.')
print('Selected source-camera tracklets:', [(camera, track, len(frames))
      for camera, (track, frames) in selected_tracks], flush=True)

sampled_files = []
for camera, (track, frames) in selected_tracks:
    positions = np.linspace(0, len(frames) - 1, num=min(MAX_FRAMES_PER_TRACK, len(frames)), dtype=int)
    sampled_files.extend((camera, track, frames[int(position)][1]) for position in positions)
sampled_files = list(dict.fromkeys(sampled_files))
print(f'Will download {len(sampled_files)} exact image files (maximum {3 * MAX_FRAMES_PER_TRACK}); no full-dataset download.', flush=True)

def download_one(item):
    camera, track, remote_path = item
    local_path = Path(kagglehub.dataset_download(
        HANDLE, path=remote_path, output_dir=str(DOWNLOAD_ROOT)))
    expected_path = DOWNLOAD_ROOT.joinpath(*PurePosixPath(remote_path).parts)
    if not expected_path.is_file() and local_path.is_file():
        expected_path.parent.mkdir(parents=True, exist_ok=True)
        if local_path.resolve() != expected_path.resolve():
            shutil.copy2(local_path, expected_path)
    if not expected_path.is_file() or expected_path.stat().st_size == 0:
        raise FileNotFoundError(f'Selected file missing: {remote_path}; KaggleHub returned {local_path}')
    return camera, track, remote_path, expected_path

downloaded = []
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
    futures = [executor.submit(download_one, item) for item in sampled_files]
    for index, future in enumerate(concurrent.futures.as_completed(futures), start=1):
        downloaded.append(future.result())
        if index % 6 == 0 or index == len(futures):
            print(f'Downloaded {index}/{len(futures)} selected images.', flush=True)

# MARS images are cropped pedestrians, not full-scene CCTV frames. Preserve aspect ratio
# while assembling short clips solely to smoke-test detector + tracker + cross-camera pipeline.
INPUT_DIR = Path('/kaggle/working/mars-multicam-inputs') / str(uuid4())
INPUT_DIR.mkdir(parents=True, exist_ok=True)
downloaded_by_track = {}
for camera, track, remote_path, local_path in downloaded:
    frame_number = int(pattern.match(PurePosixPath(remote_path).name).group('frame'))
    downloaded_by_track.setdefault((camera, track), []).append((frame_number, local_path))

cameras_manifest = []
for index, (camera, (track, _all_frames)) in enumerate(selected_tracks, start=1):
    key = (camera, track)
    images = sorted(downloaded_by_track[key], key=lambda item: item[0])
    video_path = INPUT_DIR / f'CAM-{camera}.mp4'
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*'mp4v'), 6.0, (640, 384))
    if not writer.isOpened():
        raise RuntimeError(f'Could not create video for source camera {camera}')
    try:
        for _frame_number, image_path in images:
            image = cv2.imread(str(image_path))
            if image is None:
                raise RuntimeError(f'Could not read MARS crop: {image_path}')
            canvas = np.zeros((384, 640, 3), dtype=np.uint8)
            scale = min(620 / image.shape[1], 364 / image.shape[0])
            width = max(1, int(round(image.shape[1] * scale)))
            height = max(1, int(round(image.shape[0] * scale)))
            resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
            x0, y0 = (640 - width) // 2, (384 - height) // 2
            canvas[y0:y0 + height, x0:x0 + width] = resized
            writer.write(canvas)
    finally:
        writer.release()
    cameras_manifest.append({
        'camera_id': f'CAM-{camera}',
        'name': f'MARS source camera {camera}, identity 0005, tracklet {track}',
        'video_path': video_path.name,
        'timeline_start_seconds': (index - 1) * 8,
    })
    print(f'Built CAM-{camera}: {len(images)} sampled crops.', flush=True)

manifest_path = INPUT_DIR / 'manifest.json'
manifest_path.write_text(json.dumps({
    'cameras': cameras_manifest,
    'device': 'cuda',
    'frame_stride': 1,
    'detection_threshold': 0.25,
    'simulation': True,
    'provenance': 'Synthetic clips assembled from selected MARS identity 0005 cropped-person images; not original CCTV video.',
}, ensure_ascii=False, indent=2), encoding='utf-8')

RUN_ID = str(uuid4())
OUTPUT = Path(os.environ['MULTICAM_OUTPUT_ROOT']) / RUN_ID
print(f'Starting RF-DETR + StrongSORT pipeline: {RUN_ID}', flush=True)
subprocess.run([
    sys.executable, '-u', '-m', 'backend.multicam.run',
    '--manifest', str(manifest_path), '--run-id', RUN_ID,
], cwd=PROJECT, env=os.environ.copy(), check=True)
RESULT = json.loads((OUTPUT / 'result.json').read_text(encoding='utf-8'))
print('COMPLETED | selected images:', len(sampled_files),
      '| cameras:', len(cameras_manifest),
      '| tracks:', len(RESULT.get('tracks', [])),
      '| cross-camera candidate links:', len(RESULT.get('links', [])),
      '| metrics:', RESULT.get('metrics'))
'''

    # Reuse the exact synthetic inputs in a live session instead of listing remote metadata again.
    loader, runner = select_and_run.split("RUN_ID = str(uuid4())", 1)
    select_and_run = '''from pathlib import Path
from uuid import uuid4
import cv2, json, os, subprocess, sys, torch
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from backend.multicam.config import PipelineConfig

if not torch.cuda.is_available():
    raise RuntimeError('Enable GPU in Kaggle Settings before running inference.')
manifest_path = None
for candidate in sorted(Path('/kaggle/working/mars-multicam-inputs').glob('*/manifest.json'),
                        key=lambda path: path.stat().st_mtime, reverse=True):
    try:
        cached_config = PipelineConfig.from_manifest(candidate)
        if not cached_config.simulation or 'MARS identity 0005' not in cached_config.provenance:
            continue
        readable, cached_count = True, 0
        for camera in cached_config.cameras:
            capture = cv2.VideoCapture(str(camera.video_path))
            try:
                ok, _ = capture.read()
                cached_count += int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                readable = readable and ok
            finally:
                capture.release()
        if readable and cached_count > 0:
            manifest_path = candidate
            break
    except (ValueError, OSError):
        continue
if manifest_path is None:
'''
    select_and_run += textwrap.indent(loader, "    ")
    select_and_run += '''    sample_count = len(sampled_files)
else:
    cameras_manifest = json.loads(manifest_path.read_text(encoding='utf-8'))['cameras']
    sample_count = cached_count
    print(f'Reusing {sample_count} cached frames from {len(cameras_manifest)} cameras; no dataset listing/download.', flush=True)

RUN_ID = str(uuid4())'''
    select_and_run += runner.replace("len(sampled_files)", "sample_count")

    show_results = '''from IPython.display import FileLink, display
import importlib, sys
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
import backend.multicam.report as report
importlib.reload(report)
report.display_report(RESULT, OUTPUT)
display(FileLink(str(OUTPUT / 'result.json')))
'''

    export = r'''import zipfile
from IPython.display import display, FileLink

BUNDLE = Path('/kaggle/working') / f'mars-multicam-{RUN_ID}.zip'
with zipfile.ZipFile(BUNDLE, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(OUTPUT.rglob('*')):
        if path.is_file():
            archive.write(path, path.relative_to(OUTPUT).as_posix())
print('Kết quả JSON, video có overlay, crops và previews:')
display(FileLink(str(BUNDLE)))

# Browser-readable download, independent of Jupyter's file-link routing.
import base64
import importlib
from IPython.display import HTML
import backend.multicam.public_demo as public_demo
importlib.reload(public_demo)
PUBLIC_BUNDLE = public_demo.export_public_demo(RESULT, OUTPUT)
encoded = base64.b64encode(PUBLIC_BUNDLE.read_bytes()).decode('ascii')
display(HTML(f'<a id="public-demo-package" download="public-demo.zip" href="data:application/zip;base64,{encoded}">Tải gói demo web (JSON + 3 video + ảnh đối chiếu)</a>'))
'''

    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {"isGpuEnabled": True, "isInternetEnabled": True},
        },
        "cells": [
            cell("markdown", """# MARS selective multi-camera pipeline test

This is a **new notebook**, separate from the notebook that is stuck adding the full dataset. No Kaggle dataset is attached to this notebook. The loader lists metadata for training identity 0005, then downloads at most 36 exact image files (up to 12 from one tracklet in each of up to three source cameras). It does not download the full 5.8 GB dataset or its 1.02 million files.

Important: MARS contains cropped pedestrian images, not continuous full-scene CCTV video. The notebook assembles selected crops into short synthetic clips to test RF-DETR → StrongSORT → cross-camera association. This is an integration smoke test, not a valid video benchmark or verified identity-recognition result.

The report shows estimated upper/lower clothing colors, agreement across track observations, a side-by-side contact sheet, annotated video clips and downloadable JSON. Agreement is a count of supporting frames, not model confidence.

Enable GPU and Internet in Kaggle settings, then use **Run All**. The selected-file cell prints listing and download progress.
"""),
            cell("code", setup),
            cell("code", select_and_run),
            cell("code", show_results),
            cell("code", export),
        ],
    }
    for index, item in enumerate(notebook["cells"]):
        item["id"] = f"mars-selective-{index}"
        if item["cell_type"] == "code":
            compile("".join(item["source"]), f"cell-{index}", "exec")

    TARGET.write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Created {TARGET}")
    return TARGET


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--overwrite", action="store_true")
    build(overwrite=parser.parse_args().overwrite)
