"""Build a self-contained Kaggle inference notebook from the tested pipeline."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cell(kind, source):
    item = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        item.update(execution_count=None, outputs=[])
    return item


def build():
    files = {"backend/__init__.py": ""}
    files["backend/ai/__init__.py"] = ""
    files["backend/ai/clothing_colors.py"] = (ROOT / "backend/ai/clothing_colors.py").read_text(encoding="utf-8")
    for path in sorted((ROOT / "backend" / "multicam").glob("*.py")):
        files[path.relative_to(ROOT).as_posix()] = path.read_text(encoding="utf-8")
    checksum = hashlib.sha256((ROOT / "test_data" / "people-detection.mp4").read_bytes()).hexdigest()
    setup = """from pathlib import Path
import os, sys, subprocess, json, hashlib

PROJECT = Path('/kaggle/working/multicam-project')
PROJECT.mkdir(parents=True, exist_ok=True)
os.environ['MULTICAM_OUTPUT_ROOT'] = '/kaggle/working/multicam-results'
os.environ['RF_HOME'] = '/kaggle/working/model-cache'
subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                'rfdetr==1.11.2', 'boxmot==25.0.0', 'av==19.0.1'], check=True)
"""
    setup += "\nFILES = " + repr(files) + "\n"
    setup += """for relative, source in FILES.items():
    target = PROJECT / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding='utf-8')
    compile(source, str(target), 'exec')
print('Pipeline source installed. No training cells or Supabase secrets required.')
"""
    download = """import requests
import torch
if not torch.cuda.is_available():
    raise RuntimeError('Enable Kaggle GPU T4 x2 in Settings / Accelerator, then restart this session.')
print('GPU:', torch.cuda.get_device_name(0), '| GPU count:', torch.cuda.device_count())
video = PROJECT / 'test_data' / 'people-detection.mp4'
video.parent.mkdir(parents=True, exist_ok=True)
url = 'https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/people-detection.mp4'
if not video.exists():
    with requests.get(url, stream=True, timeout=(10, 90)) as response:
        response.raise_for_status()
        with video.open('wb') as output:
            for chunk in response.iter_content(1024 * 1024):
                if chunk:
                    output.write(chunk)
                    print(f'Downloaded {output.tell() / 1024**2:.1f} MB', flush=True)
"""
    download += f"\nEXPECTED_SHA256 = {checksum!r}\n"
    download += """if hashlib.sha256(video.read_bytes()).hexdigest() != EXPECTED_SHA256:
    raise RuntimeError('Demo video differs from the tested source; check/download the input again.')
print('Demo input checksum verified.')
"""
    run = """from uuid import uuid4
RUN_ID = str(uuid4())
OUTPUT = Path(os.environ['MULTICAM_OUTPUT_ROOT']) / RUN_ID
print('Starting RF-DETR inference + StrongSORT on three simulated cameras:', RUN_ID, flush=True)
subprocess.run([sys.executable, '-u', '-m', 'backend.multicam.run', '--demo', '--run-id', RUN_ID],
               cwd=PROJECT, env=os.environ.copy(), check=True)
RESULT = json.loads((OUTPUT / 'result.json').read_text(encoding='utf-8'))
if RESULT['detector']['device'] != 'cuda':
    raise RuntimeError('Result was not generated on the GPU.')
print('Completed:', RESULT['metrics'])
"""
    view = """import cv2
import pandas as pd
from IPython.display import display, Image, FileLink, Markdown

columns = ['camera_id', 'local_track_id', 'global_person_id', 'association_status',
           'sample_count', 'started_seconds', 'ended_seconds']
display(pd.DataFrame(RESULT['tracks'], columns=columns))
display(pd.DataFrame(RESULT['links']))

# Render one actual sampled video frame per camera with RF-DETR boxes and track labels.
preview_dir = OUTPUT / 'previews'
preview_dir.mkdir(parents=True, exist_ok=True)
for camera in RESULT['cameras']:
    frames_with_detections = [frame for frame in camera['frames'] if frame['detections']]
    if not frames_with_detections:
        print(camera['camera_id'], '| no person detections to preview')
        continue
    frame = max(frames_with_detections, key=lambda item: (
        sum(detection.get('local_track_id') is not None for detection in item['detections']),
        len(item['detections']),
    ))
    capture = cv2.VideoCapture(str(OUTPUT / camera['media_path']))
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame['frame_index'])
    ok, image = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError(f"Could not read preview frame {frame['frame_index']} from {camera['camera_id']}")

    for detection in frame['detections']:
        x1, y1, x2, y2 = [int(round(value)) for value in detection['xyxy']]
        x1, x2 = max(0, x1), min(image.shape[1] - 1, x2)
        y1, y2 = max(0, y1), min(image.shape[0] - 1, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        local_id = detection.get('local_track_id')
        global_id = detection.get('global_person_id') or 'unmatched'
        score = float(detection.get('score', 0.0))
        color = (0, 210, 90) if detection.get('association_status') == 'candidate' else (0, 165, 255)
        label = f"{global_id} | track {local_id if local_id is not None else '?'} | {score:.0%}"
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)
        (label_width, label_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        label_top = max(0, y1 - label_height - baseline - 8)
        cv2.rectangle(image, (x1, label_top), (min(image.shape[1] - 1, x1 + label_width + 8), y1), color, -1)
        cv2.putText(image, label, (x1 + 4, max(label_height, y1 - baseline - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 20, 25), 2, cv2.LINE_AA)

    preview_path = preview_dir / f"{camera['camera_id']}-frame-{frame['frame_index']:06d}.jpg"
    if not cv2.imwrite(str(preview_path), image):
        raise OSError(f"Could not save annotated preview: {preview_path}")
    display(Markdown(
        f"### {camera['camera_id']} — frame {frame['frame_index']} "
        f"({frame['time_seconds']:.2f}s), {len(frame['detections'])} detections"
    ))
    display(Image(filename=str(preview_path), width=900))

print('Green boxes are cross-camera candidates; orange boxes are unconfirmed/local detections.')
print('Simulation only: the three videos are transformed copies of one source clip.')
print('Cross-camera links are color-appearance candidates, not verified biometric identity.')
display(FileLink(str(OUTPUT / 'result.json')))
"""
    export = """import zipfile
BUNDLE = Path('/kaggle/working') / f'multicam-{RUN_ID}.zip'
with zipfile.ZipFile(BUNDLE, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(OUTPUT.rglob('*')):
        relative = path.relative_to(OUTPUT)
        if path.is_file() and (relative.as_posix() in {'result.json', 'status.json', 'manifest.json'} or relative.parts[0] in {'media', 'crops', 'previews'}):
            archive.write(path, relative.as_posix())
print('Portable bundle: JSON + camera videos + person crops + annotated frame previews')
display(FileLink(str(BUNDLE)))
"""
    notebook = {"nbformat": 4, "nbformat_minor": 5, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"isGpuEnabled": True, "isInternetEnabled": True}}, "cells": [
        cell("markdown", "# RF-DETR / StrongSORT — multi-camera demo\n\nInference only; no pretraining. Enable GPU T4 x2 and Internet, then Run All. Three camera clips are generated from the same source person. Color-based identity links are candidates, not a Re-ID accuracy benchmark. Source code is embedded from the local tested pipeline; no GitHub push or API key is needed.\n"),
        cell("code", setup), cell("code", download), cell("code", run), cell("code", view), cell("code", export)]}
    for index, item in enumerate(notebook["cells"]):
        item["id"] = f"multicam-{index}"
    target = ROOT / "notebooks" / "multicam_kaggle_demo.ipynb"
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")
    for item in notebook["cells"]:
        if item["cell_type"] == "code":
            compile("".join(item["source"]), str(target), "exec")
    print(target)


if __name__ == "__main__":
    build()
