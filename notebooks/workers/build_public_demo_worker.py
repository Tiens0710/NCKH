"""Build the public-demo worker notebook and its Kaggle smoke test."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def build():
    files = {"backend/__init__.py": "", "backend/ai/__init__.py": ""}
    for directory in ("backend/ai/clothing", "backend/ai/appearance", "backend/multicam"):
        for path in sorted((ROOT / directory).glob("*.py")):
            files[path.relative_to(ROOT).as_posix()] = path.read_text(encoding="utf-8")
    setup = '''# Set True to serve Vercel jobs from an interactive Kaggle GPU session.
RUN_WEB_WORKER = True
MASK_BACKPACK = False  # Enable the experimental clothing filter after validation.
CLOTHING_METHOD = 'opencv_grabcut_hsv'
CLOTHING_POSE = False
BODY_REID = True
ATTRIBUTE_INTERVAL_SECONDS = 0.5
# Exact camera name -> up to two normalized xyxy crops. Leave uncalibrated cameras empty.
FAR_ROIS_BY_CAMERA = {}

from pathlib import Path
import json, os, sys, subprocess
os.environ['MULTICAM_MASK_BACKPACK'] = '1' if MASK_BACKPACK else '0'
os.environ['MULTICAM_CLOTHING_METHOD'] = CLOTHING_METHOD
os.environ['MULTICAM_CLOTHING_POSE'] = '1' if CLOTHING_POSE else '0'
os.environ['MULTICAM_BODY_REID'] = '1' if BODY_REID else '0'
os.environ['MULTICAM_ATTRIBUTE_INTERVAL'] = str(ATTRIBUTE_INTERVAL_SECONDS)
os.environ['MULTICAM_FAR_ROIS'] = json.dumps(FAR_ROIS_BY_CAMERA)
os.environ['MULTICAM_DETECTION_THRESHOLD'] = '0.50'
from importlib.metadata import version, PackageNotFoundError
PROJECT = Path('/kaggle/working/public-demo-worker')
PROJECT.mkdir(parents=True, exist_ok=True)
# Do not rewrite files underneath a live background worker.
pid_file = Path('/kaggle/working/public-demo-jobs/worker.pid')
try:
    existing_pid = int(pid_file.read_text())
    active_command = Path(f'/proc/{existing_pid}/cmdline').read_bytes()
except (OSError, ValueError):
    active_command = b''
if str(PROJECT / 'run_public_worker.py').encode() in active_command:
    raise RuntimeError('Stop the background worker using the stop cell before updating setup.')
required = {'rfdetr': '1.11.2', 'boxmot': '25.0.0', 'av': '19.0.2', 'httpx': None, 'facexlib': '0.3.0', 'gdown': '5.2.0'}
if CLOTHING_POSE:
    required['ultralytics'] = None
if BODY_REID:
    required.update({'torchreid': '0.2.5', 'tensorboard': None, 'huggingface_hub': None})
missing = []
for package, expected in required.items():
    try: installed = version(package)
    except PackageNotFoundError: installed = None
    if installed is None or expected and installed != expected:
        missing.append(f'{package}=={expected}' if expected else package)
if missing: subprocess.run([sys.executable, '-m', 'pip', 'install', *missing], check=True)
'''
    setup += "FILES = " + repr(files) + "\n"
    setup += '''for relative, source in FILES.items():
    target = PROJECT / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding='utf-8')
    compile(source, str(target), 'exec')
os.chdir(PROJECT)
sys.path.insert(0, str(PROJECT))
# Re-running a stopped notebook cell must load the new source, not cached modules.
for module_name in list(sys.modules):
    if module_name == 'backend' or module_name.startswith('backend.'):
        del sys.modules[module_name]
os.environ['RF_HOME'] = '/kaggle/working/model-cache'
print('Worker source ready.')
'''
    faces = '''# Verify both fine-tuned checkpoints before processing videos.
import json
import os
from pathlib import Path
import torch
from backend.multicam.config import PipelineConfig
from backend.multicam.face_models import file_hash
from backend.multicam.run import ModelCache

input_root = Path('/kaggle/input')
def verified_checkpoint(pattern, digest, source):
    matches = [path for path in input_root.glob(pattern) if path.is_file()]
    if len(matches) != 1 or file_hash(matches[0]) != digest:
        raise RuntimeError(f'Attach the verified Kaggle notebook output: {source}. Found: {matches}')
    return matches[0].resolve()

detector_checkpoint = verified_checkpoint(
    '**/rfdetr-svr-face/checkpoint_best.pth',
    'e63133f789a19f431716d61a35c26ca4ef668703a8a6bd1d084a4065042ad6fa',
    'RF-DETR SVR Face 30 Epochs v2')
people_checkpoint = verified_checkpoint(
    '**/people-fixed-camera/checkpoint_best_total.pth',
    'e2ed41b48c88d9630839949642e4bc4f108eb5effb58731a09047ac241342662',
    'RF-DETR People Fixed Camera MOT17 v7, 30 epochs')
face_checkpoint = verified_checkpoint(
    '**/faceid-facescrub/best.pth',
    '08e2915d238e3fe203d0e5182ecc22badddabfafe0deba5252fd8d5469808807',
    'FaceID FaceScrub 30 Epochs, best epoch 13')
if RUN_WEB_WORKER and not torch.cuda.is_available():
    raise RuntimeError('Enable GPU in Settings → Accelerator.')

model_settings = dict(device='cuda' if torch.cuda.is_available() else 'cpu',
                      checkpoint=detector_checkpoint, inference_resolution=576, person_checkpoint=people_checkpoint, person_from_coco=False, tracker='bytetrack',
                      detection_threshold=float(os.environ['MULTICAM_DETECTION_THRESHOLD']),
                      face_enabled=True, face_checkpoint=face_checkpoint)
from backend.multicam.config import CameraSource
for name, regions in json.loads(os.environ['MULTICAM_FAR_ROIS']).items():
    CameraSource(camera_id='preflight', name=name, video_path='unused.mp4', far_rois=regions)
if os.environ.get('MULTICAM_CLOTHING_METHOD') == 'opencv_grabcut_hsv':
    model_settings.update(clothing_method='opencv_grabcut_hsv',
                          attribute_interval_seconds=float(os.environ['MULTICAM_ATTRIBUTE_INTERVAL']))
elif os.environ.get('MULTICAM_CLOTHING_METHOD') == 'opencv_knn':
    model_settings.update(clothing_method='opencv_knn',
                          clothing_opencv_upper=verified_checkpoint('**/opencv-upper.xml','a6f24d51f48ef0fe28be51e96e3333cf30e73f7e475432305497e98fcfbe08aa','CFPD OpenCV KNN upper'),
                          clothing_opencv_lower=verified_checkpoint('**/opencv-lower.xml','c7a4d6a1dd206f1c9b783f4ca5098ede6ebfeb8e8451420a8c5d1a61678396d2','CFPD OpenCV KNN lower'),
                          attribute_interval_seconds=.5)
elif os.environ.get('MULTICAM_CLOTHING_METHOD') == 'schp_cnn':
    def unique_output(filename):
        matches = sorted(input_root.rglob(filename))
        if len(matches) != 1:
            raise RuntimeError(f'Attach the completed CFPD Full Clothing Finetune output; expected one {filename}, found {matches}')
        return matches[0]
    model_settings.update(clothing_method='schp_cnn',
                          clothing_schp_checkpoint=unique_output('schp_best.pth'),
                          clothing_cnn_checkpoint=unique_output('color_cnn_predicted_best.pth'))
probe = PipelineConfig(cameras=[{'camera_id': 'A', 'name': 'A', 'video_path': 'a.mp4'},
                               {'camera_id': 'B', 'name': 'B', 'video_path': 'b.mp4'}],
                       **model_settings)
models = ModelCache()
detector, analyzer, _ = models.load(probe, print)
if detector.person_detector.model.class_names != ['person'] or detector.person_fallback is not None:
    raise RuntimeError('Expected the MOT17 People detector without fallback')
color_analyzer = models.load_clothing(probe, print)
if color_analyzer is not None:
    print('Clothing preflight passed:', color_analyzer.metadata)
if list(detector.model.class_names) != ['person', 'face']:
    raise RuntimeError(f'Unexpected detector classes: {detector.model.class_names}')
with torch.inference_mode():
    vector, _ = analyzer.recognizer(torch.zeros(1, 3, 112, 112, device=analyzer.device))
    if vector.shape != (1, 512) or not torch.isfinite(vector).all() or not torch.allclose(
            vector.norm(dim=1), torch.ones(1, device=analyzer.device), atol=1e-3):
        raise RuntimeError('FaceScrub checkpoint did not produce a finite unit 512-D embedding.')
print('RF-DETR preflight passed:', detector.metadata)
print('Face preflight passed:', analyzer.metadata)
verified_environment = dict(MULTICAM_RFDETR_CHECKPOINT=str(detector_checkpoint),
                            MULTICAM_PEOPLE_CHECKPOINT=str(people_checkpoint), MULTICAM_TRACKER='bytetrack', MULTICAM_PERSON_FROM_COCO='0',
                            ADAFACE_CHECKPOINT=str(face_checkpoint), MULTICAM_FACE_ENABLED='1')
if probe.clothing_method == 'opencv_grabcut_hsv':
    verified_environment['MULTICAM_CLOTHING_METHOD'] = 'opencv_grabcut_hsv'
elif probe.clothing_method == 'opencv_knn':
    verified_environment.update(MULTICAM_CLOTHING_METHOD='opencv_knn',
                                MULTICAM_OPENCV_UPPER=str(model_settings['clothing_opencv_upper']),
                                MULTICAM_OPENCV_LOWER=str(model_settings['clothing_opencv_lower']))
elif probe.clothing_method == 'schp_cnn':
    verified_environment.update(MULTICAM_CLOTHING_METHOD='schp_cnn',
                                MULTICAM_SCHP_CHECKPOINT=str(model_settings['clothing_schp_checkpoint']),
                                MULTICAM_COLOR_CNN_CHECKPOINT=str(model_settings['clothing_cnn_checkpoint']))
else:
    verified_environment['MULTICAM_CLOTHING_METHOD'] = 'lab'
'''
    smoke = '''# Process two short sample clips through the same video pipeline used by the worker.
import json
from uuid import uuid4
from backend.multicam.run import execute

if not RUN_WEB_WORKER:
    from backend.multicam.face import public_face_summary
    from backend.multicam.public_demo import export_public_demo
    from backend.multicam.report import render_overview, render_videos

    # Separate public-domain recordings of the same subject, with independently known identity.
    # Source recording dates: 2011-01-08 and 2011-07-02, The White House / Wikimedia Commons.
    recordings = [
        ('https://commons.wikimedia.org/wiki/File:2011-01-08_President_Obama%27s_Weekly_Address.ogv', 12),
        ('https://commons.wikimedia.org/wiki/File:2011-07-02_President_Obama%27s_Weekly_Address.ogv', 25),
    ]
    root = Path('/kaggle/working/worker-smoke')
    root.mkdir(exist_ok=True)
    cameras = []
    for index in range(1, len(recordings) + 1):
        clips = list(input_root.glob(f'**/campus-trace-clear-face-pair/CAM-{index}.mp4'))
        if len(clips) != 1:
            raise RuntimeError('Attach the Campus Trace Clear Face Pair Kaggle input.')
        cameras.append(dict(camera_id=f'CAM-{index}', name=f'Camera {index}', video_path=clips[0]))
    config = PipelineConfig(cameras=cameras, frame_stride=1, simulation=True, face_save_crops=True,
                            provenance='Separate same-subject White House recordings, 2011-01-08 and 2011-07-02',
                            **model_settings)
    manifest = root / 'smoke-manifest.json'
    manifest.write_text(config.model_dump_json(), encoding='utf-8')
    run_id = str(uuid4())
    if execute(run_id, manifest, output_root=root, models=models):
        raise RuntimeError(f'Video smoke test failed. See {root / run_id / "status.json"}.')
    result_path = root / run_id / 'result.json'
    result = json.loads(result_path.read_text(encoding='utf-8'))
    render_overview(result, result_path.parent)
    render_videos(result, result_path.parent)
    package = export_public_demo(result, result_path.parent, source={"name": "Clear Face Pair"})
    print("Web viewer package:", package, flush=True)
    for track in result['tracks']:
        track['face'] = public_face_summary(track['face'])
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    if not result['tracks']:
        raise RuntimeError('Video smoke test produced no person tracks.')
    print('Video smoke test passed:', len(result['cameras']), 'cameras,',
          len(result['tracks']), 'person tracks,', result['face_analysis']['tracks_with_face'],
          'tracks with usable face embeddings', flush=True)
    report = dict(expected_same_person=True, sources=[dict(url=url, start_seconds=start, duration_seconds=5)
                                                       for url, start in recordings],
                  face_match_threshold=config.face_match_threshold,
                  cameras=[dict(camera_id=camera['camera_id'],
                                frames_with_person=sum(bool(frame['detections']) for frame in camera['frames']),
                                person_boxes_equal_to_face=sum(
                                    detection['xyxy'] in frame.get('face_boxes', [])
                                    for frame in camera['frames'] for detection in frame['detections']),
                                frames=len(camera['frames'])) for camera in result['cameras']],
                  face_links=[link for link in result['links'] if link['method'] == 'face'],
                  tracks=[dict(key=track['track_key'], person_id=track['global_person_id'], face=track['face'],
                               crop=track.get('face_crop'))
                          for track in result['tracks']])
    report['run_id'] = run_id
    report['matched_by_face'] = bool(report['face_links'])
    (root / 'adaface-pair-result.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('AdaFace pair result:', json.dumps(report), flush=True)
Path('verified-models.json').write_text(json.dumps(verified_environment), encoding='utf-8')
'''
    preflight = '''# A fresh interpreter avoids mixing libraries loaded before and after pip install.
import json
verified = PROJECT / 'verified-models.json'
verified.unlink(missing_ok=True)
for key in ('MULTICAM_RFDETR_CHECKPOINT', 'MULTICAM_PERSON_FROM_COCO',
            'ADAFACE_CHECKPOINT', 'MULTICAM_FACE_ENABLED', 'MULTICAM_PEOPLE_CHECKPOINT', 'MULTICAM_TRACKER'):
    os.environ.pop(key, None)
script = PROJECT / 'check_models_and_video.py'
script.write_text(f'RUN_WEB_WORKER = {RUN_WEB_WORKER!r}\\n' + PREFLIGHT_SOURCE, encoding='utf-8')
subprocess.run([sys.executable, '-u', str(script)], cwd=PROJECT, check=True)
os.environ.update(json.loads(verified.read_text(encoding='utf-8')))
if not RUN_WEB_WORKER:
    from IPython.display import Image, display
    root = Path('/kaggle/working/worker-smoke')
    report = json.loads((root / 'adaface-pair-result.json').read_text(encoding='utf-8'))
    print('Ảnh khuôn mặt 112 × 112 dùng để đối chiếu')
    for track in report['tracks']:
        crop = track['crop']
        if crop:
            print(track['key'], '| ID:', track['person_id'], '|', crop['time_seconds'], 's')
            display(Image(filename=str(root / report['run_id'] / crop['path'])))
'''
    preflight = "PREFLIGHT_SOURCE = " + repr(faces + "\n" + smoke) + "\n" + preflight
    worker = '''# Start once in the background so monitoring and ranking cells remain usable.
import json, logging, os, subprocess, sys, time
from pathlib import Path
from kaggle_secrets import UserSecretsClient
if not Path(os.environ.get('MULTICAM_RFDETR_CHECKPOINT', '')).is_file():
    raise RuntimeError('Run the checkpoint preflight cell before starting the worker.')
if os.environ.get('MULTICAM_PERSON_FROM_COCO') != '0' or not Path(
        os.environ.get('MULTICAM_PEOPLE_CHECKPOINT', '')).is_file():
    raise RuntimeError('Rerun preflight to enable the verified People checkpoint without COCO fallback.')
ROOT = Path('/kaggle/working/public-demo-jobs')
ROOT.mkdir(exist_ok=True)
runner = PROJECT / 'run_public_worker.py'
runner.write_text("""import logging, os
from pathlib import Path
from backend.multicam.remote_worker import RemoteWorker
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', force=True)
logging.getLogger('httpx').setLevel(logging.WARNING)
logging.getLogger('httpcore').setLevel(logging.WARNING)
token = os.environ.pop('MULTICAM_WORKER_TOKEN')
RemoteWorker('https://frontend-peach-zeta-37.vercel.app', token, Path('/kaggle/working/public-demo-jobs')).run()
""", encoding='utf-8')
pid_file = ROOT / 'worker.pid'
def worker_running():
    try:
        pid = int(pid_file.read_text())
        command = Path(f'/proc/{pid}/cmdline').read_bytes()
        return str(runner).encode() in command
    except (OSError, ValueError):
        return False
if not RUN_WEB_WORKER:
    print('Smoke mode. Set RUN_WEB_WORKER=True in setup to start the live worker.')
elif worker_running():
    print('Worker already running, PID', pid_file.read_text().strip())
else:
    try:
        token = UserSecretsClient().get_secret('MULTICAM_WORKER_TOKEN')
    except Exception:
        raise RuntimeError('Kaggle could not read MULTICAM_WORKER_TOKEN. Enable it in Add-ons → Secrets for this notebook.') from None
    if not token or not token.strip():
        raise RuntimeError('MULTICAM_WORKER_TOKEN is empty.')
    environment = dict(os.environ, MULTICAM_WORKER_TOKEN=token.strip(), PYTHONUNBUFFERED='1')
    try:
        with (ROOT / 'worker.log').open('ab') as log:
            worker_process = subprocess.Popen([sys.executable, '-u', str(runner)], cwd=PROJECT,
                                             env=environment, stdout=log, stderr=subprocess.STDOUT)
    finally:
        environment.pop('MULTICAM_WORKER_TOKEN', None)
        del token
    pid_file.write_text(str(worker_process.pid))
    time.sleep(2)
    if worker_process.poll() is not None:
        raise RuntimeError('Worker exited during startup. Run the Progress cell to inspect worker.log.')
    print('Worker process started, PID', worker_process.pid, '— check Progress and the Vercel heartbeat.')
'''
    progress = '''# Re-run any time; this cell does not restart inference.
from collections import deque
print('Worker:', 'running' if worker_running() else 'stopped')
log_path = ROOT / 'worker.log'
if log_path.exists():
    with log_path.open(errors='replace') as stream:
        print(''.join(deque(stream, maxlen=18)))
    with log_path.open(errors='replace') as stream:
        timings = deque((line for line in stream if ' timing | ' in line), maxlen=5)
    if timings:
        print('Recent job timings (reused=True means models stayed loaded):')
        print(''.join(timings))
if (ROOT / 'pipeline.log').exists():
    print('Pipeline diagnostics:', ROOT / 'pipeline.log')
paths = sorted((ROOT / 'results').glob('*.json'), key=lambda p: p.stat().st_mtime, reverse=True)
print('Retained result JSONs:', len(paths))
for path in paths[:5]: print(path.name)
'''
    search = '''# Search real retained results without running detection again.
import json
QUERY = 'áo đen'  # e.g. áo đen quần xanh dương; áo đen hoặc áo trắng
CAMERA_ID = None
EXCLUDE = ''
RESULT_FILE = None  # Set an exact JSON path to select an older job.
paths = sorted((ROOT / 'results').glob('*.json'), key=lambda p: p.stat().st_mtime, reverse=True)
if RESULT_FILE is None and not paths:
    print('No processed result yet. Submit videos on the web, then run progress and search again.')
else:
    import pandas as pd
    from IPython.display import display
    from backend.multicam.ranking import rank_people
    path = Path(RESULT_FILE) if RESULT_FILE else paths[0]
    result = json.loads(path.read_text(encoding='utf-8'))
    hits = rank_people(result['tracks'], QUERY, camera_id=CAMERA_ID, exclude=EXCLUDE, limit=20)
    print('Job:', path.stem, '| Query:', QUERY, '| BM25 ranking; score is NOT identity probability.')
    display(pd.DataFrame(hits, columns=['rank','track_key','camera_id','local_track_id','score','matched_terms','reason']))
    target = ROOT / 'ranking-results.json'
    target.write_text(json.dumps({'job_id':path.stem,'query':QUERY,'camera_id':CAMERA_ID,
                                 'exclude':EXCLUDE,'score_is_identity_probability':False,'hits':hits},
                                ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8')
    display(target)
'''
    stop = '''# Explicit opt-in stop. Does not kill unrelated notebook processes.
STOP_WORKER = False
if STOP_WORKER and worker_running():
    import signal
    os.kill(int(pid_file.read_text()), signal.SIGINT)
    print('Stop requested; run progress to confirm the worker has exited.')
else:
    print('Set STOP_WORKER=True and run this cell only when you want to stop the worker.')
'''
    def cell(kind, source):
        value = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
        if kind == "code": value.update(execution_count=None, outputs=[])
        return value
    notebook = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {
        "display_name": "Python 3", "language": "python", "name": "python3"}}, "cells": [
        cell("markdown", "# Public multi-camera demo worker\nRF-DETR Medium fine-tuned on MOT17 for 30 epochs from the PRW + P-DESTRE checkpoint detects people (MOT17 output v7). RF-DETR SVR Face v2 detects face regions. ByteTrack tracks people, OpenCV GrabCut + HSV estimates clothing colors, using visible shoulder evidence when the torso vote is inconclusive, and RetinaFace aligns faces for AdaFace fine-tuned on FaceScrub (best epoch 13). RetinaFace retries missed faces on up to four head-and-shoulder crops per sampled frame. Face quality is checked at the original pixel scale. The AdaFace matching threshold is 0.55. Run All starts the Vercel worker in an interactive GPU session with OSNet Body Re-ID enabled. Attach Kaggle Secret `MULTICAM_WORKER_TOKEN` and run setup, preflight, then worker. Set `RUN_WEB_WORKER = False` for the two-clip smoke test. Use the stop cell before updating a running session. Face thresholds require calibration on held-out data. Face embeddings are not exported to the public viewer."),
        cell("code", setup), cell("code", preflight), cell("code", worker),
        cell("markdown", "## Tiến độ và tìm người bằng BM25\nRanking dùng màu áo/quần đã quan sát, ID và camera. AND trong một mô tả; OR giữa các mô tả. Không suy đoán balô, hành vi hoặc danh tính từ trang phục. Chạy lại hai cell dưới mà không cần chạy lại AI."),
        cell("code", progress), cell("code", search), cell("code", stop)]}
    path = ROOT / "notebooks/workers/public_demo_worker.ipynb"
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(path)


if __name__ == "__main__": build()
