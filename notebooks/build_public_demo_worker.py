"""Build the isolated public-demo worker notebook; no dataset attachment required."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build():
    files = {"backend/__init__.py": "", "backend/ai/__init__.py": ""}
    for path in [ROOT / "backend/ai/clothing_colors.py", *sorted((ROOT / "backend/multicam").glob("*.py"))]:
        files[path.relative_to(ROOT).as_posix()] = path.read_text(encoding="utf-8")
    setup = '''from pathlib import Path
import os, sys, subprocess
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
print('Worker source ready. No dataset download needed.')
'''
    faces = '''# Prepare pretrained weights once, outside the 10-minute per-job deadline.
import os
from pathlib import Path
from backend.multicam.face_models import prepare_models
from backend.multicam.config import PipelineConfig
from backend.multicam.face_models import RetinaFaceAdaFace
checkpoint = prepare_models(Path(os.environ['RF_HOME']) / 'faces')
os.environ['ADAFACE_CHECKPOINT'] = str(checkpoint)
os.environ['MULTICAM_FACE_ENABLED'] = '1'
# Strict-load both models before accepting jobs; no silently disabled face branch.
probe = PipelineConfig(cameras=[{'camera_id': 'A', 'name': 'A', 'video_path': 'a.mp4'},
                               {'camera_id': 'B', 'name': 'B', 'video_path': 'b.mp4'}],
                       device='cuda', face_enabled=True, face_checkpoint=checkpoint)
analyzer = RetinaFaceAdaFace(probe)
print('Face preflight passed:', analyzer.metadata)
del analyzer
import torch
torch.cuda.empty_cache()
'''
    worker = '''# Start once in the background so monitoring and ranking cells remain usable.
import json, logging, os, subprocess, sys, torch
from pathlib import Path
from kaggle_secrets import UserSecretsClient
if not torch.cuda.is_available():
    raise RuntimeError('Enable GPU in Settings → Accelerator.')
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
if worker_running():
    print('Worker already running, PID', pid_file.read_text().strip())
else:
    token = None
    environment = None
    try:
        token = UserSecretsClient().get_secret('MULTICAM_WORKER_TOKEN')
        if not token: raise ValueError('Empty secret')
        environment = dict(os.environ, MULTICAM_WORKER_TOKEN=token, PYTHONUNBUFFERED='1')
        with (ROOT / 'worker.log').open('ab') as log:
            worker_process = subprocess.Popen([sys.executable, '-u', str(runner)], cwd=PROJECT,
                                             env=environment, stdout=log, stderr=subprocess.STDOUT)
        pid_file.write_text(str(worker_process.pid))
        print('Worker started, PID', worker_process.pid, '— run the progress cell below.')
    except Exception:
        raise RuntimeError('Worker start failed. Check GPU and attach Kaggle Secret MULTICAM_WORKER_TOKEN. No secret is printed.') from None
    finally:
        token = None
        if environment is not None: environment.pop('MULTICAM_WORKER_TOKEN', None)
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
import pandas as pd
from IPython.display import display
from backend.multicam.ranking import rank_people
QUERY = 'áo đen'  # e.g. áo đen quần xanh dương; áo đen hoặc áo trắng
CAMERA_ID = None
EXCLUDE = ''
RESULT_FILE = None  # Set an exact JSON path to select an older job.
paths = sorted((ROOT / 'results').glob('*.json'), key=lambda p: p.stat().st_mtime, reverse=True)
if RESULT_FILE is None and not paths:
    print('No processed result yet. Submit videos on the web, then run progress and search again.')
else:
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
        cell("markdown", "# Public multi-camera demo worker\nRF-DETR + StrongSORT + clothing colors + RetinaFace/AdaFace. Enable GPU and Internet, run setup, face-model preflight, then worker. The worker runs in a separate process, so progress and ranking cells stay usable. Do not rerun setup/model cells while the worker is running. Before the first run, add Kaggle Secret `MULTICAM_WORKER_TOKEN` in Add-ons → Secrets and attach it to this notebook. The worker reads it from Kaggle Secrets; no token prompt or notebook-source token. Use the explicit stop cell to take uploads offline. Sanitized result JSON is retained under `/kaggle/working/public-demo-jobs/results`; download it or save notebook outputs before ending the Kaggle session.\nEach request processes the first 30 seconds of 2–3 videos. Faces must pass size, sharpness, alignment, ownership and multi-sample consistency checks. Missing/unclear faces do not provide identity evidence. Face thresholds require calibration on held-out data. Links are candidates, not identity verification. Face embeddings are not exported to the public viewer."),
        cell("code", setup), cell("code", faces), cell("code", worker),
        cell("markdown", "## Tiến độ và tìm người bằng BM25\nRanking dùng màu áo/quần đã quan sát, ID và camera. AND trong một mô tả; OR giữa các mô tả. Không suy đoán balô, hành vi hoặc danh tính từ trang phục. Chạy lại hai cell dưới mà không cần chạy lại AI."),
        cell("code", progress), cell("code", search), cell("code", stop)]}
    path = ROOT / "notebooks/public_demo_worker.ipynb"
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(path)


if __name__ == "__main__": build()
