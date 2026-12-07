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
required = {'rfdetr': '1.11.2', 'boxmot': '25.0.0', 'av': '19.0.1', 'httpx': None, 'facexlib': '0.3.0', 'gdown': '5.2.0'}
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
    worker = '''import logging, torch
from pathlib import Path
from kaggle_secrets import UserSecretsClient
from backend.multicam.remote_worker import RemoteWorker
if not torch.cuda.is_available():
    raise RuntimeError('Enable GPU in Settings → Accelerator.')
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', force=True)
logging.getLogger('httpx').setLevel(logging.WARNING)
logging.getLogger('httpcore').setLevel(logging.WARNING)
try:
    token = UserSecretsClient().get_secret('MULTICAM_WORKER_TOKEN')
except Exception:
    raise RuntimeError('Add the MULTICAM_WORKER_TOKEN secret in Kaggle Add-ons → Secrets, attach it to this notebook, then rerun this cell.') from None
if not token:
    raise RuntimeError('Kaggle secret MULTICAM_WORKER_TOKEN is empty. Set it in Add-ons → Secrets, attach it to this notebook, then rerun this cell.')
try:
    RemoteWorker('https://frontend-peach-zeta-37.vercel.app', token,
                 Path('/kaggle/working/public-demo-jobs')).run()
finally:
    token = None
'''
    def cell(kind, source):
        value = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
        if kind == "code": value.update(execution_count=None, outputs=[])
        return value
    notebook = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {
        "display_name": "Python 3", "language": "python", "name": "python3"}}, "cells": [
        cell("markdown", "# Public multi-camera demo worker\nRF-DETR + StrongSORT + clothing colors + RetinaFace/AdaFace. Enable GPU and Internet, run setup, face-model preflight, then worker. Before the first run, add Kaggle Secret `MULTICAM_WORKER_TOKEN` in Add-ons → Secrets and attach it to this notebook. The worker reads it from Kaggle Secrets; no token prompt or notebook-source token. Stop the worker cell to take uploads offline.\nEach request processes the first 30 seconds of 2–3 videos. Faces must pass size, sharpness, alignment, ownership and multi-sample consistency checks. Missing/unclear faces do not provide identity evidence. Face thresholds require calibration on held-out data. Links are candidates, not identity verification. Face embeddings are not exported to the public viewer."),
        cell("code", setup), cell("code", faces), cell("code", worker)]}
    path = ROOT / "notebooks/public_demo_worker.ipynb"
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(path)


if __name__ == "__main__": build()
