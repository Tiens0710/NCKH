"""Build an isolated SCOUT fine-tuning notebook, without data or credentials."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def build():
    sources = {name: (ROOT / name).read_text(encoding='utf-8')
               for name in ('scout_prepare.py', 'scout_train.py')}
    cells = []
    def add(kind, source):
        cell = dict(cell_type=kind, metadata={}, source=source.splitlines(keepends=True), id=f'scout-{len(cells)}')
        if kind == 'code': cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add('markdown', '''# RF-DETR Medium · SCOUT campus fine-tuning
Private research notebook, separate from the live demo worker. No OSNet / face model / worker token needed.

1. Register yourself at https://scout.epfl.ch/download and accept the dataset terms.
2. Attach your **authorized private** extracted SCOUT input: `images/sequence_1/cam_0/...cam_7` and
   `annotations/coco_format/annotations_coco_sequence_1.json`. Do not publish or redistribute images/annotations.
3. Set `SCOUT_ACCESS_CONFIRMED=True` only after obtaining permission; select GPU T4 and Internet.
4. Run all: audit → box preview → short train/validation smoke test → 5-epoch fine-tune → checkpoint bundle.

Until data access is ready, Run All only reports WAITING; it does not train or download SCOUT.
The official initial release has complete labels for sequence 1 cameras 0–7; other cameras may contain pseudo-labels.
Schema reference: https://github.com/cvlab-epfl/scout_toolkit/blob/main/src/loading.py
All views at one timepoint stay in the same temporal split. A 100-frame boundary gap is excluded.
Validation selects checkpoints; the held-out test is never used during training. This is temporal, not unseen-person, evaluation.
Raw images and converted annotations are kept in `/kaggle/temp`, NOT saved notebook outputs.
Kaggle session storage is temporary: save a private Version/download the weights before ending the session.
''')
    add('code', '''from pathlib import Path
import json, os, sys, subprocess, time
from datetime import datetime, timezone
PROJECT = Path('/kaggle/working/scout-training-code')
PROJECT.mkdir(parents=True, exist_ok=True)
''' + 'SOURCES = ' + repr(sources) + '\n' + '''for name, source in SOURCES.items():
    compile(source, name, 'exec')
    (PROJECT / name).write_text(source, encoding='utf-8')
if str(PROJECT) not in sys.path: sys.path.insert(0, str(PROJECT))
print('SCOUT training code ready; no credentials or dataset embedded.')
''')
    add('markdown', '## 1. Access and run configuration\nDo not change the permission flag until your SCOUT registration is complete. No public dataset mirror is used.\n')
    add('code', '''SCOUT_ACCESS_CONFIRMED = False
SCOUT_ROOT = None  # e.g. Path('/kaggle/input/your-private-scout/scout')
CAMERAS = tuple(range(8))
EPOCHS = 5
STRIDE_FRAMES = 10
MAX_TIMEPOINTS = 600  # <=4800 images across 8 views, before split gaps
GAP_FRAMES = 100     # 10 seconds at the official 10 FPS
RUN_TRAIN = True
RUN_NAME = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')
PREPARED = Path('/kaggle/temp') / f'scout-person-{RUN_NAME}'
OUTPUT = Path('/kaggle/working/scout-training-runs') / RUN_NAME
os.environ['RF_HOME'] = '/kaggle/temp/rfdetr-model-cache'
from scout_prepare import find_root, prepare, preview
DATA_READY = False
if not SCOUT_ACCESS_CONFIRMED:
    print('WAITING: register/accept SCOUT terms yourself, attach authorized private input, then set SCOUT_ACCESS_CONFIRMED=True.')
else:
    SCOUT_ROOT = Path(SCOUT_ROOT) if SCOUT_ROOT else find_root('/kaggle/input')
    required = SCOUT_ROOT / 'annotations/coco_format/annotations_coco_sequence_1.json'
    if not required.is_file(): raise FileNotFoundError(required)
    DATA_READY = True
    print('Authorized source found:', SCOUT_ROOT)
''')
    add('markdown', '## 2. Pinned training environment\nA single GPU is intentional. No DDP/fork workers. No upgrades of the Kaggle PyTorch/CUDA stack.\n')
    add('code', '''if DATA_READY:
    from importlib.metadata import version, PackageNotFoundError
    try: installed = version('rfdetr')
    except PackageNotFoundError: installed = None
    # Install the training extra, not just inference dependencies.
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                    'rfdetr[train]==1.11.2'], check=True)
    import torch
    if not torch.cuda.is_available(): raise RuntimeError('Enable GPU T4 in Settings → Accelerator before continuing.')
    print('RF-DETR:', version('rfdetr'), '| torch:', torch.__version__, '| GPU:', torch.cuda.get_device_name(0))
else:
    print('WAITING: training packages/model weights are not downloaded until SCOUT access and input are ready.')
''')
    add('markdown', '## 3. Convert and audit real labels\nThe SCOUT identity categories are mapped to a single person class. No full-image boxes, no pseudo-label fallback.\n')
    add('code', '''PREPARATION_OK = False
if DATA_READY:
    manifest = prepare(SCOUT_ROOT, PREPARED, cameras=CAMERAS, stride_frames=STRIDE_FRAMES,
                       max_timepoints=MAX_TIMEPOINTS, gap_frames=GAP_FRAMES,
                       access_confirmed=SCOUT_ACCESS_CONFIRMED)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    (OUTPUT / 'dataset-manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    preview(PREPARED)
    PREPARATION_OK = True
else:
    print('WAITING: no SCOUT imagery/labels loaded; no training has started.')
''')
    add('markdown', '## 4. Smoke test then fine-tune\nSmoke test uses eight training and four validation batches. Its checkpoints are not the final model. The full run starts only if it passes. Progress and full logs remain visible.\n')
    add('code', '''import queue, threading
def launch_training(command, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    process = subprocess.Popen(command, cwd=PROJECT, env={**os.environ, 'PYTHONUNBUFFERED': '1',
        'OMP_NUM_THREADS': '2'}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    messages = queue.Queue()
    def drain():
        for line in process.stdout: messages.put(line)
        messages.put(None)
    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    started = time.monotonic()
    try:
        with log_path.open('w', encoding='utf-8') as logfile:
            while True:
                try: line = messages.get(timeout=20)
                except queue.Empty:
                    print(f'HEARTBEAT | child running={process.poll() is None} | elapsed={time.monotonic()-started:.0f}s', flush=True)
                    continue
                if line is None: break
                logfile.write(line); logfile.flush()
                print(line, end='', flush=True)
        code = process.wait()
        if code: raise RuntimeError(f'Training subprocess failed ({code}); inspect {log_path}. No successful result is claimed.')
    except BaseException:
        if process.poll() is None: process.terminate()
        try: process.wait(timeout=15)
        except subprocess.TimeoutExpired: process.kill(); process.wait()
        raise
    finally:
        process.stdout.close()
        reader.join(timeout=2)

TRAINING_COMPLETED = False
if PREPARATION_OK and RUN_TRAIN:
    command = [sys.executable, '-u', str(PROJECT / 'scout_train.py'), '--data', str(PREPARED)]
    launch_training(command + ['--output', str(OUTPUT / 'smoke'), '--smoke'], OUTPUT / 'smoke.log')
    print('SMOKE PASSED. Starting full fine-tune from official pretrained initialization, not smoke weights.', flush=True)
    launch_training(command + ['--output', str(OUTPUT / 'finetune'), '--epochs', str(EPOCHS)], OUTPUT / 'train.log')
    TRAINING_COMPLETED = True
else:
    print('WAITING / preparation only: no training process launched.')
''')
    add('markdown', '## 5. Preserve checkpoints\nPrivate Version / download the bundle before ending Kaggle. Per-epoch and timed recovery checkpoints are written during training; stopping a session can still lose unsaved files. This does not replace the live demo model automatically.\n')
    add('code', '''if TRAINING_COMPLETED:
    import zipfile
    from IPython.display import FileLink, display
    run = OUTPUT / 'finetune'
    print((run / 'checkpoints.json').read_text())
    # Bundle model/log/manifest artifacts only; never source images, crops, or annotation files.
    bundle = OUTPUT / 'scout-rfdetr-checkpoints.zip'
    with zipfile.ZipFile(bundle, 'w', compression=zipfile.ZIP_STORED) as archive:
        for file in sorted(run.rglob('*')):
            if file.is_file() and file.suffix in ('.pth', '.ckpt', '.json', '.csv', '.log', '.yaml'):
                archive.write(file, file.relative_to(OUTPUT))
    print('Training complete. Test set not evaluated yet; do not claim test accuracy from validation.')
    display(FileLink(str(bundle)))
else:
    print('No finished training checkpoint yet. This notebook is configured but waiting for authorized SCOUT data.')
''')
    notebook = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3')), cells=cells)
    path = ROOT / 'rfdetr_scout_campus_finetune.ipynb'
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding='utf-8')
    print(path)
    return path


if __name__ == '__main__':
    build()
