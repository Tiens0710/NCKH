# Notebook launcher: RF-DETR crop experiment, not campus detection evaluation.
# TRAIN_SOURCE is populated from the existing notebook cell before upload.
TRAIN_SOURCE = "__EXISTING_TRAIN_CELL__"

import ast
import hashlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

RUN_FULL_AFTER_SMOKE = True
STALL_SECONDS = 600
WORK = Path('/kaggle/working')

EPOCH_EXPORT_CODE = '''
class EpochArtifactExport(Callback):
    """Export full Lightning checkpoints at completed epochs; never label smoke as trained."""
    def __init__(self, output):
        super().__init__()
        self.output = Path(output)
        self.exports = []
        self.summary_path = Path('/kaggle/working') / (output.name + '-checkpoints.json')

    def on_train_epoch_end(self, trainer, pl_module):
        if SMOKE_RUN or not trainer.is_global_zero:
            return
        import hashlib, os
        completed = trainer.current_epoch + 1
        target = Path('/kaggle/working') / f'{self.output.name}-epoch-{completed}.ckpt'
        temporary = target.with_suffix('.ckpt.tmp')
        trainer.save_checkpoint(str(temporary))
        # Load our own newly created checkpoint, not an untrusted download.
        saved = torch.load(temporary, map_location='cpu', weights_only=False)
        if saved.get('epoch') != trainer.current_epoch or not saved.get('state_dict'):
            raise RuntimeError('Checkpoint failed epoch/state verification')
        if not saved.get('optimizer_states'):
            raise RuntimeError('Full optimizer state missing from checkpoint')
        del saved
        digest = hashlib.sha256()
        with temporary.open('rb') as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                digest.update(chunk)
        os.replace(temporary, target)
        self.exports.append(dict(completed_epochs=completed, lightning_epoch_index=completed-1,
            checkpoint=str(target), bytes=target.stat().st_size, sha256=digest.hexdigest(),
            global_step=trainer.global_step))
        temporary_summary = self.summary_path.with_suffix('.json.tmp')
        temporary_summary.write_text(json.dumps(dict(
            experiment='weak_full_crop_not_scene_ground_truth', requested_epochs=2,
            dataset_sources=['whurobin/market1501', 'ouassimaazzouzi/msmt17'],
            exports=self.exports), indent=2), encoding='utf-8')
        os.replace(temporary_summary, self.summary_path)
        print(f'CHECKPOINT VERIFIED | completed_epoch={completed} | {target} | sha256={digest.hexdigest()}', flush=True)

    def on_fit_end(self, trainer, pl_module):
        if SMOKE_RUN or not trainer.is_global_zero:
            return
        if trainer.interrupted or [e['completed_epochs'] for e in self.exports] != [1, 2]:
            raise RuntimeError('Not exactly two completed epochs; refusing success label')
        print(f'OUTPUT READY | {self.summary_path}', flush=True)

'''

def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f'Unexpected source; refusing unsafe replacement: {old[:80]}')
    return source.replace(old, new, 1)

def repaired_source():
    source = TRAIN_SOURCE
    source = replace_once(source, 'import subprocess, sys',
        'import subprocess, sys\nSMOKE_RUN = "--smoke" in sys.argv')
    source = replace_once(source, 'CROP_EPOCHS = 5', 'CROP_EPOCHS = 1 if SMOKE_RUN else 2')
    source = replace_once(source, 'early_stopping=True, early_stopping_patience=2,',
        'early_stopping=False, early_stopping_patience=2,')
    source = replace_once(source, 'epochs=CROP_EPOCHS, batch_size=2, grad_accum_steps=8,',
        'epochs=CROP_EPOCHS, batch_size=4, grad_accum_steps=4,')
    source = replace_once(source, 'device=\'cuda\', num_workers=0, seed=42,',
        'device=\'cuda\', num_workers=2, seed=42,\n'
        '                  multi_scale=False, expanded_scales=False,')
    source = replace_once(source,
        'trainer = build_trainer(train_config, model_config, accelerator=\'gpu\', devices=1,\n'
        '                            log_every_n_steps=10)',
        'trainer = build_trainer(train_config, model_config, accelerator="gpu", devices=1,\n'
        '        precision="16-mixed", log_every_n_steps=10, num_sanity_val_steps=0,\n'
        '        limit_train_batches=32 if SMOKE_RUN else 1.0,\n'
        '        limit_val_batches=8 if SMOKE_RUN else 1.0)')
    source = replace_once(source, 'trainer.callbacks.append(TrainProgressLog(output))',
        'trainer.callbacks.append(TrainProgressLog(output, every_batches=50, every_seconds=15))\n'
        '    from datetime import timedelta\n'
        '    from pytorch_lightning.callbacks import ModelCheckpoint\n'
        '    trainer.callbacks.append(ModelCheckpoint(\n'
        '        dirpath=str(output / "recovery"), filename="recovery-{epoch}-{step}",\n'
        '        train_time_interval=timedelta(minutes=15), every_n_epochs=0,\n'
        '        save_on_train_epoch_end=False, save_last=True, save_top_k=1))\n'
        '    trainer.callbacks.append(EpochArtifactExport(output))\n'
        '    print("MODE:", "SMOKE 32 train + 8 val batches" if SMOKE_RUN else "FULL 2 epochs", flush=True)\n'
        '    print("FP16 | batch 4 x accumulation 4 | one GPU | fixed 576 resolution", flush=True)')
    source = replace_once(source, 'def train_full_crop():', EPOCH_EXPORT_CODE + '\ndef train_full_crop():')
    ast.parse(source)
    return source

def run_checked(mode):
    script = WORK / 'rfdetr_guarded_child.py'
    script.write_text(repaired_source(), encoding='utf-8')
    args = [sys.executable, '-u', str(script)]
    if mode == 'smoke':
        args.append('--smoke')
    env = os.environ.copy()
    env.update(PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='2')
    events = queue.Queue()
    process = subprocess.Popen(args, cwd=str(WORK), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        start_new_session=True)
    def reader():
        try:
            for line in process.stdout:
                events.put(line)
        finally:
            events.put(None)
    threading.Thread(target=reader, daemon=True).start()
    started = last_output = last_progress = last_heartbeat = time.monotonic()
    in_training = False
    export_summary = None
    log_path = WORK / f'rfdetr-{mode}-console.log'
    print(f'LAUNCH {mode.upper()} | PID {process.pid} | log {log_path}', flush=True)
    try:
        with log_path.open('a', encoding='utf-8', buffering=1) as log:
            while True:
                try:
                    line = events.get(timeout=1)
                    if line is None:
                        break
                    print(line, end='', flush=True)
                    log.write(line)
                    if line.startswith('OUTPUT READY | '):
                        export_summary = Path(line.split('|', 1)[1].strip())
                    now = time.monotonic()
                    last_output = now
                    # Library warnings do not count as training progress.
                    if 'TRAIN START |' in line:
                        in_training = True
                        last_progress = now
                    if any(marker in line for marker in (
                        '| Batch ', '| Epoch ', 'EPOCH END |', 'VALIDATION batches xong', 'TRAIN FINISHED')):
                        last_progress = now
                except queue.Empty:
                    pass
                now = time.monotonic()
                idle = now - (last_progress if in_training else last_output)
                if now-last_heartbeat >= 30:
                    status = (f'HEARTBEAT {mode.upper()} | elapsed {(now-started)/60:.1f} min'
                              f' | no progress {idle:.0f}s | PID {process.pid}')
                    print(status, flush=True)
                    log.write(status + '\n')
                    last_heartbeat = now
                if idle > STALL_SECONDS:
                    raise TimeoutError(f'{mode}: no progress for {STALL_SECONDS}s. Stopping child; no automatic restart.')
        code = process.wait(timeout=30)
        if code != 0:
            raise RuntimeError(f'{mode} failed, exit={code}; see {log_path}. Full training not launched.')
        if mode == 'full':
            verify_exports(export_summary)
        print(f'{mode.upper()} PASSED | elapsed {(time.monotonic()-started)/60:.1f} min', flush=True)
    finally:
        if process.poll() is None:
            # Only stop the process group created by this launcher.
            import signal
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=30)

def verify_exports(summary_path):
    if summary_path is None or not summary_path.is_file():
        raise RuntimeError('Training returned without an export manifest; not successful.')
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    if summary.get('requested_epochs') != 2 or [e['completed_epochs'] for e in summary['exports']] != [1, 2]:
        raise RuntimeError('Manifest must contain exactly epoch 1 and epoch 2.')
    for entry in summary['exports']:
        path = Path(entry['checkpoint'])
        if path.resolve().parent != WORK.resolve() or not path.is_file():
            raise RuntimeError(f'Export missing from Output root: {path}')
        digest = hashlib.sha256()
        with path.open('rb') as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                digest.update(chunk)
        if path.stat().st_size != entry['bytes'] or digest.hexdigest() != entry['sha256']:
            raise RuntimeError(f'Export checksum mismatch: {path}')
        print('EXPORT VALID:', path.name, '| bytes:', entry['bytes'], flush=True)
    print('TWO EPOCHS COMPLETE. Wait for Kaggle SUCCESS, then download epoch-2.ckpt + checkpoints.json.', flush=True)
    print('Do not use Stop Session to finish training: cancellation may prevent Output publication.', flush=True)

print('WARNING: Market-1501/MSMT17 are weak full-crop labels; not scene detection ground truth.', flush=True)
run_checked('smoke')
if RUN_FULL_AFTER_SMOKE:
    run_checked('full')
