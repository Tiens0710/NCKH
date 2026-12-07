"""Run the standalone training program with progress supervision; no automatic retries."""
import hashlib
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path


def run_supervised(script, data_root, output, mode, stall_seconds=600):
    output = Path(output)
    events = queue.Queue()
    env = os.environ.copy()
    env.update(PYTHONUNBUFFERED='1', OMP_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false')
    process = subprocess.Popen([sys.executable, '-u', str(script), '--mode', mode,
        '--data', str(data_root), '--output', str(output)], env=env, start_new_session=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    def read_lines():
        try:
            for line in process.stdout:
                events.put(line)
        finally:
            events.put(None)
    threading.Thread(target=read_lines, daemon=True).start()
    last_activity = last_heartbeat = time.monotonic()
    started = last_activity
    training_started = False
    result_path = None
    with output.parent.joinpath(f'{mode}-console.log').open('a', encoding='utf-8', buffering=1) as log:
        try:
            while True:
                try:
                    line = events.get(timeout=1)
                    if line is None:
                        break
                    print(line, end='', flush=True)
                    log.write(line)
                    if line.startswith('PROGRESS |'):
                        training_started = True
                        last_activity = time.monotonic()
                    elif not training_started:
                        last_activity = time.monotonic()
                    if line.startswith('RESULT READY |'):
                        result_path = Path(line.split('|', 1)[1].strip())
                        last_activity = time.monotonic()
                except queue.Empty:
                    pass
                now = time.monotonic()
                if now-last_heartbeat >= 30:
                    text = f'HEARTBEAT {mode} | elapsed {(now-started)/60:.1f} min | no progress {now-last_activity:.0f}s'
                    print(text, flush=True)
                    log.write(text + '\n')
                    last_heartbeat = now
                if now-last_activity > stall_seconds:
                    raise TimeoutError(f'No progress for {stall_seconds}s; stopping child, no auto-restart.')
            code = process.wait(timeout=30)
            if code:
                raise RuntimeError(f'{mode} failed with exit code {code}. Do not label it successful.')
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=30)
    if mode == 'full':
        if result_path is None or result_path.resolve() != (output / 'result.json').resolve():
            raise RuntimeError('Full training returned without its result manifest.')
        result = json.loads(result_path.read_text(encoding='utf-8'))
        if result['status'] != 'complete' or result['completed_epochs'] != 2:
            raise RuntimeError('Full training did not complete exactly 2 epochs.')
        if [e['completed_epochs'] for e in result['exports']] != [1, 2]:
            raise RuntimeError('Missing epoch export.')
        for entry in result['exports']:
            path = Path(entry['checkpoint'])
            if path.resolve().parent != output.resolve() or not path.is_file():
                raise RuntimeError('Checkpoint missing from the output directory.')
            digest = hashlib.sha256()
            with path.open('rb') as handle:
                for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                    digest.update(chunk)
            if path.stat().st_size != entry['bytes'] or digest.hexdigest() != entry['sha256']:
                raise RuntimeError('Checkpoint size or checksum mismatch.')
        if not Path(result['test_report']).is_file():
            raise RuntimeError('Held-out test report is missing.')
        print('VERIFIED: 2 epoch checkpoints and held-out crop test report.', flush=True)
    print(mode.upper(), 'PASSED', flush=True)
