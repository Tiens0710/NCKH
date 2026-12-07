"""Standalone RF-DETR crop experiment. Not scene detection or Re-ID training."""
import argparse
import gc
import hashlib
import json
import math
import os
import time
from datetime import timedelta
from pathlib import Path


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['smoke', 'full'], required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    import torch
    from pytorch_lightning import Callback, seed_everything
    from pytorch_lightning.callbacks import ModelCheckpoint
    from rfdetr.config import RFDETRMediumConfig, TrainConfig
    from rfdetr.training import RFDETRModelModule, RFDETRDataModule, build_trainer

    smoke = args.mode == 'smoke'
    epochs = 1 if smoke else 2
    data_root = Path(args.data).resolve()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    if not torch.cuda.is_available():
        raise RuntimeError('Enable a Kaggle GPU before training.')
    splits = {}
    for split in ('train', 'valid', 'test'):
        annotated = json.loads((data_root / split / '_annotations.coco.json').read_text())
        splits[split] = {'images': len(annotated['images']), 'boxes': len(annotated['annotations'])}
        if not annotated['images'] or not annotated['annotations']:
            raise RuntimeError(f'Empty split: {split}')
        if annotated['categories'] != [{'id': 0, 'name': 'person', 'supercategory': 'person'}]:
            raise RuntimeError('Expected the single person category from the prepared crop dataset.')
    print('DATA:', json.dumps(splits), flush=True)
    print('WARNING: weak full-crop boxes; metrics do NOT establish campus detection accuracy.', flush=True)
    config = TrainConfig(dataset_dir=str(data_root), output_dir=str(output), epochs=epochs,
        batch_size=4, grad_accum_steps=4, lr=1e-5, lr_encoder=1e-6,
        weight_decay=1e-4, num_workers=2, seed=42, multi_scale=False,
        expanded_scales=False, early_stopping=False, use_ema=True,
        compute_val_loss=True, wandb=False, tensorboard=False)
    model_config = RFDETRMediumConfig(num_classes=1, device='cuda')
    write_json(output / 'experiment.json', {
        'mode': args.mode, 'epochs': epochs, 'batch_size': 4, 'grad_accum_steps': 4,
        'precision': '16-mixed', 'devices': 1, 'resolution': 576, 'splits': splits,
        'sources': ['whurobin/market1501', 'ouassimaazzouzi/msmt17'],
        'labels': 'weak_full_crop', 'production_approved': False})
    seed_everything(42, workers=True)

    def scalar(value):
        if torch.is_tensor(value):
            if value.numel() != 1:
                return None
            value = value.detach().cpu().item()
        try:
            value = float(value)
            return value if math.isfinite(value) else None
        except (TypeError, ValueError):
            return None

    class Progress(Callback):
        def __init__(self):
            self.phase = 'setup'
            self.batch = self.total = 0
            self.started = self.last_print = time.monotonic()

        def emit(self, text):
            print(text, flush=True)
            with (output / 'progress.log').open('a', encoding='utf-8') as stream:
                stream.write(text + '\n')

        def start(self, trainer, phase, total):
            self.phase = phase
            self.total = int(total)
            self.started = self.last_print = time.monotonic()
            self.emit(f'PROGRESS | {phase} | epoch {trainer.current_epoch+1}/{epochs} | total {total}')

        def update(self, trainer, outputs, index):
            self.batch = index + 1
            now = time.monotonic()
            if self.batch not in (1, self.total) and self.batch % 50 and now-self.last_print < 15:
                return
            elapsed = now-self.started
            rate = self.batch/max(elapsed, 1e-6)
            loss = scalar(outputs.get('loss')) if isinstance(outputs, dict) else scalar(outputs)
            eta = max(0, self.total-self.batch)/rate/60
            self.last_print = now
            self.emit(f'PROGRESS | {self.phase} | epoch {trainer.current_epoch+1}/{epochs}'
                f' | batch {self.batch}/{self.total} | {100*self.batch/max(self.total,1):.1f}%'
                f' | loss {loss} | {rate:.2f} batch/s | ETA {eta:.1f} min')

        def on_train_epoch_start(self, trainer, module):
            self.start(trainer, 'train', trainer.num_training_batches)

        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            self.update(trainer, outputs, batch_idx)

        def on_validation_epoch_start(self, trainer, module):
            self.start(trainer, 'validation', sum(trainer.num_val_batches))

        def on_validation_batch_end(self, trainer, module, outputs, batch, batch_idx, dataloader_idx=0):
            self.update(trainer, outputs, batch_idx)

    exports = []
    class ExportEpoch(Callback):
        def on_train_epoch_end(self, trainer, module):
            if smoke or not trainer.is_global_zero:
                return
            completed = trainer.current_epoch + 1
            path = output / f'epoch-{completed}.ckpt'
            temp = path.with_suffix('.ckpt.tmp')
            trainer.save_checkpoint(str(temp))
            saved = torch.load(temp, map_location='cpu', weights_only=False)
            if saved.get('epoch') != completed-1 or not saved.get('state_dict') or not saved.get('optimizer_states'):
                raise RuntimeError('Checkpoint epoch/weights/optimizer verification failed.')
            del saved
            os.replace(temp, path)
            exports.append({'completed_epochs': completed, 'checkpoint': str(path),
                'bytes': path.stat().st_size, 'sha256': sha256_file(path), 'global_step': trainer.global_step})
            write_json(output / 'checkpoints.json', {'requested_epochs': 2, 'exports': exports})
            print(f'PROGRESS | CHECKPOINT VERIFIED | epoch {completed} | {path}', flush=True)

    gc.collect()
    torch.cuda.empty_cache()
    module = RFDETRModelModule(model_config, config)
    datamodule = RFDETRDataModule(model_config, config)
    trainer = build_trainer(config, model_config, accelerator='gpu', devices=1,
        precision='16-mixed', log_every_n_steps=10, num_sanity_val_steps=0,
        limit_train_batches=32 if smoke else 1.0, limit_val_batches=8 if smoke else 1.0)
    trainer.callbacks.extend([Progress(), ExportEpoch(), ModelCheckpoint(
        dirpath=str(output / 'recovery'), filename='recovery-{epoch}-{step}',
        train_time_interval=timedelta(minutes=15), every_n_epochs=0,
        save_on_train_epoch_end=False, save_last=True, save_top_k=1)])
    print(f'PROGRESS | START {args.mode.upper()} | FP16 | one GPU | epochs={epochs}', flush=True)
    trainer.fit(module, datamodule)
    if trainer.interrupted:
        raise RuntimeError('Training interrupted; refusing a successful result.')
    if smoke:
        print('SMOKE PASSED: train and validation completed.', flush=True)
        return
    if [entry['completed_epochs'] for entry in exports] != [1, 2]:
        raise RuntimeError('Expected exactly two completed epoch checkpoints.')

    # COCO RF-DETR defaults test to valid: explicitly map held-out test to a separate valid root.
    evaluation_root = output / 'heldout-evaluation'
    evaluation_root.mkdir()
    for name, original in [('train', 'train'), ('valid', 'test')]:
        (evaluation_root / name).symlink_to(data_root / original, target_is_directory=True)
    eval_config = config.model_copy(update={'dataset_dir': str(evaluation_root)})
    eval_datamodule = RFDETRDataModule(model_config, eval_config)
    print('PROGRESS | HELDOUT TEST: evaluating only original test split, not validation.', flush=True)
    metrics = trainer.validate(module, datamodule=eval_datamodule, ckpt_path=exports[-1]['checkpoint'])
    clean_metrics = [{key: scalar(value) for key, value in row.items()} for row in metrics]
    write_json(output / 'heldout-test.json', {'split': 'test', 'samples': splits['test']['images'],
        'checkpoint': exports[-1]['checkpoint'], 'metrics': clean_metrics,
        'warning': 'Weak full-crop evaluation, not scene detection accuracy.'})
    for entry in exports:
        if sha256_file(entry['checkpoint']) != entry['sha256']:
            raise RuntimeError('Post-test checkpoint checksum mismatch.')
    write_json(output / 'result.json', {'status': 'complete', 'completed_epochs': 2,
        'exports': exports, 'test_report': str(output / 'heldout-test.json'),
        'labels': 'weak_full_crop', 'production_approved': False})
    print(f'RESULT READY | {output / "result.json"}', flush=True)
    print('NORMAL FINISH: wait for Kaggle Success, then download epoch-2.ckpt and result.json.', flush=True)


if __name__ == '__main__':
    main()
