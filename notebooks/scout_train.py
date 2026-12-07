"""Single-GPU RF-DETR training child process, explicit progress and durable outputs."""
import argparse
import hashlib
import json
import math
import os
import time
from datetime import timedelta
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    if not 1 <= args.epochs <= 100:
        raise ValueError('epochs must be 1..100')
    import torch
    from pytorch_lightning import Callback, seed_everything
    from pytorch_lightning.callbacks import ModelCheckpoint
    from rfdetr.config import RFDETRMediumConfig, TrainConfig
    from rfdetr.training import RFDETRModelModule, RFDETRDataModule, build_trainer
    from scout_prepare import write_json
    if not torch.cuda.is_available():
        raise RuntimeError('Enable Kaggle GPU T4 before training')
    manifest = json.loads((args.data / 'dataset-manifest.json').read_text())
    if manifest.get('pseudo_labels_allowed') is not False or manifest.get('sequence') != 1:
        raise ValueError('Expected audited SCOUT preparation manifest')
    for split in ('train', 'valid', 'test'):
        if not (args.data / split / '_annotations.coco.json').is_file():
            raise FileNotFoundError(split)
    args.output.mkdir(parents=True, exist_ok=False)
    seed_everything(42, workers=True)
    torch.set_num_threads(2)
    epochs = 1 if args.smoke else args.epochs
    config = TrainConfig(dataset_dir=str(args.data), output_dir=str(args.output), epochs=epochs,
        batch_size=2, grad_accum_steps=8, lr=1e-4, lr_encoder=1e-5, weight_decay=1e-4,
        num_workers=0, seed=42, multi_scale=False, expanded_scales=False,
        amp_dtype='fp16', warmup_epochs=.2, checkpoint_interval=1, skip_best_epochs=0,
        use_ema=True, compute_val_loss=True, early_stopping=True, early_stopping_patience=3,
        early_stopping_use_ema=True, wandb=False, tensorboard=False, run_test=False,
        progress_bar=None)
    model_config = RFDETRMediumConfig(num_classes=1, device='cuda')
    write_json(args.output / 'experiment.json', dict(initialization='Official RF-DETR Medium COCO pretrained',
        smoke=args.smoke, requested_epochs=epochs, training_config=config.model_dump(mode='json'),
        model_config=model_config.model_dump(mode='json'), dataset=manifest,
        note='Only validation selects checkpoints; held-out test is not used by fit.'))

    class Progress(Callback):
        def __init__(self):
            self.started = self.last = time.monotonic()
        def report(self, trainer, phase, index, total, outputs=None):
            now = time.monotonic()
            if index != 1 and index != total and now-self.last < 15:
                return
            self.last = now
            loss = outputs.get('loss') if isinstance(outputs, dict) else None
            if torch.is_tensor(loss):
                loss = float(loss.detach().cpu())
            state = dict(phase=phase, epoch=trainer.current_epoch+1, epochs=epochs,
                batch=index, total_batches=total, elapsed_seconds=round(now-self.started, 1), loss=loss)
            write_json(args.output / 'progress.json', state)
            print('PROGRESS | ' + json.dumps(state), flush=True)
        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            self.report(trainer, 'train', batch_idx+1, int(trainer.num_training_batches), outputs)
        def on_validation_batch_end(self, trainer, module, outputs, batch, batch_idx, dataloader_idx=0):
            self.report(trainer, 'validation', batch_idx+1, int(sum(trainer.num_val_batches)))
        def on_validation_end(self, trainer, module):
            metrics = {}
            for key, value in trainer.callback_metrics.items():
                if torch.is_tensor(value) and value.numel() == 1:
                    value = float(value.detach().cpu())
                    if math.isfinite(value): metrics[key] = value
            print('METRICS | ' + json.dumps(metrics), flush=True)
            write_json(args.output / 'latest-validation.json', metrics)

    module = RFDETRModelModule(model_config, config)
    data = RFDETRDataModule(model_config, config)
    trainer = build_trainer(config, model_config, accelerator='gpu', devices=1, precision='16-mixed',
        num_sanity_val_steps=0, log_every_n_steps=10,
        limit_train_batches=8 if args.smoke else 1.0, limit_val_batches=4 if args.smoke else 1.0)
    trainer.callbacks.extend([Progress(), ModelCheckpoint(dirpath=str(args.output / 'recovery'),
        filename='recovery-{epoch}-{step}', train_time_interval=timedelta(minutes=15), every_n_epochs=0,
        save_on_train_epoch_end=False, save_last=True, save_top_k=1)])
    print(f'START | {epochs} epochs | single GPU | FP16 | workers=0 | smoke={args.smoke}', flush=True)
    trainer.fit(module, data, ckpt_path=str(args.resume) if args.resume else None)
    if trainer.interrupted:
        raise RuntimeError('Training interrupted; checkpoints may exist but run is not complete')
    checkpoints = sorted([*args.output.rglob('*.pth'), *args.output.rglob('*.ckpt')])
    if not checkpoints:
        raise RuntimeError('No checkpoint saved; refusing to report success')
    exports = []
    for path in checkpoints:
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        exports.append(dict(file=str(path.relative_to(args.output)), bytes=path.stat().st_size, sha256=digest))
    write_json(args.output / 'checkpoints.json', dict(smoke=args.smoke, checkpoints=exports))
    write_json(args.output / 'completed.json', dict(smoke=args.smoke, completed_epochs=trainer.current_epoch,
        successful=True, test_evaluated=False))
    print('COMPLETE | checkpoints verified on disk. Save Version / download weights before ending Kaggle session.', flush=True)


if __name__ == '__main__':
    main()
