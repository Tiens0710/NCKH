"""Optional single-GPU fine-tuning after a verified PRW/P-DESTRE merge."""
import argparse
import hashlib
import json
import math
import os
import time
from datetime import timedelta
from pathlib import Path

from prw_pdestre_prepare import write_json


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

    manifest = json.loads((args.data / 'dataset-manifest.json').read_text(encoding='utf-8'))
    if (manifest.get('ready') is not True or manifest.get('datasets') != ['prw', 'pdestre']
            or manifest.get('labels') != 'original_scene_boxes'):
        raise ValueError('Expected a completed PRW/P-DESTRE original-scene merge manifest')
    if not torch.cuda.is_available():
        raise RuntimeError('Enable GPU T4 before training')
    args.output.mkdir(parents=True, exist_ok=False)
    seed_everything(42, workers=True)
    torch.set_num_threads(2)
    epochs = 1 if args.smoke else args.epochs
    config = TrainConfig(dataset_dir=str(args.data), output_dir=str(args.output), epochs=epochs,
        batch_size=2, grad_accum_steps=8, lr=1e-4, lr_encoder=1e-5, weight_decay=1e-4,
        num_workers=0, seed=42, multi_scale=False, expanded_scales=False,
        amp_dtype='fp16', warmup_epochs=.2, checkpoint_interval=1, skip_best_epochs=0,
        use_ema=True, compute_val_loss=True, early_stopping=not args.smoke,
        early_stopping_patience=3, early_stopping_use_ema=True, wandb=False,
        tensorboard=False, run_test=False, progress_bar=None)
    model_config = RFDETRMediumConfig(num_classes=1, device='cuda')
    write_json(args.output / 'experiment.json', dict(
        initialization='Official RF-DETR Medium COCO pretrained; independent of previous crop experiment',
        smoke=args.smoke, requested_epochs=epochs, dataset=manifest,
        config=config.model_dump(mode='json'), model_config=model_config.model_dump(mode='json'),
        test_used_for_selection=False, torch=torch.__version__, gpu=torch.cuda.get_device_name(0)))
    history, exports = [], []

    def scalar(value):
        if torch.is_tensor(value) and value.numel() == 1:
            value = value.detach().cpu().item()
        if isinstance(value, (float, int)) and math.isfinite(value):
            return float(value)
        return None

    class Progress(Callback):
        def __init__(self):
            self.last = self.started = time.monotonic()

        def report(self, trainer, phase, batch, total, outputs=None):
            now = time.monotonic()
            if batch not in (1, total) and now - self.last < 15:
                return
            self.last = now
            state = dict(phase=phase, epoch=trainer.current_epoch + 1, epochs=epochs,
                batch=batch, batches=total, percent=round(100 * batch / max(total, 1), 1),
                elapsed_seconds=round(now - self.started, 1),
                loss=scalar(outputs.get('loss')) if isinstance(outputs, dict) else None)
            write_json(args.output / 'progress.json', state)
            print('PROGRESS | ' + json.dumps(state), flush=True)

        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            self.report(trainer, 'train', batch_idx + 1, int(trainer.num_training_batches), outputs)

        def on_validation_batch_end(self, trainer, module, outputs, batch, batch_idx, dataloader_idx=0):
            self.report(trainer, 'validation', batch_idx + 1, int(sum(trainer.num_val_batches)))

        def on_validation_end(self, trainer, module):
            row = {k: scalar(v) for k, v in trainer.callback_metrics.items() if scalar(v) is not None}
            row['completed_epoch'] = trainer.current_epoch + 1
            history.append(row)
            write_json(args.output / 'validation-history.json', history)
            print('METRICS | ' + json.dumps(row), flush=True)

        def on_train_epoch_end(self, trainer, module):
            epoch = trainer.current_epoch + 1
            path = args.output / f'epoch-{epoch}.ckpt'
            temporary = path.with_suffix('.ckpt.tmp')
            trainer.save_checkpoint(str(temporary))
            saved = torch.load(temporary, map_location='cpu', weights_only=False)
            if saved.get('epoch') != epoch - 1 or not saved.get('state_dict') or not saved.get('optimizer_states'):
                raise RuntimeError('Saved checkpoint failed epoch/weights/optimizer verification')
            del saved
            os.replace(temporary, path)
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            exports.append(dict(epoch=epoch, file=path.name, bytes=path.stat().st_size, sha256=digest))
            write_json(args.output / 'checkpoints.json', exports)
            print(f'CHECKPOINT VERIFIED | epoch {epoch} | {path}', flush=True)

    module = RFDETRModelModule(model_config, config)
    data = RFDETRDataModule(model_config, config)
    trainer = build_trainer(config, model_config, accelerator='gpu', devices=1,
        precision='16-mixed', num_sanity_val_steps=0, log_every_n_steps=10,
        limit_train_batches=8 if args.smoke else 1.0, limit_val_batches=4 if args.smoke else 1.0)
    trainer.callbacks.extend([Progress(), ModelCheckpoint(dirpath=str(args.output / 'recovery'),
        filename='recovery-{epoch}-{step}', train_time_interval=timedelta(minutes=15),
        every_n_epochs=0, save_on_train_epoch_end=False, save_last=True, save_top_k=1)])
    print(f'START | epochs={epochs} | one T4 | FP16 | batch 2 x accumulation 8 | smoke={args.smoke}', flush=True)
    trainer.fit(module, data, ckpt_path=str(args.resume) if args.resume else None)
    if trainer.interrupted or not exports:
        raise RuntimeError('Run incomplete; keep recovery files, but do not claim successful training')
    write_json(args.output / 'completed.json', dict(successful=True, smoke=args.smoke,
        completed_epochs=exports[-1]['epoch'], checkpoints=exports, test_evaluated=False))
    print('COMPLETE | verified epoch checkpoints saved; held-out test has not been evaluated.', flush=True)


if __name__ == '__main__':
    main()
