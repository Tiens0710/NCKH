"""Optional single-GPU fine-tuning after a verified PRW/P-DESTRE merge."""
import argparse
import csv
import hashlib
import json
import math
import os
import time
from datetime import timedelta
from pathlib import Path

if __package__:
    from .prw_pdestre_prepare import write_json
else:
    from prw_pdestre_prepare import write_json


def scheduler_settings(resume, torch):
    if resume is not None:
        # Restore the scheduler family used by the checkpoint. Older runs used step decay.
        checkpoint = torch.load(resume, map_location='cpu', weights_only=False)
        return checkpoint.get('prw_pdestre_scheduler', {'lr_scheduler': 'step'})
    return {'lr_scheduler': 'cosine', 'lr_scheduler_kwargs': {'min_factor': 0.1}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--early-stop-start-epoch', type=int,
                        help='First epoch whose validation score is used for early stopping.')
    parser.add_argument('--checkpoint-epoch', type=int,
                        help='Name the checkpoint at this completed epoch as a milestone.')
    parser.add_argument('--frame-confidence', type=float, default=0.5,
                        help='Fixed person confidence threshold for validation Frame Accuracy.')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--resume-lr-scale', type=float, default=0.3,
                        help='Multiply restored learning rates by this factor when continuing.')
    args = parser.parse_args()
    if not 1 <= args.epochs <= 100:
        raise ValueError('epochs must be 1..100')
    stop_start = args.early_stop_start_epoch
    if stop_start is None:
        stop_start = min(5, args.epochs)
    if not 1 <= stop_start <= args.epochs:
        parser.error('--early-stop-start-epoch must be between 1 and --epochs')
    if args.checkpoint_epoch is not None and (
        args.smoke or not 1 <= args.checkpoint_epoch <= args.epochs
    ):
        parser.error('--checkpoint-epoch must be within the full training run')
    if not 0 < args.resume_lr_scale <= 1:
        parser.error('--resume-lr-scale must be in (0, 1]')
    if not 0 <= args.frame_confidence <= 1:
        parser.error('--frame-confidence must be in [0, 1]')
    if args.resume is not None and (args.smoke or not args.resume.is_file()):
        parser.error('--resume requires an existing full checkpoint and a non-smoke run')
    import torch
    from pytorch_lightning import Callback, seed_everything
    from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
    from rfdetr.config import RFDETRMediumConfig, TrainConfig
    from rfdetr.training import RFDETRModelModule, RFDETRDataModule, build_trainer
    from rfdetr.training.callbacks import BestModelCallback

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
    schedule = scheduler_settings(args.resume, torch)
    config = TrainConfig(dataset_dir=str(args.data), dataset_file='roboflow',
        output_dir=str(args.output), epochs=epochs,
        batch_size=2, grad_accum_steps=8, lr=1e-4, lr_encoder=1e-5, weight_decay=1e-4,
        num_workers=0, seed=42, multi_scale=False, expanded_scales=False,
        amp_dtype='fp16', warmup_epochs=.2,
        checkpoint_interval=1, skip_best_epochs=0,
        use_ema=True, compute_val_loss=True, early_stopping=False, wandb=False,
        tensorboard=False, run_test=False, progress_bar=None, **schedule)
    model_config = (RFDETRMediumConfig(num_classes=1, device='cuda', pretrain_weights=None)
                    if args.resume else RFDETRMediumConfig(num_classes=1, device='cuda'))
    write_json(args.output / 'experiment.json', dict(
        initialization=str(args.resume) if args.resume else 'Official RF-DETR Medium COCO pretrained',
        smoke=args.smoke, requested_epochs=epochs, checkpoint_epoch=args.checkpoint_epoch,
        frame_confidence=args.frame_confidence,
        resume_lr_scale=args.resume_lr_scale if args.resume else None,
        early_stopping=None if args.smoke else dict(start_epoch=stop_start, patience=2,
                                                   min_delta=.001, metric='val/ema_mAP_50_95'),
        dataset=manifest,
        config=config.model_dump(mode='json'), model_config=model_config.model_dump(mode='json'),
        test_used_for_selection=False, torch=torch.__version__, gpu=torch.cuda.get_device_name(0)))
    history, exports = [], []
    class ValidationEarlyStopping(EarlyStopping):
        def on_validation_end(self, trainer, module):
            if trainer.current_epoch + 1 >= stop_start:
                super().on_validation_end(trainer, module)

    early_stop = ValidationEarlyStopping(monitor='val/ema_mAP_50_95', mode='max',
                                         min_delta=.001, patience=2, check_on_train_epoch_end=False,
                                         verbose=True) if not args.smoke else None

    def scalar(value):
        if torch.is_tensor(value) and value.numel() == 1:
            value = value.detach().cpu().item()
        if isinstance(value, (float, int)) and math.isfinite(value):
            return float(value)
        return None

    class Progress(Callback):
        def __init__(self):
            self.last = self.started = time.monotonic()
            self.resume_epoch = 0
            self.previous_best_map = None
            self.frame_counts = None
            self.last_step = 0
            self.window_losses = []
            self.step_rows = []
            self.loss_path = args.output / 'training-steps.csv'
            self.step_lr = None

        def on_load_checkpoint(self, trainer, module, checkpoint):
            if not checkpoint.get('optimizer_states') or not checkpoint.get('lr_schedulers'):
                raise ValueError('Resume requires a full .ckpt with optimizer and scheduler state.')
            self.resume_epoch = int(checkpoint['epoch']) + 1
            if self.resume_epoch >= epochs:
                raise ValueError(f'Target epochs ({epochs}) must exceed checkpoint epoch {self.resume_epoch}.')
            states = checkpoint.get('callbacks', {})
            prior_score = checkpoint.get('prw_pdestre_previous_best_map')
            for callback in trainer.callbacks:
                if isinstance(callback, BestModelCallback):
                    # The new output directory needs its own best weights file.
                    state = states.pop(callback.state_key, {})
                    saved_score = scalar(state.get('_best_ema'))
                    if saved_score is not None:
                        prior_score = max(prior_score, saved_score) if prior_score is not None else saved_score
            self.previous_best_map = scalar(prior_score)

        def on_train_start(self, trainer, module):
            self.last_step = int(trainer.global_step)
            with self.loss_path.open('w', newline='', encoding='utf-8') as stream:
                csv.writer(stream).writerow(('optimizer_step', 'epoch', 'train_loss', 'max_lr'))
            if args.resume is None:
                return
            # Lightning has restored the optimizer and scheduler by this point.
            for scheduler_config in trainer.lr_scheduler_configs:
                scheduler = scheduler_config.scheduler
                scheduler.base_lrs = [lr * args.resume_lr_scale for lr in scheduler.base_lrs]
                scheduler._last_lr = [lr * args.resume_lr_scale for lr in scheduler.get_last_lr()]
            for optimizer in trainer.optimizers:
                for group in optimizer.param_groups:
                    group['lr'] *= args.resume_lr_scale
                    if 'initial_lr' in group:
                        group['initial_lr'] *= args.resume_lr_scale
            if self.previous_best_map is not None:
                early_stop.best_score = torch.tensor(self.previous_best_map)
            early_stop.wait_count = 0
            learning_rates = [group['lr'] for optimizer in trainer.optimizers
                              for group in optimizer.param_groups]
            print(f'RESUME | completed_epoch={self.resume_epoch} | target={epochs} | '
                  f'lr_scale={args.resume_lr_scale} | max_lr={max(learning_rates):.2g} | '
                  f'previous_best_map={self.previous_best_map}', flush=True)

        def on_save_checkpoint(self, trainer, module, checkpoint):
            checkpoint['prw_pdestre_previous_best_map'] = self.previous_best_map
            checkpoint['prw_pdestre_scheduler'] = schedule

        def report(self, trainer, phase, batch, total, loss=None):
            now = time.monotonic()
            if batch not in (1, total) and now - self.last < 15:
                return
            self.last = now
            state = dict(phase=phase, epoch=trainer.current_epoch + 1, epochs=epochs,
                batch=batch, batches=total, percent=round(100 * batch / max(total, 1), 1),
                elapsed_seconds=round(now - self.started, 1),
                optimizer_step=int(trainer.global_step), loss=scalar(loss))
            write_json(args.output / 'progress.json', state)
            print('PROGRESS | ' + json.dumps(state), flush=True)

        def flush_step_rows(self):
            if not self.step_rows:
                return
            steps, epochs_logged, losses, rates = zip(*self.step_rows)
            loss_values = torch.stack(losses).cpu().tolist()
            with self.loss_path.open('a', newline='', encoding='utf-8') as stream:
                csv.writer(stream).writerows(zip(steps, epochs_logged, loss_values, rates))
            self.step_rows.clear()

        def on_before_optimizer_step(self, trainer, module, optimizer):
            self.step_lr = max(group['lr'] for group in optimizer.param_groups)

        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            # Lightning divides the returned loss by accumulation before backward.
            loss = outputs['loss'].detach().float() * trainer.accumulate_grad_batches
            self.window_losses.append(loss)
            step = int(trainer.global_step)
            if step > self.last_step:
                window_loss = torch.stack(self.window_losses).mean()
                self.step_rows.append((step, trainer.current_epoch + 1, window_loss, self.step_lr))
                self.window_losses.clear()
                self.last_step = step
                if len(self.step_rows) >= 25:
                    self.flush_step_rows()
            self.report(trainer, 'train', batch_idx + 1, int(trainer.num_training_batches), loss)

        def on_train_end(self, trainer, module):
            self.flush_step_rows()

        def on_validation_epoch_start(self, trainer, module):
            # Order: TN, FP, FN, TP. Keep counts on device until the epoch ends.
            self.frame_counts = torch.zeros(4, dtype=torch.long, device=module.device)

        def on_validation_batch_end(self, trainer, module, outputs, batch, batch_idx, dataloader_idx=0):
            self.report(trainer, 'validation', batch_idx + 1, int(sum(trainer.num_val_batches)))
            # The Roboflow COCO loader remaps the sole person category to label 0.
            results, targets = outputs['results'], outputs['targets']
            if len(results) != len(targets):
                raise RuntimeError('Frame Accuracy requires one prediction result per validation image.')
            predicted = torch.stack([
                ((result['labels'] == 0) & (result['scores'] >= args.frame_confidence)).any()
                for result in results
            ])
            actual = torch.stack([(target['labels'] == 0).any() for target in targets])
            self.frame_counts[0] += (~actual & ~predicted).sum()
            self.frame_counts[1] += (~actual & predicted).sum()
            self.frame_counts[2] += (actual & ~predicted).sum()
            self.frame_counts[3] += (actual & predicted).sum()

        def on_validation_end(self, trainer, module):
            if trainer.sanity_checking:
                return
            metrics = ((key, scalar(value)) for key, value in trainer.callback_metrics.items())
            row = {key: value for key, value in metrics if value is not None}
            tn, fp, fn, tp = self.frame_counts.tolist()
            total = tn + fp + fn + tp
            if total:
                row.update({
                    'val/frame_accuracy': (tp + tn) / total,
                    'val/frame_confidence': args.frame_confidence,
                    'val/frame_always_person_accuracy': (tp + fn) / total,
                    'val/frame_tp': tp, 'val/frame_tn': tn, 'val/frame_fp': fp, 'val/frame_fn': fn,
                })
            row['completed_epoch'] = trainer.current_epoch + 1
            row['global_step'] = int(trainer.global_step)
            history.append(row)
            write_json(args.output / 'validation-history.json', history)
            print('METRICS | ' + json.dumps(row), flush=True)

        def on_train_epoch_end(self, trainer, module):
            self.flush_step_rows()
            epoch = trainer.current_epoch + 1
            train_loss = trainer.callback_metrics.get('train/loss_epoch',
                trainer.callback_metrics.get('train/loss'))
            if history and history[-1]['completed_epoch'] == epoch:
                loss = scalar(train_loss)
                if loss is not None:
                    history[-1]['train/loss'] = loss
                    write_json(args.output / 'validation-history.json', history)
            milestone = epoch == args.checkpoint_epoch
            filename = f'milestone-epoch-{epoch}.ckpt' if milestone else f'epoch-{epoch}.ckpt'
            path = args.output / filename
            temporary = path.with_suffix('.ckpt.tmp')
            trainer.save_checkpoint(str(temporary))
            saved = torch.load(temporary, map_location='cpu', weights_only=False)
            if saved.get('epoch') != epoch - 1 or not saved.get('state_dict') or not saved.get('optimizer_states'):
                raise RuntimeError('Saved checkpoint failed epoch/weights/optimizer verification')
            del saved
            os.replace(temporary, path)
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            exports.append(dict(epoch=epoch, file=path.name, bytes=path.stat().st_size,
                                sha256=digest, milestone=milestone))
            retired = [entry for entry in exports[:-1] if not entry['milestone']]
            exports[:] = [entry for entry in exports if entry not in retired]
            write_json(args.output / 'checkpoints.json', exports)
            for entry in retired:
                (args.output / entry['file']).unlink(missing_ok=True)
            print(f'CHECKPOINT VERIFIED | epoch {epoch} | {path}', flush=True)
            if milestone:
                print(f'CHECKPOINT MILESTONE SAVED | epoch {epoch} | {path}', flush=True)

    module = RFDETRModelModule(model_config, config)
    data = RFDETRDataModule(model_config, config)
    trainer = build_trainer(config, model_config, accelerator='gpu', devices=1,
        precision='16-mixed', num_sanity_val_steps=0, log_every_n_steps=10,
        limit_train_batches=8 if args.smoke else 1.0, limit_val_batches=4 if args.smoke else 1.0)
    # Use the verified epoch checkpoint instead of an unbounded second archive.
    trainer.callbacks[:] = [
        callback for callback in trainer.callbacks
        if not (isinstance(callback, ModelCheckpoint) and callback.filename == 'checkpoint_{epoch}')
    ]
    progress = Progress()
    if early_stop is not None:
        trainer.callbacks.append(early_stop)
    trainer.callbacks.extend([progress, ModelCheckpoint(dirpath=str(args.output / 'recovery'),
        filename='recovery-{epoch}-{step}', train_time_interval=timedelta(minutes=15),
        every_n_epochs=0, save_on_train_epoch_end=False, save_last=True, save_top_k=1)])
    print(f"START | epochs={epochs} | one GPU | FP16 | batch 2 x accumulation 8 | "
          f"scheduler={schedule['lr_scheduler']} | smoke={args.smoke}", flush=True)
    trainer.fit(module, data, ckpt_path=str(args.resume) if args.resume else None)
    if trainer.interrupted or not exports:
        raise RuntimeError('Run incomplete; keep recovery files, but do not claim successful training')
    best_checkpoint = None
    best_path = args.output / 'checkpoint_best_total.pth'
    if best_path.is_file():
        # This file was produced by RF-DETR in this run.
        weights = torch.load(best_path, map_location='cpu', weights_only=False)
        source = weights.get('best_total_source')
        saved_epoch = weights.get('epoch')
        del weights
        ema_path = args.output / 'checkpoint_best_ema.pth'
        if saved_epoch is None and source == 'ema' and ema_path.is_file():
            ema_weights = torch.load(ema_path, map_location='cpu', weights_only=False)
            saved_epoch = ema_weights.get('epoch')
            del ema_weights
        # The library can backfill the final EMA file when every validation mAP is zero.
        positive_map = any(row.get('val/ema_mAP_50_95', 0) > 0 for row in history)
        best_epoch = int(saved_epoch) + 1 if saved_epoch is not None and positive_map else None
        best_checkpoint = dict(file=best_path.name, epoch=best_epoch, source=source)
    current_best_map = max((row['val/ema_mAP_50_95'] for row in history
                            if 'val/ema_mAP_50_95' in row), default=None)
    write_json(args.output / 'completed.json', dict(successful=True, smoke=args.smoke,
        completed_epochs=exports[-1]['epoch'], checkpoints=exports,
        best_checkpoint=best_checkpoint, resumed_from_epoch=progress.resume_epoch or None,
        previous_best_map=progress.previous_best_map, current_best_map=current_best_map,
        test_evaluated=False))
    print('COMPLETE | verified epoch checkpoints saved; held-out test has not been evaluated.', flush=True)


if __name__ == '__main__':
    main()
