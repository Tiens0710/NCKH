"""Adapt singular-value rehearsal to the RF-DETR LV-MHP detector."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import random

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize

from rfdetr.config import RFDETRMediumConfig, TrainConfig
from rfdetr.training import RFDETRDataModule, RFDETRModelModule
from pytorch_lightning import seed_everything

if __package__:
    from .rfdetr_joint_replay import ANNOTATIONS, CLASSES, compare_model, read_split
else:
    from rfdetr_joint_replay import ANNOTATIONS, CLASSES, compare_model, read_split


class SingularUpdate(nn.Module):
    def __init__(self, previous, updated, rank):
        super().__init__()
        u, s, vh = torch.linalg.svd(updated.float() - previous.float(), full_matrices=False)
        self.register_buffer("left", (u[:, :rank] * s[:rank]).contiguous())
        self.register_buffer("right", vh[:rank].contiguous())
        self.alpha = nn.Parameter(torch.full_like(s[:rank], -4.0))

    def forward(self, previous):
        return previous + (self.left * self.alpha.sigmoid()) @ self.right


def install_gates(model, before, after, rank):
    model.load_state_dict(before, strict=True)
    model.requires_grad_(False)
    linear = {
        f"{name}.{field}": (module, field)
        for name, module in model.named_modules(remove_duplicate=False)
        for field in (
            ("weight",) if isinstance(module, nn.Linear)
            else ("in_proj_weight",) if isinstance(module, nn.MultiheadAttention)
            and module.in_proj_weight is not None else ()
        )
    }
    params = dict(model.named_parameters())
    with torch.no_grad():
        for key, original in params.items():
            updated = after[key].to(original)
            if key in linear and original.ndim == 2 and not torch.equal(original, updated):
                module, field = linear[key]
                gate = SingularUpdate(original, updated, rank)
                parametrize.register_parametrization(module, field, gate)
            elif key not in linear and original.is_floating_point():
                original.copy_(original.lerp(updated, 0.5))
        for key, buffer in model.named_buffers():
            if key in after and buffer.is_floating_point():
                buffer.copy_(buffer.lerp(after[key].to(buffer), 0.5))
    return linear


def save_weights(model, linear, metadata, path):
    state = {name: value.detach().cpu() for name, value in model.state_dict().items()
             if ".parametrizations." not in name}
    with torch.no_grad(), parametrize.cached():
        for name, (module, field) in linear.items():
            state[name] = getattr(module, field).detach().cpu()
    temporary = path.with_suffix(".tmp")
    torch.save({**metadata, "model": state}, temporary)
    temporary.replace(path)


def make_replay(old, replay, fraction, seed):
    source = old / "train"
    payload = json.loads((source / ANNOTATIONS).read_text())
    randomizer = random.Random(seed)
    kept = []
    counts = {}
    for dataset in ("prw", "pdestre"):
        pool = [image for image in payload["images"] if image["source_dataset"] == dataset]
        if not pool:
            raise ValueError(f"Missing training images from {dataset}")
        sample = randomizer.sample(pool, math.ceil(fraction * len(pool)))
        kept.extend(sample)
        counts[dataset] = {"sampled": len(sample), "available": len(pool)}
    ids = {image["id"] for image in kept}
    train = replay / "train"
    train.mkdir(parents=True)
    for image in kept:
        (train / image["file_name"]).symlink_to(source / image["file_name"])
    annotations = [ann for ann in payload["annotations"] if ann["image_id"] in ids]
    (train / ANNOTATIONS).write_text(json.dumps({
        **payload, "images": kept, "annotations": annotations,
    }))
    (replay / "valid").symlink_to(old / "valid", target_is_directory=True)
    print("REPLAY |", counts, flush=True)
    return counts


def supervised_logits(outputs, slots):
    """Mask classes with no annotations on this domain."""
    reduced = dict(outputs)
    scores = outputs["pred_logits"]
    mask = torch.zeros(scores.shape[-1], dtype=torch.bool, device=scores.device)
    mask[list(slots)] = True
    reduced["pred_logits"] = scores.masked_fill(~mask, -30)
    for key in ("aux_outputs", "enc_outputs"):
        if key in outputs:
            value = outputs[key]
            reduced[key] = ([supervised_logits(item, slots) for item in value]
                            if isinstance(value, list) else supervised_logits(value, slots))
    return reduced


def person_only(outputs):
    return supervised_logits(outputs, (0,))


def detection_loss(criterion, predictions, targets):
    terms = criterion(predictions, targets)
    return sum(terms[key] * weight for key, weight in criterion.weight_dict.items() if key in terms)


def evaluate(path, new_root, old_root, new_data, split):
    report = {"lv_mhp": compare_model(path, new_root, {split: new_data[split]}, split)["all"]}
    for dataset in ("prw", "pdestre"):
        root = old_root / "by-source" / dataset
        labels = json.loads((root / split / ANNOTATIONS).read_text())
        for image in labels["images"]:
            image["domain"] = "old"
        report[dataset] = compare_model(
            path, root, {split: labels}, split, {1: "person"},
            expected_class_names=set(CLASSES.values()),
        )["all"]
    return report


def balanced_score(report):
    new = sum(metrics["ap50_95"] for metrics in report["lv_mhp"].values()) / len(CLASSES)
    old = sum(report[name]["person"]["ap50_95"] for name in ("prw", "pdestre")) / 2
    return (new + old) / 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("new", "old", "w0", "w1", "output", "replay"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--fraction", type=float, default=.1)
    args = parser.parse_args()
    if not (args.epochs >= 1 and args.rank >= 1 and 0 < args.fraction <= 1):
        parser.error("Use positive epochs and rank, and a replay fraction in (0, 1].")

    seed = 42
    seed_everything(seed, workers=True)
    args.output.mkdir(parents=True)
    counts = make_replay(args.old, args.replay, args.fraction, seed)
    seen = {}
    new_data = {split: read_split(args.new, split, seen) for split in ("train", "valid", "test")}
    before = torch.load(args.w0, map_location="cpu", weights_only=True)["model"]
    w1 = torch.load(args.w1, map_location="cpu", weights_only=False)
    after = w1["model"]
    if before.keys() != after.keys() or any(before[key].shape != after[key].shape for key in before):
        raise ValueError("W0 and W1 state dictionaries do not match.")
    metadata = {key: w1[key] for key in ("args", "model_name", "model_config") if key in w1}
    cfg = RFDETRMediumConfig(device="cuda", num_classes=len(CLASSES), pretrain_weights=str(args.w1))
    config = TrainConfig(dataset_dir=str(args.new), output_dir=str(args.output),
                         epochs=args.epochs, batch_size=2, grad_accum_steps=1,
                         num_workers=0, multi_scale=False, seed=seed, pack_targets=False,
                         augmentation_backend="albumentations")
    module = RFDETRModelModule(cfg, config).cuda()
    model = module.model
    model.load_state_dict(before, strict=True)
    teacher = deepcopy(model).requires_grad_(False).eval()
    linear = install_gates(model, before, after, args.rank)
    del before, after, w1
    gates = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not gates:
        raise RuntimeError("No trainable SVR gates.")
    print(f"SVR | {sum(p.numel() for p in gates):,} trainable coefficients", flush=True)
    optimizer = torch.optim.Adam(gates, lr=.01)
    scaler = torch.amp.GradScaler("cuda")
    new = RFDETRDataModule(cfg, config)
    old = RFDETRDataModule(cfg, config.model_copy(update={"dataset_dir": str(args.replay)}))
    new.setup("fit")
    old.setup("fit")
    new_loader, old_loader = new.train_dataloader(), old.train_dataloader()
    if old._dataset_train.cat2label != {1: 0} or new._dataset_train.cat2label != {i: i - 1 for i in CLASSES}:
        raise ValueError("Unexpected COCO class mapping; person must be logit 0 on both datasets.")
    old_batches = iter(old_loader)
    print("VALIDATION | Stage 1 checkpoint", flush=True)
    baseline = evaluate(args.w1, args.new, args.old, new_data, "valid")
    history = []
    best_score = -math.inf
    best = args.output / "checkpoint_best_svr.pth"
    candidate = args.output / "candidate.pth"
    device = torch.device("cuda")
    frozen_norms = [layer for layer in model.modules()
                    if isinstance(layer, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))]
    for epoch in range(1, args.epochs + 1):
        total = 0.0
        for step, new_batch in enumerate(new_loader, 1):
            old_batch = next(old_batches, None)
            if old_batch is None:
                old_batches = iter(old_loader)
                old_batch = next(old_batches)
            new_samples, new_targets = new.transfer_batch_to_device(new_batch, device, 0)
            old_samples, old_targets = old.transfer_batch_to_device(old_batch, device, 0)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16), parametrize.cached():
                model.train()
                for layer in frozen_norms:
                    layer.eval()
                module.criterion.train()
                new_loss = detection_loss(module.criterion, model(new_samples, new_targets), new_targets)
                model.eval()
                module.criterion.eval()
                old_predictions = model(old_samples)
                replay_loss = detection_loss(module.criterion, person_only(old_predictions), old_targets)
                with torch.no_grad():
                    reference = teacher(old_samples)["pred_logits"][..., 0].float().sigmoid()
                distill_loss = F.binary_cross_entropy_with_logits(
                    old_predictions["pred_logits"][..., 0].float(), reference,
                )
                loss = new_loss + .5 * (replay_loss + distill_loss)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}, step {step}.")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item()
            if step == 1 or step % 100 == 0:
                print(f"SVR | epoch {epoch}/{args.epochs} | step {step}/{len(new_loader)} | loss {total / step:.4f}", flush=True)
        record = {"epoch": epoch, "loss": total / len(new_loader)}
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            save_weights(model, linear, metadata, candidate)
            validation = evaluate(candidate, args.new, args.old, new_data, "valid")
            score = balanced_score(validation)
            record.update(score=score, validation=validation)
            if score > best_score:
                candidate.replace(best)
                best_score = score
            candidate.unlink(missing_ok=True)
        history.append(record)
        (args.output / "validation-history.json").write_text(json.dumps(history, indent=2))
        print(f"SVR | completed epoch {epoch}", flush=True)
    winner = max((row for row in history if "score" in row), key=lambda row: row["score"])
    selected_name = "stage_2" if winner["score"] >= balanced_score(baseline) else "stage_1"
    report = {
        "replay": counts, "rank": args.rank, "trainable_coefficients": sum(p.numel() for p in gates),
        "stage_1_validation": baseline, "stage_2_best_epoch": winner["epoch"],
        "stage_2_validation": winner["validation"], "selected_on_validation": selected_name,
        "stage_1_test": evaluate(args.w1, args.new, args.old, new_data, "test"),
        "stage_2_test": evaluate(best, args.new, args.old, new_data, "test"),
    }
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2))
    print(f"COMPLETE | best Stage 2 epoch {winner['epoch']} | selected {selected_name}", flush=True)


if __name__ == "__main__":
    main()
