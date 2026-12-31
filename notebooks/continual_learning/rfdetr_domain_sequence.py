"""Train RF-DETR sequentially on People, Face and labeled clothing Color."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
import math
from pathlib import Path
import random
import shutil

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize
from torch.utils.data import DataLoader, WeightedRandomSampler

from pytorch_lightning import seed_everything
from rfdetr.config import RFDETRMediumConfig, TrainConfig
from rfdetr.training import RFDETRDataModule, RFDETRModelModule

if __package__:
    from .rfdetr_joint_replay import ANNOTATIONS, compare_model
    from .rfdetr_svr_stage2 import detection_loss, install_gates, save_weights, supervised_logits
else:
    from rfdetr_joint_replay import ANNOTATIONS, compare_model
    from rfdetr_svr_stage2 import detection_loss, install_gates, save_weights, supervised_logits


def read_labels(root, split, classes):
    data = json.loads((root / split / ANNOTATIONS).read_text(encoding="utf-8"))
    mapping = {cat["id"]: cat["name"] for cat in data["categories"] if cat["name"] in classes}
    if set(mapping.values()) != set(classes):
        raise ValueError(f"{root}/{split}: expected category names {classes}")
    data["categories"] = [{"id": i, "name": name} for i, name in enumerate(classes, 1)]
    index = {name: i for i, name in enumerate(classes, 1)}
    data["annotations"] = [
        {**ann, "category_id": index[mapping[ann["category_id"]]]}
        for ann in data["annotations"] if ann["category_id"] in mapping
    ]
    if split == "train" and {ann["category_id"] for ann in data["annotations"]
                             if not ann.get("iscrowd")} != set(index.values()):
        raise ValueError(f"{root}/{split}: missing usable annotations for {classes}")
    for image in data["images"]:
        image["domain"] = "new"
    return data


def sample(data, fraction, seed):
    ids = sorted(image["id"] for image in data["images"])
    selected = set(random.Random(seed).sample(ids, math.ceil(fraction * len(ids))))
    return {**data, "images": [row for row in data["images"] if row["id"] in selected],
            "annotations": [ann for ann in data["annotations"] if ann["image_id"] in selected]}


def build_loader(cfg, config, views, workspace, epoch_batch):
    for split, data in views.items():
        folder = workspace / split
        folder.mkdir(parents=True)
        for row in data["images"]:
            link = folder / row["file_name"]
            source = row.pop("source_path")
            try:
                link.hardlink_to(source)
            except OSError:
                shutil.copyfile(source, link)
        (folder / ANNOTATIONS).write_text(json.dumps(data), encoding="utf-8")
    data = RFDETRDataModule(cfg, config.model_copy(update={
        "dataset_dir": str(workspace),
        "batch_size": epoch_batch,
        "class_names": [category["name"] for category in views["train"]["categories"]],
    }))
    data.setup("fit")
    expected = {cat["id"]: cat["id"] - 1 for cat in views["train"]["categories"]}
    if data._dataset_train.cat2label != expected:
        raise RuntimeError(f"Unexpected class mapping in {workspace}")
    return data, data.train_dataloader()


def loader_for(cfg, config, root, train, valid, workspace, batch_size):
    views = {}
    for split, payload in (("train", train), ("valid", valid)):
        views[split] = {**payload, "images": [
            {**row, "source_path": str((root / split / row["file_name"]).resolve()),
             "file_name": f"{index:07d}{Path(row['file_name']).suffix}"}
            for index, row in enumerate(payload["images"])
        ]}
    return build_loader(cfg, config, views, workspace, batch_size)


def evaluate(path, domains, vocabulary, split, validation_fraction):
    results = {}
    for name, (root, classes) in domains.items():
        payload = read_labels(root, split, classes)
        if split == "valid" and name in validation_fraction:
            payload = sample(payload, validation_fraction[name], 42)
        results[name] = compare_model(
            path, root, {split: payload}, split, dict(enumerate(classes, 1)),
            expected_class_names=set(vocabulary), box_metrics=True,
        )["all"]
    return results


def score(report):
    scores = {}
    for name, domain in report.items():
        values = [value["ap50_95"] for value in domain.values() if value["ap50_95"] is not None]
        if not values:
            raise ValueError("Validation domain contains no usable labels.")
        scores[name] = sum(values) / len(values)
    people = [scores.pop(name) for name in ("prw", "pdestre") if name in scores]
    if people:
        scores["people"] = sum(people) / len(people)
    return sum(scores.values()) / len(scores)


def transfer(data, batch, device, slots):
    images, targets = data.transfer_batch_to_device(batch, device, 0)
    index = torch.tensor(slots, dtype=torch.long, device=device)
    for target in targets:
        target["labels"] = index[target["labels"]]
    return images, targets


def balance_color_loader(data, loader, train, output):
    labels = defaultdict(set)
    for ann in train["annotations"]:
        if not ann.get("iscrowd"):
            labels[ann["image_id"]].add(ann["category_id"])
    frequencies = Counter(cat for classes in labels.values() for cat in classes)
    dataset = data._dataset_train
    weights = [
        max((min(3., max(1., math.sqrt(180 / frequencies[cat])))
             for cat in labels[image_id]), default=1.)
        for image_id in dataset.ids
    ]
    weights = torch.tensor(weights, dtype=torch.double)
    samples = len(loader) * loader.batch_size
    sampler = WeightedRandomSampler(weights, samples, replacement=True,
                                    generator=torch.Generator().manual_seed(42))
    expected = defaultdict(float)
    exposure = weights.mul(samples / weights.sum()).tolist()
    for image_id, weight in zip(dataset.ids, exposure):
        for cat in labels[image_id]:
            expected[cat] += weight
    stats = {row["name"]: {"train_images": frequencies[row["id"]],
                           "expected_draws_per_epoch": round(expected[row["id"]], 1)}
             for row in train["categories"]}
    (output / "color-sampling.json").write_text(json.dumps(stats, indent=2))
    print("COLOR SAMPLING |", stats, flush=True)
    return DataLoader(dataset, batch_size=loader.batch_size, sampler=sampler,
                      collate_fn=loader.collate_fn, drop_last=True, pin_memory=loader.pin_memory,
                      num_workers=loader.num_workers, persistent_workers=loader.persistent_workers,
                      worker_init_fn=loader.worker_init_fn, prefetch_factor=loader.prefetch_factor)


def fit_round(checkpoint, previous_names, current, domains, workspace, output,
              epochs, fraction, rank, device, balance_color=False):
    new_root, new_names = domains[current]
    names = previous_names + new_names
    previous_domains = {key: items for key, items in domains.items() if key != current}
    validation = {key: fraction for key in previous_domains}
    output.mkdir(parents=True)
    cfg = RFDETRMediumConfig(device=str(device), num_classes=len(names), pretrain_weights=str(checkpoint))
    config = TrainConfig(dataset_dir=str(new_root), output_dir=str(output), epochs=epochs,
                         batch_size=2, grad_accum_steps=1, num_workers=0, multi_scale=False,
                         pack_targets=False, augmentation_backend="torchvision", class_names=names)
    module = RFDETRModelModule(cfg, config).to(device)
    model = module.model
    # RF-DETR expands the head by tiling existing outputs. Initialize the newly assigned slots
    # explicitly so they start with a foreground prior independent of the earlier tasks.
    old_metadata = torch.load(checkpoint, map_location="cpu", weights_only=True)
    old_weights = old_metadata["model"]
    heads = {"class_embed": model.class_embed, **{
        f"transformer.enc_out_class_embed.{i}": head
        for i, head in enumerate(model.transformer.enc_out_class_embed)
    }}
    with torch.no_grad():
        for name, head in heads.items():
            previous_weight = old_weights[f"{name}.weight"]
            previous_bias = old_weights[f"{name}.bias"]
            if previous_weight.shape[0] != len(previous_names) + 1:
                raise ValueError(f"Wrong predecessor head shape: {name}")
            nn.init.normal_(head.weight[len(previous_names):len(names)], std=.01)
            head.bias[len(previous_names):len(names)].fill_(-math.log(99))
            head.weight[-1].copy_(previous_weight[-1])
            head.bias[-1].copy_(previous_bias[-1])
    before = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    metadata = {"args": config.model_dump(mode="json"), "model_name": "rfdetr_medium",
                "model_config": cfg.model_dump(mode="json")}
    metadata["model_name"] = old_metadata.get("model_name") or "rfdetr_medium"
    del old_weights, old_metadata
    torch.save({**metadata, "model": before}, output / "w0.pth")
    new_train = read_labels(new_root, "train", new_names)
    new_valid = read_labels(new_root, "valid", new_names)
    new_data, new_loader = loader_for(cfg, config, new_root, new_train, new_valid, workspace / "new", 2)
    if balance_color:
        new_loader = balance_color_loader(new_data, new_loader, new_train, output)
    slots = tuple(names.index(name) for name in new_names)
    history = []
    best = output / "checkpoint_best.pth"
    best_stage = {}
    candidate = output / "candidate.pth"
    frozen_norms = [layer for layer in model.modules()
                    if isinstance(layer, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))]
    for stage in (1, 2):
        replay = []
        layers = {}
        if stage == 1:
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
        else:
            after = torch.load(output / "w1.pth", map_location="cpu", weights_only=True)["model"]
            teacher = deepcopy(model).requires_grad_(False).eval()
            teacher.load_state_dict(before, strict=True)
            layers = install_gates(model, before, after, rank)
            del after
            gates = [parameter for parameter in model.parameters() if parameter.requires_grad]
            if not gates:
                raise RuntimeError("No trainable SVD gates.")
            optimizer = torch.optim.Adam(gates, lr=.01)
            for key, (root, classes) in previous_domains.items():
                # The prior round's memory is reconstructed deterministically from training only.
                memory = sample(read_labels(root, "train", classes), fraction, 42)
                data, loader = loader_for(cfg, config, root, memory,
                                          read_labels(root, "valid", classes), workspace / key, 1)
                replay.append((data, loader, tuple(names.index(name) for name in classes)))
        scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
        replay_loaders = [iter(loader) for _, loader, _ in replay]
        for epoch in range(1, epochs + 1):
            total = 0.0
            for step, batch in enumerate(new_loader, 1):
                model.train()
                module.criterion.train()
                if stage == 2:
                    for layer in frozen_norms:
                        layer.eval()
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, enabled=device.type == "cuda"), parametrize.cached():
                    images, targets = transfer(new_data, batch, device, slots)
                    predictions = supervised_logits(model(images, targets), slots)
                    loss = detection_loss(module.criterion, predictions, targets)
                    if replay:
                        index = (step - 1) % len(replay)
                        data, loader, old_slots = replay[index]
                        old = next(replay_loaders[index], None)
                        if old is None:
                            replay_loaders[index] = iter(loader)
                            old = next(replay_loaders[index])
                        images, targets = transfer(data, old, device, old_slots)
                        model.eval()
                        module.criterion.eval()
                        predictions = model(images)
                        replay_loss = detection_loss(module.criterion, supervised_logits(predictions, old_slots), targets)
                        with torch.no_grad():
                            labels = teacher(images)["pred_logits"][..., list(old_slots)].float().sigmoid()
                        distill = F.binary_cross_entropy_with_logits(
                            predictions["pred_logits"][..., list(old_slots)].float(), labels,
                        )
                        loss = loss + .5 * (replay_loss + distill)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite {current} Stage {stage} loss at epoch {epoch}, step {step}.")
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total += loss.item()
                if step == 1 or step % 100 == 0:
                    print(f"{current} | stage {stage} | epoch {epoch}/{epochs} | "
                          f"step {step}/{len(new_loader)} | loss {total / step:.4f}", flush=True)
            record = {"stage": stage, "epoch": epoch, "loss": total / len(new_loader)}
            if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
                save_weights(model, layers, metadata, candidate)
                selected_domains = {current: domains[current]} if stage == 1 else domains
                report = evaluate(candidate, selected_domains, names, "valid", validation)
                record.update(validation=report, score=score(report))
                if stage not in best_stage or record["score"] > best_stage[stage]["score"]:
                    best_stage[stage] = record
                    candidate.replace(output / ("w1.pth" if stage == 1 else "checkpoint_svr.pth"))
                candidate.unlink(missing_ok=True)
            history.append(record)
            (output / "validation-history.json").write_text(json.dumps(history, indent=2))
    # Compare the two candidates on exactly the same validation domains.
    reports = {file: evaluate(output / file, domains, names, "valid", validation)
               for file in ("w1.pth", "checkpoint_svr.pth")}
    selected = max(reports, key=lambda file: score(reports[file]))
    shutil.copyfile(output / selected, best)
    memory = sample(new_train, fraction, 42)
    (output / "replay-memory.json").write_text(json.dumps({
        name: [row["file_name"] for row in sample(read_labels(root, "train", classes), fraction, 42)["images"]]
        for name, (root, classes) in domains.items()
    }, indent=2))
    summary = {"selected": selected, "memory_images": len(memory["images"]), "validation": reports}
    if current == "color":
        summary["held_out_test"] = evaluate(best, domains, names, "test", {})
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"COMPLETE | {current} | selected {selected}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round", choices=("face", "color"))
    for name in ("people", "face", "checkpoint", "output", "workspace"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--color", type=Path)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--fraction", type=float, default=.1)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--balance-color", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.rank < 1 or not 0 < args.fraction <= 1:
        parser.error("Expected positive epochs/rank and a fraction in (0, 1].")
    if args.balance_color and args.round != "color":
        parser.error("--balance-color requires the Color round.")
    domains = {"prw": (args.people / "by-source" / "prw", ["person"]),
               "pdestre": (args.people / "by-source" / "pdestre", ["person"]),
               "face": (args.face, ["face"])}
    previous = ["person"]
    if args.round == "color":
        if args.color is None:
            parser.error("Color requires a COCO dataset with reviewed garment-color bounding boxes.")
        categories = json.loads((args.color / "train" / ANNOTATIONS).read_text())["categories"]
        names = sorted(category["name"] for category in categories)
        if len(set(names)) < 2 or any(not name.startswith(("upper_", "lower_")) or name.endswith("_clothing")
                                      for name in names):
            parser.error("Use color categories such as upper_black and lower_blue.")
        domains["color"] = args.color, names
        previous.append("face")
        for root, classes in domains.values():
            read_labels(root, "test", classes)
    seed_everything(42, workers=True)
    fit_round(args.checkpoint, previous, args.round, domains, args.workspace, args.output,
              args.epochs, args.fraction, args.rank, torch.device("cuda"), args.balance_color)


if __name__ == "__main__":
    main()
