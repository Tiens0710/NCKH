"""Compare original and balanced Color checkpoints on the same CFPD split."""
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if __package__:
    from notebooks.continual_learning.rfdetr_domain_sequence import read_labels
    from notebooks.continual_learning.rfdetr_joint_replay import ANNOTATIONS, compare_model
else:
    from rfdetr_domain_sequence import read_labels
    from rfdetr_joint_replay import ANNOTATIONS, compare_model


def report(root, original, balanced, output):
    categories = json.loads((root / "train" / ANNOTATIONS).read_text())["categories"]
    names = sorted(row["name"] for row in categories)
    ids = dict(enumerate(names, 1))
    comparisons = {}
    for split in ("valid", "test"):
        labels = read_labels(root, split, names)
        comparisons[split] = {}
        for title, path in (("Original", original), ("Balanced", balanced)):
            accuracy = {}
            metrics = compare_model(path, root, {split: labels}, split, ids,
                                    expected_class_names={"person", "face", *names},
                                    box_metrics=True, color_accuracy=accuracy)["all"]
            averages = {}
            for key in ("ap50", "ap50_95", "box_precision", "box_recall", "box_f1"):
                values = [row[key] for row in metrics.values()]
                averages[key] = mean(v for v in values if v is not None) if key.startswith("ap") else mean(
                    v or 0 for v in values)
            averages["matched_color_accuracy"] = accuracy["correct"] / accuracy["matched"] if accuracy["matched"] else None
            comparisons[split][title] = dict(classes=metrics, macro=averages, accuracy_counts=accuracy)
    (output / "color-comparison.json").write_text(json.dumps(
        dict(confidence=.5, iou=.5, splits=comparisons), indent=2), encoding="utf-8")

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    fig.suptitle("RF-DETR Color | Original vs balanced training", fontsize=19, weight="bold")
    test = comparisons["test"]
    keys = ("ap50", "ap50_95", "box_precision", "box_recall", "box_f1", "matched_color_accuracy")
    axes[0, 0].set_title("CFPD test | Summary")
    axes[0, 0].set_xticks(range(len(keys)), ["AP@50", "AP@50:95", "Precision", "Recall", "F1", "Matched\ncolor acc."],
                          fontsize=8)
    axes[0, 0].set_ylim(0, 112)
    axes[0, 0].set_ylabel("Score (%)")
    for index, (prefix, label) in enumerate((("upper_", "Upper clothing"), ("lower_", "Lower clothing"))):
        ax = axes[1, index]
        ax.set_title(f"CFPD test | F1 by color ({label})")
        ax.set_xlabel("F1 (%)")
        ax.set_xlim(0, 103)
        subset = [name for name in names if name.startswith(prefix)]
        ax.set_yticks(range(len(subset)), [name.split("_", 1)[1] for name in subset])
        ax.invert_yaxis()
    axes[0, 1].set_title("Color training loss by epoch")
    axes[0, 1].set(xlabel="Epoch", ylabel="Loss")
    for i, (name, variant, history_path, color) in enumerate(zip(
            test, test.values(), (original.parent / "validation-history.json", output / "validation-history.json"),
            ("#6382a4", "#008377"))):
        shift = (-.18, .18)[i]
        values = [100 * (variant["macro"][k] or 0) for k in keys]
        bars = axes[0, 0].bar(np.arange(len(keys)) + shift, values, .34, label=name, color=color)
        axes[0, 0].bar_label(bars, fmt="%.1f", fontsize=7, padding=2)
        for ax, prefix in zip(axes[1], ("upper_", "lower_")):
            values = [100 * (variant["classes"][k]["box_f1"] or 0) for k in names if k.startswith(prefix)]
            ax.barh(np.arange(len(values)) + shift, values, .34, color=color)
        history = json.loads(history_path.read_text())
        for stage, linestyle in ((1, "-"), (2, "--")):
            rows = [row for row in history if row["stage"] == stage]
            axes[0, 1].plot([row["epoch"] for row in rows], [row["loss"] for row in rows],
                            color=color, ls=linestyle, label=f"{name} / Stage {stage}")
    for ax in axes[0]:
        ax.legend(frameon=False, fontsize=8)
    for ax in axes.flat:
        ax.grid(axis="y" if ax in axes[0] else "x", alpha=.2)
        ax.set_axisbelow(True)
    fig.supxlabel("Confidence ≥ 0.50 and IoU ≥ 0.50 for box metrics. "
                  "Color accuracy uses matched boxes. AP aggregates scores across confidence levels.", fontsize=9)
    for extension in ("png", "pdf"):
        fig.savefig(output / f"color-comparison.{extension}", dpi=185, facecolor="white")
    plt.close(fig)
