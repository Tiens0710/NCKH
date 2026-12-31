"""Compare CFPD garment pixels using one LAB model fitted on training crops."""
import csv
import json
from shutil import copyfileobj
from zipfile import ZipFile

import cv2
import h5py
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import f1_score
from sklearn.neighbors import NearestCentroid

def lab_feature(pixels):
    pixels = pixels[np.linspace(0, len(pixels) - 1, min(512, len(pixels)), dtype=int)]
    lab = cv2.cvtColor(pixels.astype(np.float32)[None] / 255, cv2.COLOR_RGB2LAB)[0]
    if len(lab) == 1:
        return lab[0].copy()
    cv2.setRNGSeed(42)
    _, groups, centers = cv2.kmeans(
        lab, min(5, len(lab)), None,
        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 20, .1),
        2, cv2.KMEANS_PP_CENTERS,
    )
    return centers[np.bincount(groups.ravel()).argmax()]

def run(archive, root, output, *, predict=None, model_name=None, part_ids=None, split="valid"):
    if predict is None:
        return run_segformer(archive, root, output)
    methods = ("Crop", f"Mask {model_name}", "Mask nhãn thật")
    parts = {"upper": ("Áo", part_ids["upper"]), "lower": ("Quần / váy", part_ids["lower"])}
    output.mkdir(parents=True, exist_ok=True)
    data = {s: json.loads((root / s / "_annotations.coco.json").read_text())
            for s in ("train", split)}
    names = {r["id"]: r["name"] for r in data["train"]["categories"]}
    samples = {r["file_name"]: (s, r["id"]) for s, d in data.items() for r in d["images"]}
    targets = {(s, a["image_id"], tuple(a["bbox"]), names[a["category_id"]])
               for s, d in data.items() for a in d["annotations"]}
    assert len(targets) == sum(len(d["annotations"]) for d in data.values())
    cv2.setNumThreads(1)
    rows = {"train": [], split: []}
    mat = root / "fashon_parsing_data.mat"
    with ZipFile(archive) as source, source.open(mat.name) as raw, mat.open("wb") as target:
        copyfileobj(raw, target)
    evaluation_split = split
    with h5py.File(mat) as f:
        def decode(ds):
            return "".join(map(chr, ds[:].flat))

        cats = [decode(f[r]) for r in f["all_category_name"][:].flat]
        colors = [decode(f[r]) for r in f["all_colors_name"][:].flat]
        validated = 0
        for ref in f["fashion_dataset"][:].flat:
            row = f[ref]
            name = decode(row["img_name"])
            if name not in samples:
                continue
            split, image_id = samples[name]
            seg = row["segmentation"][:].T.astype(int)
            category = row["category_label"][:].ravel().astype(int)[seg]
            color = row["color_label"][:].ravel().astype(int)[seg]
            for fragment, garment in CFPD_MASK_CORRECTIONS.get(name, {}).items():
                category[category == cats.index(fragment) + 1] = cats.index(garment) + 1
            with Image.open(root / split / name) as image:
                rgb = np.asarray(image.convert("RGB"))
            assert category.shape == rgb.shape[:2]
            parsed = predict(rgb) if split == evaluation_split else None
            for j, garment in enumerate(cats, 1):
                if garment not in GARMENTS:
                    continue
                mask = category == j
                y, x = np.where(mask)
                if not len(x):
                    continue
                votes = np.bincount(color[mask], minlength=len(colors) + 1)
                votes[:2] = 0
                k = votes.argmax()
                if not k:
                    continue
                part = GARMENTS[garment]
                label = f"{part}_{colors[k-1]}"
                box = (int(x.min()), int(y.min()), int(np.ptp(x)+1), int(np.ptp(y)+1))
                key = (split, image_id, box, label)
                if key not in targets:
                    continue
                targets.remove(key)
                x0, y0, w, h = box
                region = np.s_[y0:y0+h, x0:x0+w]
                crop = rgb[region]
                features = [lab_feature(crop.reshape(-1, 3))]
                iou = None
                if parsed is not None:
                    predicted = np.isin(parsed[region], parts[part][1])
                    truth = mask[region]
                    iou = float((truth & predicted).sum() / (truth | predicted).sum())
                    features.extend([lab_feature(crop[predicted]) if predicted.any() else None,
                                     lab_feature(crop[truth])])
                rows[split].append((name, part, label, features, iou))
            if split == evaluation_split:
                validated += 1
                if validated % 25 == 0:
                    print(f"Validated {validated} images", flush=True)
    if targets:
        raise RuntimeError(f"Failed to match {len(targets)} CFPD annotations")
    print("Garments per split:", {s: len(r) for s, r in rows.items()}, flush=True)
    models = {}
    for part in parts:
        examples = [r for r in rows["train"] if r[1] == part]
        models[part] = NearestCentroid().fit([r[3][0] for r in examples], [r[2] for r in examples])

    predictions = []
    for name, part, label, features, iou in rows[evaluation_split]:
        results = [models[part].predict([x])[0] if x is not None else "unknown" for x in features]
        predictions.append(dict(image=name, part=part, label=label, mask_iou=iou,
                                **dict(zip(methods, results))))
    with (output / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)

    report = {"protocol": {"split": evaluation_split, "model": model_name,
                           "test_images": validated,
                           "garment_roi": "ground-truth box shared by all variants",
                           "classifier": "one LAB nearest-centroid fit per garment part on training box pixels",
                           "empty_predicted_mask": "unknown, counted as incorrect",
                           "per_color_accuracy": "recall within the annotated color"},
              "scores": {}}
    for part, (title, _) in parts.items():
        examples = [r for r in predictions if r["part"] == part]
        truth = np.array([r["label"] for r in examples])
        labels, counts = np.unique(truth, return_counts=True)
        report["scores"][part] = {}
        ious = [r["mask_iou"] for r in examples]
        report["protocol"][f"{part}_mask_mean_iou"] = float(np.mean(ious))
        fig, axes = plt.subplots(1, 2, figsize=(14, max(5, len(labels)*.65 + 2)),
                                 sharey=True, layout="constrained")
        fig.suptitle(f"CFPD {evaluation_split} · {title} · {len(truth)} mẫu", weight="bold")
        for j, (method, color) in enumerate(zip(methods, ("#546e8c", "#008577", "#a76b37"))):
            guess = np.array([r[method] for r in examples])
            accuracy = [float(np.mean(guess[truth == label] == label)) for label in labels]
            f1 = f1_score(truth, guess, labels=labels, average=None, zero_division=0)
            report["scores"][part][method] = {
                "accuracy": float(np.mean(truth == guess)), "macro_f1": float(f1.mean()),
                "missing": int(np.sum(guess == "unknown")),
                "classes": {str(label): {"support": int(count), "accuracy": a, "f1": float(f)}
                            for label, count, a, f in zip(labels, counts, accuracy, f1)},
            }
            for ax, scores in zip(axes, (accuracy, f1)):
                bars = ax.barh(np.arange(len(labels)) + (j-1)*.24,
                               np.asarray(scores)*100, height=.22, label=method, color=color)
                ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
        for ax, metric in zip(axes, ("Accuracy theo màu (Recall)", "F1 theo màu")):
            ax.set(title=metric, xlabel="%", xlim=(0, 109), xticks=range(0, 101, 20))
            ax.grid(axis="x", alpha=.2)
            ax.set_axisbelow(True)
        axes[0].set(yticks=np.arange(len(labels)),
                    yticklabels=[f"{label.split('_', 1)[1]}  (n={count})"
                                 for label, count in zip(labels, counts)])
        axes[0].invert_yaxis()
        fig.legend(*axes[1].get_legend_handles_labels(), loc="outside lower center", ncols=3)
        for ext in ("png", "pdf"):
            fig.savefig(output / f"cfpd-{part}.{ext}", dpi=180)
        plt.show()
        plt.close(fig)
    (output / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    for part, scores in report["scores"].items():
        print(part, {m: (s["accuracy"], s["macro_f1"], s["missing"]) for m, s in scores.items()})


def run_segformer(archive, root, output):
    import torch
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

    model_id = "mattmdjaga/segformer_b2_clothes"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = SegformerForSemanticSegmentation.from_pretrained(model_id).to(device).eval()
    if [model.config.id2label[i] for i in (4, 5, 6)] != ["Upper-clothes", "Skirt", "Pants"]:
        raise ValueError("Unexpected SegFormer label mapping")

    @torch.inference_mode()
    def predict(image):
        inputs = processor(images=image, return_tensors="pt").to(device)
        return processor.post_process_semantic_segmentation(
            model(**inputs), target_sizes=[image.shape[:2]]
        )[0].cpu().numpy()

    run(archive, root, output, predict=predict, model_name="SegFormer",
        part_ids={"upper": [4], "lower": [5, 6]})
