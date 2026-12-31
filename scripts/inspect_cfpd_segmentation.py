"""Visualize one CFPD validation garment's annotated and predicted masks."""
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
os.sys.path.insert(0, str(ROOT / ".cache/color-cfpd/deps"))
import h5py
import torch
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation


def decode(dataset):
    return "".join(map(chr, dataset[:].flat))


def main():
    name = "69207.jpg"
    folder = ROOT / ".cache/color-cfpd"
    with h5py.File(folder / "fashon_parsing_data.mat") as source:
        categories = [decode(source[ref]) for ref in source["all_category_name"][:].flat]
        for ref in source["fashion_dataset"][:].flat:
            row = source[ref]
            if decode(row["img_name"]) != name:
                continue
            segments = row["segmentation"][:].T.astype(int)
            category = row["category_label"][:].ravel().astype(int)[segments]
            break
        else:
            raise ValueError("Image annotation not found")
    image = np.array(Image.open(folder / "coco-mask-audit/valid" / name).convert("RGB"))
    upper_ids = [categories.index(label) + 1 for label in ("T-shirt", "blazer", "blouse", "coat", "sweater")]
    # Select the annotated upper garment corresponding to the benchmark's box.
    annotations = json.loads((folder / "coco-mask-audit/valid/_annotations.coco.json").read_text())
    image_id = next(row["id"] for row in annotations["images"] if row["file_name"] == name)
    categories_coco = {row["id"]: row["name"] for row in annotations["categories"]}
    box = next(row["bbox"] for row in annotations["annotations"]
               if row["image_id"] == image_id and categories_coco[row["category_id"]] == "upper_white")
    x, y, w, h = map(int, box)
    region = np.s_[y:y+h, x:x+w]
    # Match the exact source garment box when layers overlap.
    def matches_box(idx):
        yy, xx = np.where(category == idx)
        return len(xx) and (xx.min(), yy.min(), np.ptp(xx)+1, np.ptp(yy)+1) == (x, y, w, h)
    matching = [idx for idx in upper_ids if matches_box(idx)]
    if len(matching) != 1:
        raise ValueError(f"Expected one source garment for {box}, found {matching}")
    truth = category[region] == matching[0]
    model_path = ROOT / ".cache/segformer-clothes"
    processor = AutoImageProcessor.from_pretrained(model_path, local_files_only=True)
    model = SegformerForSemanticSegmentation.from_pretrained(model_path, local_files_only=True).eval()
    torch.set_num_threads(4)
    with torch.inference_mode():
        logits = model(**processor(images=image, return_tensors="pt"))
        parsed = processor.post_process_semantic_segmentation(logits, target_sizes=[image.shape[:2]])[0].numpy()
    predicted = np.isin(parsed[region], [4])
    crop = image[region].copy()
    intersection = truth & predicted
    missed = truth & ~predicted
    extra = predicted & ~truth
    iou = intersection.sum() / (truth | predicted).sum()
    def overlay(mask, color):
        result = crop.copy()
        result[mask] = (result[mask] * .45 + np.array(color) * .55).astype(np.uint8)
        return result
    errors = crop.copy()
    for mask, color in [(intersection, (30, 200, 90)), (missed, (235, 55, 55)), (extra, (45, 100, 255))]:
        errors[mask] = (errors[mask] * .35 + np.array(color) * .65).astype(np.uint8)
    panels = [("Original crop", crop), ("Annotation", overlay(truth, (30, 200, 90))),
              ("SegFormer", overlay(predicted, (45, 100, 255))), ("Overlap / errors", errors)]
    canvas = Image.new("RGB", (4 * 260, 320), "#18212b")
    draw = ImageDraw.Draw(canvas)
    for i, (title, pixels) in enumerate(panels):
        panel = Image.fromarray(pixels)
        panel.thumbnail((250, 270))
        canvas.paste(panel, (i * 260 + (260-panel.width)//2, 35))
        draw.text((i*260+12, 10), title, fill="white")
    out = ROOT / "outputs/cfpd-segmentation-debug"
    out.mkdir(parents=True, exist_ok=True)
    canvas.save(out / "comparison.png")
    result = dict(image=name, part="upper", iou=float(iou), true_pixels=int(truth.sum()),
                  predicted_pixels=int(predicted.sum()), missed_pixels=int(missed.sum()),
                  extra_pixels=int(extra.sum()), box=box)
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
