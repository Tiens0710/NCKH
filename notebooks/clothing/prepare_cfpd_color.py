"""Convert original CFPD superpixel annotations to garment-color COCO boxes."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
import random
from collections import Counter
from shutil import copyfileobj
from zipfile import ZipFile

import h5py
import numpy as np
from PIL import Image


GARMENTS = {
    **dict.fromkeys(("T-shirt", "blazer", "blouse", "coat", "sweater"), "upper"),
    **dict.fromkeys(("jeans", "legging", "pants", "shorts", "skirt"), "lower"),
}

# Visually reviewed source annotation: one white blouse was split between
# blouse and coat masks in this image. Treat the fragments as one garment.
CFPD_MASK_CORRECTIONS = {"159852.jpg": {"coat": "blouse"}}


def convert(archive, destination, *, apply_mask_corrections=True):
    with ZipFile(archive) as source:
        destination.mkdir(parents=True)
        mat_path = destination / "fashon_parsing_data.mat"
        with source.open(mat_path.name) as data, mat_path.open("wb") as out:
            copyfileobj(data, out)
        records = []
        seen = set()
        with h5py.File(mat_path) as labels:
            categories = ["".join(map(chr, labels[ref][:].flat))
                          for ref in labels["all_category_name"][:].flat]
            colors = ["".join(map(chr, labels[ref][:].flat))
                      for ref in labels["all_colors_name"][:].flat]
            for ref in labels["fashion_dataset"][:].flat:
                row = labels[ref]
                name = "".join(map(chr, row["img_name"][:].flat))
                pixels = source.read(f"image/{name}")
                with Image.open(BytesIO(pixels)) as image:
                    width, height = image.size
                segments = row["segmentation"][:].T.astype(np.int32)
                category_lookup = row["category_label"][:].ravel().astype(np.int32)
                color_lookup = row["color_label"][:].ravel().astype(np.int32)
                if (segments.shape != (height, width) or segments.min() < 0
                        or segments.max() >= min(len(category_lookup), len(color_lookup))):
                    raise ValueError(f"Invalid superpixel map for {name}")
                category_map = category_lookup[segments]
                color_map = color_lookup[segments]
                if apply_mask_corrections and name in CFPD_MASK_CORRECTIONS:
                    for fragment, garment in CFPD_MASK_CORRECTIONS[name].items():
                        fragment_id = categories.index(fragment) + 1
                        garment_id = categories.index(garment) + 1
                        category_map[category_map == fragment_id] = garment_id
                    print(f"CFPD | corrected source mask | {name}", flush=True)
                boxes = []
                for index, category in enumerate(categories, 1):
                    if category not in GARMENTS:
                        continue
                    y, x = np.where(category_map == index)
                    if not x.size:
                        continue
                    votes = np.bincount(color_map[y, x], minlength=len(colors) + 1)
                    votes[:2] = 0  # Unassigned and background.
                    color = int(votes.argmax())
                    if votes[color] * 2 <= x.size:
                        break  # This garment has no majority color.
                    boxes.append((f"{GARMENTS[category]}_{colors[color - 1]}",
                                  [int(x.min()), int(y.min()), int(x.max() - x.min() + 1),
                                   int(y.max() - y.min() + 1)]))
                else:
                    digest = hashlib.sha256(pixels).hexdigest()
                    if boxes and digest not in seen:
                        seen.add(digest)
                        records.append((name, width, height, boxes))
        mat_path.unlink()
        random.Random(42).shuffle(records)
        n = len(records)
        splits = {"train": records[:n * 8 // 10], "valid": records[n * 8 // 10:n * 9 // 10],
                  "test": records[n * 9 // 10:]}
        counts = {split: Counter(label for _, _, _, boxes in values for label, _ in boxes)
                  for split, values in splits.items()}
        names = sorted(label for label, count in counts["train"].items()
                       if count >= 15 and counts["valid"][label] >= 3)
        if not all(any(name.startswith(prefix) for name in names) for prefix in ("upper_", "lower_")):
            raise ValueError(f"Insufficient garment-color coverage: {counts}")
        ids = {name: i for i, name in enumerate(names, 1)}
        for split, values in splits.items():
            folder = destination / split
            folder.mkdir()
            images, annotations = [], []
            for name, width, height, boxes in values:
                if any(label not in ids for label, _ in boxes):
                    continue  # Avoid training with unannotated target garments.
                image_id = len(images) + 1
                (folder / name).write_bytes(source.read(f"image/{name}"))
                images.append(dict(id=image_id, file_name=name, width=width, height=height))
                for label, box in boxes:
                    annotations.append(dict(id=len(annotations) + 1, image_id=image_id,
                                            category_id=ids[label], bbox=box,
                                            area=box[2] * box[3], iscrowd=0))
            categories = [dict(id=idx, name=name) for name, idx in ids.items()]
            coverage = Counter(a["category_id"] for a in annotations)
            print(f"CFPD | {split} | {len(images)} images | "
                  f"{dict((name, coverage[idx]) for name, idx in ids.items())}", flush=True)
            (folder / "_annotations.coco.json").write_text(json.dumps(dict(
                images=images, annotations=annotations, categories=categories,
            )), encoding="utf-8")
