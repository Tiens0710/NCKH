"""Convert official LV-MHP v1 instance masks to COCO boxes."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import hashlib
from io import BytesIO
import json
from pathlib import Path
import random
import re
from zipfile import ZipFile

import numpy as np
from PIL import Image

if __package__:
    from .rfdetr_joint_replay import ANNOTATIONS, CLASSES, read_split
else:
    from rfdetr_joint_replay import ANNOTATIONS, CLASSES, read_split

PREFIX = "LV-MHP-v1/"
MASK_NAME = re.compile(r"(\d+)_(\d+)_(\d+)\.png")
PARTS = {2: (11,), 3: (4,), 4: (5, 6)}


def instance_boxes(mask):
    if mask.ndim != 2 or np.any((mask < 0) | (mask > 18)):
        raise ValueError("Expected one-channel LV-MHP v1 labels from 0 to 18")
    # Accessories have their own masks and should not widen the person box.
    regions = {1: (mask > 0) & ~np.isin(mask, (16, 17))}
    regions.update({category: np.isin(mask, labels) for category, labels in PARTS.items()})
    for category, region in regions.items():
        y, x = np.nonzero(region)
        if x.size:
            yield category, [int(x.min()), int(y.min()), int(x.max() - x.min() + 1),
                             int(y.max() - y.min() + 1)]


@contextmanager
def open_source(path):
    if path.is_dir():
        class ExtractedDataset:
            def read(self, name):
                return (path / name).read_bytes()

            def namelist(self):
                return [file.relative_to(path).as_posix()
                        for file in (path / PREFIX / "annotations").glob("*.png")]

        yield ExtractedDataset()
    else:
        with ZipFile(path) as archive:
            yield archive


def convert(archive_path, output):
    with open_source(archive_path) as archive:
        trainval = archive.read(PREFIX + "train_list.txt").decode().split()
        test = archive.read(PREFIX + "test_list.txt").decode().split()
        roster = trainval + test
        if (len(roster) != len(set(roster)) or len(trainval) != 4000 or len(test) != 980
                or any(not re.fullmatch(r"\d+\.jpg", name) for name in roster)):
            raise ValueError("Unexpected official LV-MHP v1 split lists")
        # Keep the official test roster and exclude its exact duplicates from train/valid.
        def digest(name):
            return hashlib.sha256(archive.read(PREFIX + "images/" + name)).digest()

        seen_images = {digest(name) for name in test}
        unique_trainval = []
        for name in trainval:
            key = digest(name)
            if key not in seen_images:
                unique_trainval.append(name)
                seen_images.add(key)
        print(f"DEDUPLICATE | excluded {len(trainval) - len(unique_trainval)} train/valid images", flush=True)
        trainval = unique_trainval
        random.Random(42).shuffle(trainval)
        by_image = defaultdict(dict)
        declared_counts = {}
        for path in archive.namelist():
            if path.startswith(PREFIX + "annotations/"):
                match = MASK_NAME.fullmatch(Path(path).name)
                if match:
                    stem, count, index = match.groups()
                    if index in by_image[stem] or declared_counts.setdefault(stem, count) != count:
                        raise ValueError(f"Conflicting person mask {path}")
                    by_image[stem][index] = path

        output.mkdir(parents=True, exist_ok=False)
        seen = {}
        for split, names in (("train", trainval[1000:]), ("valid", trainval[:1000]), ("test", test)):
            folder = output / split
            folder.mkdir()
            images, annotations = [], []
            counts = Counter()
            rejected = []
            for image_id, name in enumerate(names, start=1):
                data = archive.read(PREFIX + "images/" + name)
                try:
                    with Image.open(BytesIO(data)) as image:
                        image.load()
                        width, height = image.size
                except OSError as exc:
                    rejected.append({"file_name": name, "reason": str(exc)})
                    print(f"SKIP CORRUPT IMAGE | {split} | {name} | {exc}", flush=True)
                    continue
                stem = Path(name).stem
                masks = by_image[stem]
                if not masks or len(masks) != int(declared_counts[stem]):
                    raise ValueError(f"Missing person masks for {name}")
                for path in masks.values():
                    with Image.open(BytesIO(archive.read(path))) as mask:
                        if mask.size != (width, height):
                            raise ValueError(f"Image and mask dimensions differ for {path}")
                        boxes = list(instance_boxes(np.asarray(mask)))
                    if not boxes or boxes[0][0] != 1:
                        raise ValueError(f"Empty person mask {path}")
                    for category, bbox in boxes:
                        annotations.append(dict(id=len(annotations) + 1, image_id=image_id,
                                                category_id=category, bbox=bbox, iscrowd=0,
                                                area=bbox[2] * bbox[3]))
                        counts[category] += 1
                (folder / name).write_bytes(data)
                images.append(dict(id=image_id, file_name=name, width=width, height=height,
                                   domain="new", group_id=f"lv-mhp-v1-{stem}", labels_reviewed=True))
                if image_id % 500 == 0:
                    print(f"CONVERT | {split} | {image_id}/{len(names)}", flush=True)
            dataset = dict(images=images, annotations=annotations,
                           categories=[dict(id=key, name=value) for key, value in CLASSES.items()])
            (folder / ANNOTATIONS).write_text(json.dumps(dataset), encoding="utf-8")
            (folder / "rejected-images.json").write_text(json.dumps(rejected, indent=2), encoding="utf-8")
            read_split(output, split, seen)
            print(f"CONVERTED | {split} | {dict(counts)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.archive, args.output)
