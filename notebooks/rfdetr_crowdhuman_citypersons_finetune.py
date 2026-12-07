"""Prepare CrowdHuman + CityPersons and fine-tune RF-DETR on one person class.

Designed for Kaggle. Add CrowdHuman, official CityPersons MAT annotations, and
the matching Cityscapes leftImg8bit train/val images as notebook inputs. It
starts from RF-DETR's standard pretrained weights, not the previous weak-crop
experiment.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path


# Kaggle input roots are read-only. Set these to the exact mounted dataset
# folders if auto-discovery does not find your Kaggle dataset slugs.
INPUT_ROOT = Path(os.environ.get("KAGGLE_INPUT_ROOT", "/kaggle/input"))
CROWDHUMAN_ROOT = Path(os.environ.get(
    "CROWDHUMAN_ROOT", str(INPUT_ROOT / "crowdhuman")
))
CITYPERSONS_ROOT = Path(os.environ.get(
    "CITYPERSONS_ROOT", str(INPUT_ROOT / "city-persons-annotations")
))
CITYSCAPES_LEFTIMG_ROOT = Path(
    os.environ.get(
        "CITYSCAPES_LEFTIMG_ROOT", str(INPUT_ROOT / "citypersons-trainvaltest")
    )
)
CITYPERSONS_FORMAT = os.environ.get("CITYPERSONS_FORMAT", "mat").strip().lower()
OUTPUT_ROOT = Path(os.environ.get("KAGGLE_OUTPUT_ROOT", "/kaggle/working"))
RUN_ID = os.environ.get("RFDETR_RUN_ID") or (
    time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
)
PREPARED_DATASET_DIR = OUTPUT_ROOT / f"rfdetr-crowdhuman-citypersons-coco-{RUN_ID}"
TRAIN_OUTPUT_DIR = OUTPUT_ROOT / f"rfdetr-crowdhuman-citypersons-train-{RUN_ID}"

RUN_TRAIN = True  # Run All prepares, audits, previews, then fine-tunes automatically.
EPOCHS = 5
SEED = 42
INCLUDE_CITYPERSONS_RIDERS_AS_PERSON = True
COPY_IMAGES_IF_SYMLINK_UNAVAILABLE = os.environ.get(
    "RFDETR_COPY_IMAGES", "0"
).strip().lower() in {"1", "true", "yes"}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
COCO_CATEGORY = {"id": 1, "name": "person", "supercategory": "person"}


def _find_unique(root: Path, filename: str) -> Path:
    matches = sorted(p for p in root.rglob(filename) if p.is_file())
    if not matches:
        raise FileNotFoundError(f"Could not find {filename!r} under {root}")
    if len(matches) > 1:
        # Allow duplicate mounted files only when the user points at one exact
        # dataset root. Ambiguity must not silently select the wrong split.
        raise RuntimeError(
            f"Found multiple {filename!r} files under {root}:\n"
            + "\n".join(str(p) for p in matches[:10])
            + "\nSet the corresponding *_ROOT variable to one dataset folder."
        )
    return matches[0]


def _index_input_tree(root: Path) -> tuple[dict[str, list[Path]], list[Path]]:
    """Find required annotation files and Cityscapes root in one directory walk."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Kaggle input root does not exist: {root}")
    wanted = {
        "annotation_train.odgt", "annotation_val.odgt",
        "anno_train.mat", "anno_val.mat",
    }
    found = {name: [] for name in wanted}
    left_roots: list[Path] = [root] if root.name.lower() == "leftimg8bit" else []
    visited = 0
    for current, directories, files in os.walk(root):
        directories[:] = [name for name in directories if not name.startswith(".")]
        visited += 1
        if visited % 2000 == 0:
            print(f"Searching Kaggle inputs: visited {visited} folders", flush=True)
        current_path = Path(current)
        if "leftImg8bit" in directories:
            left_roots.append(current_path / "leftImg8bit")
        for filename in files:
            normalized = filename.lower()
            if normalized in found:
                found[normalized].append(current_path / filename)
    return found, left_roots


def _one_match(found: dict[str, list[Path]], filename: str) -> Path:
    matches = found.get(filename.lower(), [])
    if not matches:
        raise FileNotFoundError(
            f"Could not find {filename!r} under the configured Kaggle input roots. "
            "Attach the matching dataset or set its *_ROOT variable correctly."
        )
    if len(matches) > 1:
        raise RuntimeError(
            f"Found multiple {filename!r} files:\n"
            + "\n".join(str(path) for path in matches[:10])
            + "\nSet the corresponding *_ROOT variable to one exact dataset folder."
        )
    return matches[0]


def _image_index(root: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    duplicates: set[str] = set()
    scanned = 0
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        scanned += 1
        if scanned % 5000 == 0:
            print(f"Scanning image index under {root}: {scanned} files", flush=True)
        key = path.stem
        if key in index and index[key] != path:
            duplicates.add(key)
        else:
            index[key] = path
    for key in duplicates:
        index.pop(key, None)
    return index


def _image_for_id(index: dict[str, Path], identifier: str, source: str) -> Path:
    key = Path(identifier).stem
    path = index.get(key)
    if path is None:
        raise FileNotFoundError(
            f"{source}: image {identifier!r} not found (or basename is ambiguous)."
        )
    return path


def _clip_xywh(box, width: int, height: int):
    if box is None or len(box) < 4:
        return None
    x, y, w, h = (float(v) for v in box[:4])
    if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
        return None
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(width), x + w), min(float(height), y + h)
    if x2 <= x1 or y2 <= y1:
        return None
    return [round(x1, 3), round(y1, 3), round(x2 - x1, 3), round(y2 - y1, 3)]


def _size(image_path: Path) -> tuple[int, int]:
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Pillow is required to read image dimensions.") from exc
    with Image.open(image_path) as image:
        return image.size


def _link_image(source_path: Path, split_dir: Path, prefix: str, ordinal: int) -> str:
    suffix = source_path.suffix.lower()
    name = f"{prefix}_{ordinal:07d}{suffix}"
    destination = split_dir / name
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Output image already exists: {destination}")
    try:
        destination.symlink_to(source_path.resolve())
    except OSError as exc:
        if not COPY_IMAGES_IF_SYMLINK_UNAVAILABLE:
            raise RuntimeError(
                f"Could not link source image {source_path} into {destination}. "
                "To avoid silently copying the entire dataset, copying is disabled. "
                "On Kaggle/Linux symlinks should work; otherwise set "
                "RFDETR_COPY_IMAGES=1 only if /kaggle/working has enough free space."
            ) from exc
        print(f"Symlink unavailable; copying {source_path.name}", flush=True)
        shutil.copy2(source_path, destination)
    return name


def _new_coco(description: str) -> dict:
    return {
        "info": {"description": description, "version": "1.0"},
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": [dict(COCO_CATEGORY)],
    }


def _add_image(coco: dict, source_path: Path, split_dir: Path, prefix: str,
               ordinal: int, source_name: str, source_id: str) -> int:
    width, height = _size(source_path)
    image_id = len(coco["images"]) + 1
    filename = _link_image(source_path, split_dir, prefix, ordinal)
    coco["images"].append({
        "id": image_id,
        "file_name": filename,
        "width": int(width),
        "height": int(height),
        "source": source_name,
        "source_image_id": source_id,
    })
    return image_id


def _add_box(coco: dict, image_id: int, box, width: int, height: int,
             iscrowd: int = 0) -> bool:
    clipped = _clip_xywh(box, width, height)
    if clipped is None:
        return False
    x, y, w, h = clipped
    coco["annotations"].append({
        "id": len(coco["annotations"]) + 1,
        "image_id": image_id,
        "category_id": COCO_CATEGORY["id"],
        "bbox": clipped,
        "area": round(w * h, 3),
        "iscrowd": int(bool(iscrowd)),
        "segmentation": [],
    })
    return True


def _read_odgt(path: Path):
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid ODGT JSON at {path}:{line_number}") from exc
            if not row.get("ID") or not isinstance(row.get("gtboxes"), list):
                raise ValueError(f"Malformed CrowdHuman record at {path}:{line_number}")
            yield row


def _citypersons_field(obj, field: str):
    """Find a named MATLAB struct field through scipy's nested cell wrappers."""
    if isinstance(obj, dict):
        if field in obj:
            return obj[field]
        for value in obj.values():
            found = _citypersons_field(value, field)
            if found is not None:
                return found
        return None
    names = getattr(obj, "_fieldnames", None)
    if names and field in names:
        return getattr(obj, field)
    dtype_names = getattr(getattr(obj, "dtype", None), "names", None)
    if dtype_names:
        if field in dtype_names:
            return obj[field]
        for name in dtype_names:
            found = _citypersons_field(obj[name], field)
            if found is not None:
                return found
        return None
    # scipy may expose MATLAB cell arrays as object arrays. Do not recurse into
    # numeric annotation matrices, which have no named fields.
    if getattr(obj, "dtype", None) is not None and obj.dtype == object:
        for value in obj.flat:
            found = _citypersons_field(value, field)
            if found is not None:
                return found
    return None


def _matlab_string(value) -> str:
    import numpy as np

    while isinstance(value, np.ndarray) and value.size == 1:
        value = value.item()
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").strip()
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, np.ndarray) and value.dtype.kind in {"U", "S"}:
        flat = value.reshape(-1).tolist()
        if flat and all(len(str(part)) <= 1 for part in flat):
            return "".join(str(part) for part in flat).strip()
        return str(flat[0]).strip() if flat else ""
    return str(value).strip()


def _citypersons_cell_fallback(record):
    """Decode CityPersons cell-style records used by some SciPy MAT versions."""
    import numpy as np

    texts: list[str] = []
    matrices = []
    vectors = []

    def visit(value):
        if isinstance(value, bytes):
            text = value.decode("utf-8", errors="replace").strip()
            if text:
                texts.append(text)
            return
        if isinstance(value, str):
            if value.strip():
                texts.append(value.strip())
            return
        field_names = getattr(value, "_fieldnames", None)
        if field_names:
            for field_name in field_names:
                visit(getattr(value, field_name))
            return
        names = getattr(getattr(value, "dtype", None), "names", None)
        if names:
            for name in names:
                visit(value[name])
            return
        if isinstance(value, dict):
            for child in value.values():
                visit(child)
            return
        if isinstance(value, np.ndarray):
            if value.dtype.kind in {"U", "S"}:
                text = _matlab_string(value)
                if text:
                    texts.append(text)
            elif value.dtype.kind in {"i", "u", "f"}:
                if value.ndim == 2 and value.shape[1] >= 5:
                    matrices.append(np.asarray(value, dtype=float))
                elif value.ndim == 1 and value.size >= 5:
                    vectors.append(np.asarray(value, dtype=float))
            elif value.dtype == object:
                for child in value.flat:
                    visit(child)
            return
        if isinstance(value, (list, tuple)):
            for child in value:
                visit(child)

    visit(record)
    image_candidates = [text for text in texts
                        if "_leftImg8bit" in text or Path(text).suffix.lower() in IMAGE_EXTENSIONS]
    if not image_candidates:
        raise ValueError("Could not locate im_name in a cell-style CityPersons MAT record.")
    image_name = Path(image_candidates[0]).name
    city_name = next((text for text in texts if text != image_candidates[0]
                      and "/" not in text and "\\" not in text), "")
    if matrices:
        boxes = max(matrices, key=lambda item: (item.shape[1] >= 10, item.shape[0], item.shape[1]))
    elif vectors:
        columns = max(set(len(row) for row in vectors), key=lambda size: (size >= 10, size))
        rows = [row for row in vectors if len(row) == columns]
        boxes = np.stack(rows, axis=0)
    else:
        raise ValueError("Could not locate the bbs matrix in a cell-style CityPersons MAT record.")
    if boxes.ndim == 1:
        boxes = boxes.reshape(1, -1)
    return city_name, image_name, boxes


def _read_citypersons_mat(path: Path):
    try:
        import numpy as np
        from scipy.io import loadmat
    except ImportError as exc:
        raise RuntimeError("SciPy and NumPy are required for CityPersons .mat annotations.") from exc
    raw = loadmat(path, squeeze_me=True, struct_as_record=False)
    candidates = [name for name in raw if name.startswith("anno_")]
    if not candidates:
        raise ValueError(f"No anno_* variable found in {path}; inspect this MAT file first.")
    variable = raw.get("anno_train_aligned")
    if variable is None:
        variable = raw.get("anno_val_aligned")
    if variable is None:
        variable = raw[candidates[0]]
    records = np.asarray(variable, dtype=object).reshape(-1)
    for record in records:
        city = _citypersons_field(record, "city_name")
        name = _citypersons_field(record, "im_name")
        boxes = _citypersons_field(record, "bbs")
        if city is None or name is None or boxes is None:
            city_name, image_name, matrix = _citypersons_cell_fallback(record)
        else:
            city_name = _matlab_string(city)
            image_name = _matlab_string(name)
            matrix = np.asarray(boxes, dtype=float)
        if matrix.size == 0:
            matrix = np.empty((0, 10), dtype=float)
        elif matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        if matrix.ndim != 2 or matrix.shape[1] < 5:
            raise ValueError(f"Unexpected CityPersons bbs shape {matrix.shape} in {path}.")
        yield city_name, image_name, matrix


def _discover_citypersons_yolo(root: Path):
    """Find an Ultralytics-style CityPersons export with labeled train/val splits."""
    root = Path(root)
    if not root.is_dir():
        return None
    candidates = []
    for current, directories, _files in os.walk(root):
        directory_names = {name.lower(): name for name in directories}
        if "images" in directory_names and "labels" in directory_names:
            base = Path(current)
            images = base / directory_names["images"]
            labels = base / directory_names["labels"]
            split_dirs = {}
            for split in ("train", "val"):
                image_split = next((p for p in images.iterdir()
                                    if p.is_dir() and p.name.lower() == split), None)
                label_split = next((p for p in labels.iterdir()
                                    if p.is_dir() and p.name.lower() == split), None)
                if image_split is not None and label_split is not None:
                    split_dirs[split] = (image_split, label_split)
            if len(split_dirs) == 2:
                candidates.append({"base": base, "splits": split_dirs})
    if not candidates:
        return None
    if len(candidates) > 1:
        raise RuntimeError(
            "Found multiple CityPersons YOLO layouts under " + str(root) + ":\n"
            + "\n".join(str(item["base"]) for item in candidates[:10])
            + "\nSet CITYPERSONS_ROOT to the exact dataset folder."
        )
    return candidates[0]


def _read_yolo_person_labels(path: Path, width: int, height: int):
    """Read normalized YOLO xywh labels; this export must contain only person (class 0)."""
    if not path.is_file():
        # YOLO exports commonly omit empty label files for background images.
        return []
    boxes = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 5:
                raise ValueError(f"Malformed YOLO label at {path}:{line_number}")
            try:
                class_id = int(fields[0])
                cx, cy, box_w, box_h = (float(value) for value in fields[1:])
            except ValueError as exc:
                raise ValueError(f"Non-numeric YOLO label at {path}:{line_number}") from exc
            if class_id != 0:
                raise ValueError(
                    f"Expected only class 0=person, got class {class_id} at {path}:{line_number}"
                )
            if not all(math.isfinite(value) for value in (cx, cy, box_w, box_h)):
                raise ValueError(f"Non-finite YOLO label at {path}:{line_number}")
            if box_w <= 0 or box_h <= 0:
                continue
            boxes.append([
                (cx - box_w / 2) * width,
                (cy - box_h / 2) * height,
                box_w * width,
                box_h * height,
            ])
    return boxes


def _discover_inputs():
    if CITYPERSONS_FORMAT not in {"auto", "yolo", "mat"}:
        raise ValueError("CITYPERSONS_FORMAT must be auto, yolo, or mat.")
    crowd_found, _ = _index_input_tree(CROWDHUMAN_ROOT)
    crowd_train_ann = _one_match(crowd_found, "annotation_train.odgt")
    crowd_valid_ann = _one_match(crowd_found, "annotation_val.odgt")
    crowd_common = Path(os.path.commonpath((
        str(crowd_train_ann.resolve()), str(crowd_valid_ann.resolve())
    )))
    if crowd_common.is_file():
        crowd_common = crowd_common.parent
    if crowd_common.name.lower() in {"annotation", "annotations", "ann"}:
        crowd_common = crowd_common.parent
    if crowd_common == Path(INPUT_ROOT).resolve() or crowd_common == Path("/kaggle/input").resolve():
        raise RuntimeError(
            "CrowdHuman annotations were found in separate top-level mounts, so an "
            "image scan would cover every Kaggle input. Set CROWDHUMAN_ROOT to the "
            "specific folder containing CrowdHuman annotations and images."
        )
    yolo_layout = None
    if CITYPERSONS_FORMAT != "mat":
        yolo_layout = _discover_citypersons_yolo(CITYPERSONS_ROOT)
    if yolo_layout is not None:
        city_data = {"format": "yolo", "layout": yolo_layout}
    elif CITYPERSONS_FORMAT == "yolo":
        raise FileNotFoundError(
            f"Could not find CityPersons YOLO images/labels train+val under {CITYPERSONS_ROOT}."
        )
    else:
        city_found, city_left_roots = _index_input_tree(CITYPERSONS_ROOT)
        if Path(CITYSCAPES_LEFTIMG_ROOT).resolve() != Path(CITYPERSONS_ROOT).resolve():
            _unused, extra_left_roots = _index_input_tree(CITYSCAPES_LEFTIMG_ROOT)
            city_left_roots.extend(extra_left_roots)
        city_train_ann = _one_match(city_found, "anno_train.mat")
        city_valid_ann = _one_match(city_found, "anno_val.mat")
        if len(city_left_roots) != 1:
            raise RuntimeError(
                "Expected exactly one Cityscapes leftImg8bit directory; "
                f"found {len(city_left_roots)}. Set CITYSCAPES_LEFTIMG_ROOT correctly."
            )
        city_data = {
            "format": "mat", "train_annotation": city_train_ann,
            "valid_annotation": city_valid_ann, "left_root": city_left_roots[0],
        }
    return {
        "crowd_train_annotation": crowd_train_ann,
        "crowd_valid_annotation": crowd_valid_ann,
        "crowd_image_root": crowd_common,
        "city": city_data,
    }


def prepare_combined_dataset(output_dir: Path = PREPARED_DATASET_DIR) -> dict:
    """Convert CrowdHuman ODGT and CityPersons YOLO/MAT into one-class COCO."""
    output_dir = Path(output_dir).resolve()
    inputs = _discover_inputs()
    crowd_train_ann = inputs["crowd_train_annotation"]
    crowd_valid_ann = inputs["crowd_valid_annotation"]
    crowd_image_root = inputs["crowd_image_root"]
    city_data = inputs["city"]
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing prepared data: {output_dir}. "
            "Change PREPARED_DATASET_DIR to a new folder."
        )
    output_dir.mkdir(parents=True)
    for split in ("train", "valid"):
        (output_dir / split).mkdir()
    datasets = {"train": _new_coco("CrowdHuman train + CityPersons train"),
                "valid": _new_coco("CrowdHuman val + CityPersons val")}
    counts = {split: {"crowdhuman_images": 0, "crowdhuman_boxes": 0,
                      "citypersons_images": 0, "citypersons_boxes": 0,
                      "ignored_regions": 0} for split in datasets}

    print("Indexing CrowdHuman images under:", crowd_image_root, flush=True)
    crowd_index = _image_index(crowd_image_root)
    for split, annotation_path in (("train", crowd_train_ann), ("valid", crowd_valid_ann)):
        coco = datasets[split]
        for row in _read_odgt(annotation_path):
            source_path = _image_for_id(crowd_index, row["ID"], f"CrowdHuman {split}")
            image_id = _add_image(coco, source_path, output_dir / split, "crowdhuman", 
                                  len(coco["images"]), "crowdhuman", row["ID"])
            width, height = coco["images"][-1]["width"], coco["images"][-1]["height"]
            counts[split]["crowdhuman_images"] += 1
            for item in row["gtboxes"]:
                full_box = item.get("fbox")
                if full_box is None:
                    raise ValueError(f"CrowdHuman {row['ID']} has a box without fbox.")
                extra = item.get("extra") or {}
                ignored = item.get("tag") != "person" or bool(extra.get("ignore", 0))
                if _add_box(coco, image_id, full_box, width, height, iscrowd=ignored):
                    if ignored:
                        counts[split]["ignored_regions"] += 1
                    else:
                        counts[split]["crowdhuman_boxes"] += 1

    if city_data["format"] == "yolo":
        print("Reading CityPersons YOLO images and labels under:", city_data["layout"]["base"], flush=True)
        for source_split, output_split in (("train", "train"), ("val", "valid")):
            coco = datasets[output_split]
            image_dir, label_dir = city_data["layout"]["splits"][source_split]
            image_paths = sorted(
                path for path in image_dir.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
            if not image_paths:
                raise ValueError(f"CityPersons YOLO {source_split} images folder is empty: {image_dir}")
            for image_path in image_paths:
                rel_path = image_path.relative_to(image_dir)
                label_path = (label_dir / rel_path).with_suffix(".txt")
                image_id = _add_image(
                    coco, image_path, output_dir / output_split, "citypersons",
                    len(coco["images"]), "citypersons_yolo",
                    f"{source_split}/{rel_path.as_posix()}",
                )
                width, height = coco["images"][-1]["width"], coco["images"][-1]["height"]
                counts[output_split]["citypersons_images"] += 1
                for box in _read_yolo_person_labels(label_path, width, height):
                    if _add_box(coco, image_id, box, width, height):
                        counts[output_split]["citypersons_boxes"] += 1
    else:
        left_root = city_data["left_root"]
        print("Indexing Cityscapes images under:", left_root, flush=True)
        city_index = _image_index(left_root)
        for split, annotation_path in (
            ("train", city_data["train_annotation"]),
            ("valid", city_data["valid_annotation"]),
        ):
            coco = datasets[split]
            for city_name, image_name, matrix in _read_citypersons_mat(annotation_path):
                image_path = left_root / ("val" if split == "valid" else split) / city_name / image_name
                if not image_path.is_file():
                    image_path = _image_for_id(city_index, image_name, f"CityPersons {split}")
                image_id = _add_image(coco, image_path, output_dir / split, "citypersons",
                                      len(coco["images"]), "citypersons", image_name)
                width, height = coco["images"][-1]["width"], coco["images"][-1]["height"]
                counts[split]["citypersons_images"] += 1
                for row in matrix:
                    class_id = int(row[0])
                    # Official labels: 0=ignore, 1=pedestrian, 2=rider,
                    # 3=sitting person, 4=unusual posture, 5=group.
                    if class_id in (1, 2, 3, 4):
                        if class_id == 2 and not INCLUDE_CITYPERSONS_RIDERS_AS_PERSON:
                            continue
                        box = row[1:5]
                        crowd = 0
                    elif class_id in (0, 5):
                        box = row[1:5]
                        crowd = 1
                    else:
                        continue
                    if _add_box(coco, image_id, box, width, height, iscrowd=crowd):
                        if crowd:
                            counts[split]["ignored_regions"] += 1
                        else:
                            counts[split]["citypersons_boxes"] += 1

    summary = {}
    for split, coco in datasets.items():
        if not coco["images"] or not coco["annotations"]:
            raise ValueError(f"Converted {split} is empty; refusing to train.")
        annotation_path = output_dir / split / "_annotations.coco.json"
        annotation_path.write_text(
            json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        summary[split] = {
            "images": len(coco["images"]),
            "person_boxes": sum(not a["iscrowd"] for a in coco["annotations"]),
            "ignored_regions": sum(bool(a["iscrowd"]) for a in coco["annotations"]),
            **counts[split],
        }
    if city_data["format"] == "yolo":
        city_train_source = city_data["layout"]["splits"]["train"][0]
        city_valid_source = city_data["layout"]["splits"]["val"][0]
        city_image_source = city_data["layout"]["base"] / "images"
    else:
        city_train_source = city_data["train_annotation"]
        city_valid_source = city_data["valid_annotation"]
        city_image_source = city_data["left_root"]
    manifest = {
        "status": "prepared",
        "format": "COCO",
        "classes": ["person"],
        "sources": {
            "crowdhuman_train": str(crowd_train_ann),
            "crowdhuman_valid": str(crowd_valid_ann),
            "citypersons_format": city_data["format"],
            "citypersons_train": str(city_train_source),
            "citypersons_valid": str(city_valid_source),
            "citypersons_images": str(city_image_source),
        },
        "splits": summary,
        "note": "Official train/val partitions kept separate; no official test split is used for training.",
    }
    (output_dir / "dataset-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Prepared COCO dataset:", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("Manifest:", output_dir / "dataset-manifest.json", flush=True)
    return manifest


def audit_prepared_dataset(dataset_dir: Path = PREPARED_DATASET_DIR) -> dict:
    """Check COCO structure, image paths, boxes, and split leakage without hashing pixels."""
    dataset_dir = Path(dataset_dir).resolve()
    summary = {}
    split_identities: dict[str, set[tuple[str, str]]] = {"train": set(), "valid": set()}
    split_paths: dict[str, set[Path]] = {"train": set(), "valid": set()}
    for split in ("train", "valid"):
        folder = dataset_dir / split
        payload = json.loads((folder / "_annotations.coco.json").read_text(encoding="utf-8"))
        if payload.get("categories") != [COCO_CATEGORY]:
            raise ValueError(f"{split}: expected exactly one person category.")
        images = {int(image["id"]): image for image in payload.get("images", [])}
        if len(images) != len(payload.get("images", [])) or not images:
            raise ValueError(f"{split}: empty images or duplicate image IDs.")
        if not payload.get("annotations"):
            raise ValueError(f"{split}: no annotations.")
        for image in images.values():
            relative = Path(image["file_name"])
            if relative.is_absolute() or len(relative.parts) != 1 or ".." in relative.parts:
                raise ValueError(f"{split}: missing/unsafe image path {image['file_name']!r}.")
            linked_path = folder / relative
            if not linked_path.is_file():
                raise ValueError(f"{split}: missing/unsafe image path {image['file_name']!r}.")
            if int(image.get("width", 0)) <= 0 or int(image.get("height", 0)) <= 0:
                raise ValueError(f"{split}: invalid image dimensions for {image['file_name']!r}.")
            source = str(image.get("source", ""))
            source_image_id = str(image.get("source_image_id", ""))
            if source and source_image_id:
                split_identities[split].add((source, source_image_id))
            split_paths[split].add(linked_path.resolve())
        for ann in payload["annotations"]:
            if int(ann["image_id"]) not in images or int(ann["category_id"]) != 1:
                raise ValueError(f"{split}: orphan image or invalid class ID.")
            x, y, w, h = (float(v) for v in ann["bbox"])
            image = images[int(ann["image_id"])]
            if (not all(math.isfinite(v) for v in (x, y, w, h)) or min(x, y) < 0
                    or min(w, h) <= 0 or x + w > image["width"] + 1
                    or y + h > image["height"] + 1):
                raise ValueError(f"{split}: invalid/out-of-image box {ann['bbox']}.")
        positive_count = sum(not a.get("iscrowd", 0) for a in payload["annotations"])
        if not positive_count:
            raise ValueError(f"{split}: no positive person boxes after ignoring crowd regions.")
        summary[split] = {
            "images": len(images),
            "person_boxes": positive_count,
            "ignored_regions": sum(bool(a.get("iscrowd", 0)) for a in payload["annotations"]),
        }
    overlap_ids = split_identities["train"] & split_identities["valid"]
    overlap_paths = split_paths["train"] & split_paths["valid"]
    if overlap_ids or overlap_paths:
        raise ValueError(
            "Found image leakage across train/valid: "
            f"{len(overlap_ids)} matching source IDs, {len(overlap_paths)} matching files."
        )
    print("Audit passed:", json.dumps(summary, indent=2), flush=True)
    return summary


def preview_dataset(dataset_dir: Path = PREPARED_DATASET_DIR, samples_per_split: int = 2):
    """Render a few converted labels so annotation mistakes are visible pre-train."""
    from PIL import Image, ImageDraw
    from IPython.display import display

    dataset_dir = Path(dataset_dir)
    for split in ("train", "valid"):
        payload = json.loads((dataset_dir / split / "_annotations.coco.json").read_text(
            encoding="utf-8"
        ))
        chosen = []
        per_source = max(1, samples_per_split // 2)
        for source in ("crowdhuman", "citypersons"):
            source_images = [image for image in payload["images"]
                             if image.get("source", "").startswith(source)]
            chosen.extend(source_images[:per_source])
        for image_data in chosen[:samples_per_split]:
            path = dataset_dir / split / image_data["file_name"]
            image = Image.open(path).convert("RGB")
            draw = ImageDraw.Draw(image)
            for ann in payload["annotations"]:
                if ann["image_id"] != image_data["id"]:
                    continue
                x, y, w, h = ann["bbox"]
                ignored = bool(ann.get("iscrowd", 0))
                color = "orange" if ignored else "lime"
                draw.rectangle((x, y, x + w, y + h), outline=color, width=3)
                draw.text((x, max(0, y - 14)), "IGNORE/GROUP" if ignored else "person", fill=color)
            print(f"{split} | {image_data.get('source')} | {image_data['file_name']}")
            display(image)


def train_model(dataset_dir: Path = PREPARED_DATASET_DIR, epochs: int = EPOCHS) -> Path:
    """Fine-tune RF-DETR Medium from its standard pretrained initialization."""
    if not Path(dataset_dir).is_dir():
        raise FileNotFoundError(f"Prepared dataset not found: {dataset_dir}")
    audit_prepared_dataset(dataset_dir)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a Kaggle GPU before training.")
    if Path(TRAIN_OUTPUT_DIR).exists():
        raise FileExistsError(
            f"Training output already exists: {TRAIN_OUTPUT_DIR}. "
            "Choose a fresh TRAIN_OUTPUT_DIR so checkpoints are never overwritten."
        )
    try:
        from rfdetr import RFDETRMedium
    except ImportError:
        print('RF-DETR is missing; installing the official training package...', flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "rfdetr[train]"])
        from rfdetr import RFDETRMedium

    TRAIN_OUTPUT_DIR.mkdir(parents=True)
    model = RFDETRMedium()  # official COCO-pretrained initialization
    config = {
        "dataset_dir": str(Path(dataset_dir).resolve()),
        "output_dir": str(TRAIN_OUTPUT_DIR.resolve()),
        "epochs": int(epochs),
        "batch_size": 2,
        "grad_accum_steps": 8,
        "lr": 1e-4,
        "lr_encoder": 1e-5,
        "weight_decay": 1e-4,
        "device": "cuda",
        "num_workers": 2,
        "seed": SEED,
        "use_ema": True,
        "early_stopping": True,
        "early_stopping_patience": 3,
        "early_stopping_min_delta": 0.001,
        "skip_best_epochs": 1,
        # RF-DETR 1.6.0 + Lightning 2.6 can collide callback state keys at 1;
        # last.ckpt is still written each epoch, and the archive checkpoint every 2.
        "checkpoint_interval": 2,
        "compute_val_loss": False,
        "progress_bar": "rich",
        "wandb": False,
        "tensorboard": False,
    }
    experiment = {
        "started_at_unix": time.time(),
        "initialization": "RF-DETR Medium standard pretrained weights",
        "config": config,
        "dataset_manifest": json.loads(
            (Path(dataset_dir) / "dataset-manifest.json").read_text(encoding="utf-8")
        ),
    }
    (TRAIN_OUTPUT_DIR / "experiment.json").write_text(
        json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Starting fine-tuning; checkpoints will be written under:", TRAIN_OUTPUT_DIR, flush=True)
    model.train(**config)
    candidates = (
        list(TRAIN_OUTPUT_DIR.rglob("*.pth"))
        + list(TRAIN_OUTPUT_DIR.rglob("*.pt"))
        + list(TRAIN_OUTPUT_DIR.rglob("*.ckpt"))
    )
    if not candidates:
        raise RuntimeError(
            "RF-DETR returned without a checkpoint. Inspect Kaggle output/logs; "
            "do not consider training complete."
        )
    print("Training finished. Checkpoints:", *[str(p) for p in candidates], sep="\n", flush=True)
    return TRAIN_OUTPUT_DIR


def main():
    manifest = prepare_combined_dataset()
    audit_prepared_dataset()
    if RUN_TRAIN:
        train_model(epochs=EPOCHS)
    else:
        print(
            "PREPARATION ONLY. Inspect dataset-manifest.json and sample images/boxes. "
            "Then set RUN_TRAIN=True to start fine-tuning.", flush=True
        )
    try:
        preview_dataset()
    except ImportError:
        print("Preview skipped outside IPython; use the notebook preview cell.", flush=True)
    return manifest


if __name__ == "__main__":
    main()
