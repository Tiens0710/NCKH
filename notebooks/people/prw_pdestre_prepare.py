"""Merge original PRW frames and P-DESTRE video annotations into person COCO.

PRW: https://zheng-lab-anu.github.io/Project/project_prw.html
P-DESTRE: https://p-destre.di.ubi.pt/download.html
Use original scene images/videos, never the cropped-ROI downloads.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat

SPLITS = ("train", "valid", "test")
CATEGORIES = [{"id": 1, "name": "person", "supercategory": "person"}]
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv"}


def walk_files(root):
    """Index mounted Kaggle datasets, including symlinked mount directories."""
    visited = set()
    for parent, directories, files in os.walk(root, followlinks=True):
        marker = os.path.normcase(os.path.realpath(parent))
        if marker in visited:
            directories[:] = []
            continue
        visited.add(marker)
        directories[:] = sorted(d for d in directories if not d.startswith('.'))
        for name in sorted(files):
            if not name.startswith('.'):
                yield Path(parent) / name


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def spread(items, limit):
    """Keep samples throughout a recording rather than only its beginning."""
    if limit is None or len(items) <= limit:
        return list(items)
    if limit < 1:
        raise ValueError("Sample limits must be positive")
    if limit == 1:
        return [items[len(items) // 2]]
    return [items[round(i * (len(items) - 1) / (limit - 1))] for i in range(limit)]


def clip_xywh(box, width, height):
    x, y, w, h = map(float, box)
    if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
        raise ValueError(f"Invalid xywh box: {box}")
    x2, y2 = min(float(width), x + w), min(float(height), y + h)
    x, y = max(0., x), max(0., y)
    if x2 <= x or y2 <= y:
        return None
    return [x, y, x2 - x, y2 - y]


def integer(value, label):
    value = float(value)
    if not math.isfinite(value) or not value.is_integer():
        raise ValueError(f"{label} must be an integer: {value}")
    return int(value)


def mat_strings(value):
    if isinstance(value, (str, np.str_)):
        return [str(value).strip()]
    if isinstance(value, bytes):
        return [value.decode("utf-8").strip()]
    array = np.asarray(value)
    if array.dtype.kind not in 'USO':
        raise ValueError('PRW roster must contain MATLAB strings/cells, not numeric entries')
    if array.dtype.kind in "US" and array.ndim == 1 and all(len(str(x)) == 1 for x in array):
        return ["".join(map(str, array)).strip()]
    result = []
    for item in array.reshape(-1):
        result.extend(mat_strings(item))
    return result


def prw_roster(root, split):
    key = "img_index_train" if split == "train" else "img_index_test"
    root = Path(root)
    mat_name = f"frame_{split}.mat"
    matches = [path for path in root.iterdir()
               if path.is_file() and path.name.casefold() == mat_name.casefold()]
    if len(matches) != 1:
        raise FileNotFoundError(f"PRW: expected one {mat_name} directly inside {root}; found {matches}")
    payload = loadmat(matches[0], squeeze_me=True)
    if key not in payload:
        raise ValueError(f"PRW frame_{split}.mat: missing {key}; inspect the original archive")
    names = mat_strings(payload[key])
    names = [name if name.lower().endswith(".jpg") else name + ".jpg" for name in names]
    if not names or len(names) != len(set(names)):
        raise ValueError(f"PRW {split}: empty roster or duplicate frame names")
    if any(not re.fullmatch(r"c\d+s\d+_\d+\.jpg", name) for name in names):
        raise ValueError("Unexpected PRW filename; expected c1s1_000001.jpg")
    return names


def group_split(groups, fractions=(.7, .15, .15), seed=42):
    groups = sorted(set(groups))
    if len(groups) < len(fractions):
        raise ValueError(f"Need at least {len(fractions)} recording groups; found {len(groups)}")
    random.Random(seed).shuffle(groups)
    nvalid = max(1, round(len(groups) * fractions[1]))
    ntest = max(1, round(len(groups) * fractions[2])) if len(fractions) == 3 else 0
    ntrain = len(groups) - nvalid - ntest
    if ntrain < 1:
        nvalid = 1
        ntest = 1 if len(fractions) == 3 else 0
        ntrain = len(groups) - nvalid - ntest
    return {g: "train" if i < ntrain else "valid" if i < ntrain + nvalid else "test"
            for i, g in enumerate(groups)}


def prw_records(root, seed=42):
    root = Path(root).resolve()
    train, test = prw_roster(root, "train"), prw_roster(root, "test")
    child_dirs = {path.name.casefold(): path for path in root.iterdir() if path.is_dir()}
    frames_dir = child_dirs.get("frames")
    annotations_dir = child_dirs.get("annotations")
    if frames_dir is None or annotations_dir is None:
        raise FileNotFoundError(
            f"PRW root {root} must contain frames/ and annotations/; found "
            f"{sorted(path.name for path in root.iterdir())[:30]}"
        )
    if set(train) & set(test):
        raise ValueError("PRW official train/test contain overlapping image names")
    # Hold out complete camera/session groups from the official training roster.
    assignments = group_split([n.split("_")[0] for n in train], (.8, .2), seed)
    records = []
    for roster, official in ((train, "train"), (test, "test")):
        for name in roster:
            image = frames_dir / name
            if not image.is_file():
                raise FileNotFoundError(image)
            candidates = [annotations_dir / (name + ".mat"),
                          annotations_dir / (Path(name).stem + ".mat")]
            candidates = [p for p in candidates if p.is_file()]
            if len(candidates) != 1:
                raise FileNotFoundError(f"PRW: expected one annotation for {name}, found {candidates}")
            payload = loadmat(candidates[0])
            keys = [k for k in ("box_new", "anno_file", "anno_previous") if k in payload]
            if len(keys) != 1:
                raise ValueError(f"PRW {name}: expected one original Nx5 annotation array, found {keys}")
            rows = np.asarray(payload[keys[0]], dtype=float)
            if rows.size == 0:
                rows = np.empty((0, 5))
            if rows.ndim != 2 or rows.shape[1] != 5 or not np.isfinite(rows).all():
                raise ValueError(f"PRW {name}: annotation must be Nx5 [identity,x,y,w,h]")
            boxes = []
            for identity, x, y, w, h in rows:
                identity = integer(identity, "PRW identity")
                # Published identity counts are not an upper bound on IDs:
                # the actual original PRW archive also contains identity 933.
                if identity != -2 and identity < 1:
                    raise ValueError(f"Unexpected PRW identity {identity}")
                boxes.append(([x, y, w, h], identity))  # -2 is still a person.
            group = name.split("_")[0]
            records.append(dict(source="prw", key=name, group=group, path=image,
                annotation=candidates[0], boxes=boxes,
                split="test" if official == "test" else assignments[group]))
            if len(records) == 1 or len(records) % 1000 == 0 or len(records) == len(train) + len(test):
                print(f'PRW LABEL AUDIT | {len(records)}/{len(train) + len(test)} frames', flush=True)
    return records


def parse_pdestre(path, columns=26, frame_base=1, box_order='xywh'):
    """TXT: frame, identity, box x4, then unused attributes.

    Audited official dataset.tar sample 14-07-2019-1-1 uses ONE-based frames
    and xywh, unlike the website's zero-based/xyhw description. Defaults follow
    the actual inspected release; other releases need explicit configuration.
    """
    if frame_base not in (0, 1) or columns < 6 or box_order not in ('xywh', 'xyhw'):
        raise ValueError("P-DESTRE frame_base must be 0/1, columns >=6, box_order xywh/xyhw")
    frames, known, exact = defaultdict(list), set(), set()
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            tokens = re.split(r"[,;\s]+", line.strip())
            if len(tokens) != columns:
                raise ValueError(f"{path}:{number}: expected {columns} columns, found {len(tokens)}. "
                                 "Inspect the release schema; set columns explicitly if needed.")
            try:
                values = list(map(float, tokens))
            except ValueError as error:
                raise ValueError(f"Non-numeric P-DESTRE annotation at {path}:{number}") from error
            if not all(math.isfinite(v) for v in values):
                raise ValueError(f"Non-finite annotation at {path}:{number}")
            frame, identity = integer(values[0], "frame"), integer(values[1], "identity")
            if frame < frame_base:
                raise ValueError(f"{path}:{number}: frame {frame} conflicts with frame_base={frame_base}")
            if identity < -1:
                raise ValueError(f"{path}:{number}: unsupported identity {identity}")
            x, y, a, b = values[2:6]
            w, h = (a, b) if box_order == 'xywh' else (b, a)
            if w <= 0 or h <= 0:
                raise ValueError(f"{path}:{number}: non-positive box")
            marker = (frame, identity, x, y, w, h)
            if marker in exact or (identity >= 0 and (frame, identity) in known):
                raise ValueError(f"{path}:{number}: repeated identity/box; use corrected annotations")
            exact.add(marker)
            if identity >= 0:
                known.add((frame, identity))
            frames[frame - frame_base].append(([x, y, w, h], identity))
    if not frames:
        raise ValueError(f"No annotations in {path}")
    return frames


def video_pairs(root):
    root = Path(root).resolve()
    index = defaultdict(list)
    videos = []
    for path in walk_files(root):
        if path.suffix.lower() == ".txt":
            index[path.name.casefold()].append(path)
        elif path.suffix.lower() in VIDEO_SUFFIXES:
            videos.append(path)
    if not videos:
        raise FileNotFoundError(f"No original P-DESTRE videos found under {root}; ROI crops cannot be used")
    pairs = []
    for video in sorted(videos):
        labels = index[video.with_suffix(".txt").name.casefold()] + index[(video.name + ".txt").casefold()]
        labels = sorted(set(labels))
        if len(labels) != 1:
            raise FileNotFoundError(f"Expected one matching TXT for {video.name}, found {labels}")
        pairs.append((video, labels[0]))
    return pairs


def pdestre_records(root, stride=30, max_frames_per_video=250, seed=42,
                    frame_base=1, columns=26, session_groups=None, box_order='xywh'):
    if stride < 1 or max_frames_per_video < 1:
        raise ValueError("P-DESTRE sampling parameters must be positive")
    pairs = video_pairs(root)
    group_names = {}
    for video, _ in pairs:
        key = video.relative_to(root).as_posix()
        if session_groups is not None and key not in session_groups:
            raise ValueError(f"Missing recording-session group for {key}")
        dated = re.fullmatch(r'(\d{2}-\d{2}-\d{4})-\d+-\d+', video.stem)
        # Original release uses date-session-clip names. Keep an entire capture
        # date together conservatively; alternate schemas use explicit sessions.
        group_names[key] = (str(session_groups[key]) if session_groups is not None
                            else dated.group(1) if dated else key)
        if not group_names[key].strip():
            raise ValueError("Empty P-DESTRE session group")
    assignment = group_split(group_names.values(), seed=seed)
    records = []
    for video, annotation in pairs:
        key = video.relative_to(root).as_posix()
        frames = parse_pdestre(annotation, columns=columns, frame_base=frame_base, box_order=box_order)
        selected = spread(sorted(f for f in frames if f % stride == 0), max_frames_per_video)
        if not selected:
            raise ValueError(f"{video.name}: no annotated frames at stride {stride}; reduce stride")
        group = group_names[key]
        for frame in selected:
            records.append(dict(source="pdestre", key=f"{key}:{frame}", group=group,
                video=video, annotation=annotation, frame_index=frame,
                boxes=frames[frame], split=assignment[group]))
    return records


def pdestre_coco_records(root):
    """Load a pre-sampled, person-only P-DESTRE COCO pilot without identity labels."""
    root = Path(root).resolve()
    marker = root / "p-destre-pilot-manifest.json"
    if not marker.is_file():
        raise FileNotFoundError(f"Missing P-DESTRE pilot manifest: {marker}")
    source_manifest = json.loads(marker.read_text(encoding="utf-8"))
    if source_manifest.get("source") != "P-DESTRE" or source_manifest.get("format") != "person-coco-pilot-v1":
        raise ValueError("Unsupported P-DESTRE prepared input; expected person-coco-pilot-v1")
    records = []
    for split in SPLITS:
        annotation = root / split / "_annotations.coco.json"
        if not annotation.is_file():
            raise FileNotFoundError(annotation)
        payload = json.loads(annotation.read_text(encoding="utf-8"))
        categories = {int(c["id"]): c["name"] for c in payload.get("categories", [])}
        person_ids = {category_id for category_id, name in categories.items() if name == "person"}
        if len(person_ids) != 1:
            raise ValueError(f"{annotation}: expected one person category")
        image_rows = payload.get("images", [])
        if not image_rows:
            raise ValueError(f"{annotation}: empty P-DESTRE {split} split")
        boxes_by_image = defaultdict(list)
        image_ids = {int(row["id"]) for row in image_rows}
        for row in payload.get("annotations", []):
            image_id = int(row["image_id"])
            if image_id not in image_ids:
                raise ValueError(f"{annotation}: annotation references missing image {image_id}")
            if int(row["category_id"]) not in person_ids:
                continue
            box = list(map(float, row["bbox"]))
            if len(box) != 4:
                raise ValueError(f"{annotation}: expected COCO xywh bounding box")
            boxes_by_image[image_id].append((box, None))
        for index, row in enumerate(image_rows):
            relative = Path(row["file_name"])
            image_path = (root / split / relative).resolve()
            if not image_path.is_relative_to(root) or not image_path.is_file():
                raise FileNotFoundError(f"Invalid P-DESTRE image path: {image_path}")
            width, height = int(row["width"]), int(row["height"])
            boxes = boxes_by_image[int(row["id"])]
            if width <= 0 or height <= 0 or not boxes:
                raise ValueError(f"{annotation}: image must have positive dimensions and person boxes")
            records.append(dict(source="pdestre", key=f"pilot-{split}-{index:05d}",
                group=f"pilot-{split}", path=image_path, annotation=annotation,
                boxes=boxes, split=split))
    expected = int(source_manifest.get("frames", -1))
    if expected != len(records):
        raise ValueError(f"P-DESTRE pilot manifest expected {expected} frames, found {len(records)}")
    return records


def pdestre_hiep_records(root, max_frames_per_video=250, seed=42):
    """Load full-scene frames and frame-indexed xyxy labels from hiep_dataset.

    Expected layout: images/<video>/frames/<video>_frame_000000.jpg and
    images/<video>/annotations.json, where JSON root keys are zero-based frame
    indices and each value is a list of {track_id, bbox, attributes} objects.
    The sibling `images/<scene>/<person-id>/` P-DESTRE tree contains cropped
    Re-ID images and is deliberately not treated as detector training data.
    """
    root = Path(root).resolve()
    images_root = root / "images"
    if max_frames_per_video < 1:
        raise ValueError("max_frames_per_video must be positive")
    annotation_files = sorted(images_root.glob("*/annotations.json"))
    if not annotation_files:
        raise FileNotFoundError(f"No images/<video>/annotations.json found under {images_root}")

    video_groups = [path.parent.name for path in annotation_files]
    if len(video_groups) != len(set(video_groups)):
        raise ValueError("Duplicate P-DESTRE video directory names; set PDESTRE_ROOT to one hiep_dataset root")
    records = []
    for annotation in annotation_files:
        video_name = annotation.parent.name
        frames_dir = annotation.parent / "frames"
        if not frames_dir.is_dir():
            print(f"P-DESTRE HIEP SKIP | {video_name} | missing frames directory", flush=True)
            continue
        payload = json.loads(annotation.read_text(encoding="utf-8-sig"))
        frame_annotations = payload.get("root", payload) if isinstance(payload, dict) else payload
        if not isinstance(frame_annotations, dict) or any(
            re.fullmatch(r"[0-9]+", key) is None for key in frame_annotations
        ):
            shape = f"keys={list(frame_annotations)[:8]}" if isinstance(frame_annotations, dict) else type(frame_annotations).__name__
            raise ValueError(
                f"{annotation}: expected frame-number keys mapped to detection lists; found {shape}"
            )

        parsed, missing_frames = [], []
        for frame_key, detections in frame_annotations.items():
            frame_index = integer(frame_key, "P-DESTRE frame index")
            if frame_index < 0 or not isinstance(detections, list):
                raise ValueError(f"{annotation}: invalid frame entry {frame_key!r}")
            boxes = []
            for detection in detections:
                if not isinstance(detection, dict) or "bbox" not in detection:
                    raise ValueError(f"{annotation}: frame {frame_index} has a detection without bbox")
                xyxy = list(map(float, detection["bbox"]))
                if len(xyxy) != 4 or not all(math.isfinite(v) for v in xyxy):
                    raise ValueError(f"{annotation}: frame {frame_index} bbox must be finite [x1,y1,x2,y2]")
                x1, y1, x2, y2 = xyxy
                if x2 <= x1 or y2 <= y1:
                    raise ValueError(f"{annotation}: frame {frame_index} has an empty xyxy box {xyxy}")
                boxes.append(([x1, y1, x2 - x1, y2 - y1], None))
            image_path = frames_dir / f"{video_name}_frame_{frame_index:06d}.jpg"
            if not image_path.is_file():
                missing_frames.append(frame_index)
                continue
            parsed.append((frame_index, image_path, boxes))

        if missing_frames:
            print(f"P-DESTRE HIEP SKIP FRAME | {video_name} | {len(missing_frames)} missing "
                  f"full-scene images | first indices: {missing_frames[:8]}", flush=True)
        if not any(boxes for _, _, boxes in parsed):
            print(f"P-DESTRE HIEP SKIP | {video_name} | no person boxes in annotations", flush=True)
            continue
        selected = spread(sorted(parsed, key=lambda row: row[0]), max_frames_per_video)
        if not any(boxes for _, _, boxes in selected):
            # Evenly spaced sampling can miss all positive frames in a sparse clip.
            selected[-1] = next(row for row in parsed if row[2])
            selected.sort(key=lambda row: row[0])
        for frame_index, image_path, boxes in selected:
            records.append(dict(source="pdestre", key=f"{video_name}:{frame_index}",
                group=video_name, path=image_path, annotation=annotation,
                frame_index=frame_index, boxes=boxes))
        print(f"P-DESTRE HIEP LABEL AUDIT | {video_name} | "
              f"{len(selected)}/{len(parsed)} frames | "
              f"{sum(len(row[2]) for row in selected)} person boxes", flush=True)

    usable_videos = {record["group"] for record in records}
    if len(usable_videos) < 3:
        raise ValueError(f"P-DESTRE HIEP: need at least 3 videos with person boxes for train/valid/test; found {len(usable_videos)}")
    assignments = group_split(usable_videos, seed=seed)
    for record in records:
        record["split"] = assignments[record["group"]]
    return records


def discover(input_root, prw_root=None, pdestre_root=None, diagnostics=None):
    root = Path(input_root)
    prw_roots, pilot_roots, hiep_roots = set(), set(), set()
    labels, videos = defaultdict(list), []
    prw_mat_hints = []
    visited = set()
    mounts = sorted(str(path) for path in root.iterdir()) if root.is_dir() else []
    for parent, directories, names in os.walk(root, followlinks=True):
        marker = os.path.normcase(os.path.realpath(parent))
        if marker in visited:
            directories[:] = []
            continue
        visited.add(marker)
        current = Path(parent)
        directories[:] = sorted(d for d in directories if not d.startswith('.'))

        # These branches can contain hundreds of thousands of frame/crop files.
        # Discover the HIEP manifest at the clip directory, then skip its images.
        if current.parent.name.casefold() == "images":
            if "annotations.json" in names and (current / "frames").is_dir():
                hiep_roots.add(current.parents[1])
            directories[:] = []
            continue
        if current.name.casefold() in {"frames", "bbox_image", "head_images"}:
            directories[:] = []
            continue

        for name in names:
            path = current / name
            folded = name.casefold()
            if folded in {"frame_train.mat", "frame_test.mat"}:
                prw_mat_hints.append(str(path))
            if prw_root is None and folded == "frame_train.mat":
                test_matches = [candidate for candidate in names
                                if candidate.casefold() == "frame_test.mat"]
                if len(test_matches) == 1:
                    prw_roots.add(current)
            if pdestre_root is None and name == "p-destre-pilot-manifest.json":
                pilot_roots.add(current)
            if pdestre_root is None and name.lower().endswith(".txt"):
                labels[name.casefold()].append(path)
            if pdestre_root is None and path.suffix.lower() in VIDEO_SUFFIXES:
                videos.append(path)

    if prw_root is None:
        prw = sorted(prw_roots)
        if len(prw) != 1:
            if diagnostics is not None:
                diagnostics.update(input_root=str(root), mounts=mounts,
                                   prw_mat_files=sorted(prw_mat_hints),
                                   prw_roots=[str(path) for path in prw])
            hint = ("No frame_*.mat files found." if not prw_mat_hints else
                    "Found these PRW-like MAT files: " + ", ".join(sorted(prw_mat_hints)[:8]))
            raise FileNotFoundError(
                f"Found {len(prw)} PRW roots under {root}. {hint} "
                "Attach the original PRW dataset in Kaggle Inputs, or set PRW_ROOT "
                "to the directory containing frame_train.mat, frame_test.mat, frames/, and annotations/."
            )
        prw_root = prw[0]
    else:
        prw_root = Path(prw_root)
        if not prw_root.is_dir():
            raise FileNotFoundError(f"PRW_ROOT is not a directory: {prw_root}")
        names = {path.name.casefold() for path in prw_root.iterdir()}
        missing = [name for name in ("frame_train.mat", "frame_test.mat", "frames", "annotations")
                   if name.casefold() not in names]
        if missing:
            raise FileNotFoundError(
                f"PRW_ROOT={prw_root} is missing: {', '.join(missing)}. "
                "Set PRW_ROOT to the folder containing the original PRW files."
            )
    if pdestre_root is None:
        prepared = sorted(pilot_roots)
        if len(prepared) > 1:
            raise FileNotFoundError(f'Found {len(prepared)} prepared P-DESTRE pilots; set PDESTRE_ROOT explicitly')
        if prepared:
            pdestre_root = prepared[0]
    if pdestre_root is None:
        hiep = sorted(hiep_roots)
        if len(hiep) > 1:
            raise FileNotFoundError(f'Found {len(hiep)} P-DESTRE hiep_dataset roots; set PDESTRE_ROOT explicitly')
        if hiep:
            pdestre_root = hiep[0]
    if pdestre_root is None:
        paired_paths = []
        for video in videos:
            matching = labels[video.with_suffix(".txt").name.casefold()] + labels[(video.name + ".txt").casefold()]
            matching = sorted(set(matching))
            if len(matching) > 1:
                raise FileNotFoundError(f'Ambiguous annotation for {video}; set PDESTRE_ROOT explicitly')
            if matching:
                paired_paths += [video.parent, matching[0].parent]
        if not paired_paths:
            raise FileNotFoundError('P-DESTRE hiep_dataset, pilot COCO, or original videos + TXT not found; set PDESTRE_ROOT explicitly')
        pdestre_root = Path(os.path.commonpath(list(map(str, paired_paths))))
    if diagnostics is not None:
        diagnostics.update(input_root=str(root), mounts=mounts,
                           prw_mat_files=sorted(prw_mat_hints),
                           prw_roots=[str(path) for path in sorted(prw_roots)],
                           selected_prw=str(prw_root), selected_pdestre=str(pdestre_root))
    return Path(prw_root), Path(pdestre_root)


def iter_images(records, max_image_side=None, decode_workers=4):
    """Sequential video decoding preserves exact zero-based source frame indices."""
    import cv2
    def load_prw(record):
        with Image.open(record['path']) as image:
            rgb = image.convert('RGB')
        loaded = dict(record, decoded_original_size=rgb.size)
        if max_image_side is not None:
            rgb.thumbnail((max_image_side, max_image_side), Image.Resampling.LANCZOS)
        return loaded, rgb

    file_records = [r for r in records if 'path' in r]
    # Bound in-flight images. An eager map over the entire corpus can otherwise
    # retain tens of GB of decoded pixels while the writer catches up.
    with ThreadPoolExecutor(max_workers=decode_workers) as pool:
        batch_size = decode_workers * 2
        for start in range(0, len(file_records), batch_size):
            yield from pool.map(load_prw, file_records[start:start + batch_size])
    videos = defaultdict(list)
    for record in records:
        if record["source"] == "pdestre" and "video" in record:
            videos[record["video"]].append(record)
    for video, rows in sorted(videos.items()):
        wanted = {r["frame_index"]: r for r in rows}
        capture = cv2.VideoCapture(str(video))
        try:
            if not capture.isOpened():
                raise RuntimeError(f"Cannot decode {video}")
            # Read/grab forward; random keyframe seeks can produce off-by-one labels.
            for frame in range(max(wanted) + 1):
                if not capture.grab():
                    raise RuntimeError(f"Video ended at frame {frame}, but labels request {max(wanted)}: {video}")
                if frame in wanted:
                    ok, bgr = capture.retrieve()
                    if not ok or bgr is None:
                        raise RuntimeError(f"Failed to retrieve {video} frame {frame}")
                    yield wanted[frame], Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        finally:
            capture.release()


def empty_coco(description):
    return dict(info={"description": description}, licenses=[], images=[], annotations=[], categories=CATEGORIES)


def prepare(prw_root, pdestre_root, destination, *, seed=42, pdestre_stride=30,
            max_frames_per_video=250, pdestre_train_per_prw=.5, max_image_side=1280,
            pdestre_frame_base=1, pdestre_columns=26, session_groups=None, pdestre_box_order='xywh',
            decode_workers=4):
    prw_root, pdestre_root, destination = map(lambda p: Path(p).resolve(), (prw_root, pdestre_root, destination))
    if not 0 < pdestre_train_per_prw <= 1 or max_image_side < 32:
        raise ValueError("Expected 0 < P-DESTRE/PRW train ratio <= 1 and image side >=32")
    if not isinstance(decode_workers, int) or not 1 <= decode_workers <= 16:
        raise ValueError('decode_workers must be an integer between 1 and 16')
    if destination.exists():
        raise FileExistsError(f"Choose a fresh output folder, not {destination}")
    if destination.is_relative_to(prw_root) or destination.is_relative_to(pdestre_root):
        raise ValueError("Output must be outside both source datasets")
    records = prw_records(prw_root, seed)
    if (pdestre_root / "p-destre-pilot-manifest.json").is_file():
        if session_groups is not None:
            raise ValueError("Session groups are already fixed in the prepared P-DESTRE pilot")
        destre = pdestre_coco_records(pdestre_root)
    elif list((pdestre_root / "images").glob("*/annotations.json")):
        destre = pdestre_hiep_records(pdestre_root, max_frames_per_video, seed)
    else:
        destre = pdestre_records(pdestre_root, pdestre_stride, max_frames_per_video, seed,
                                 pdestre_frame_base, pdestre_columns, session_groups, pdestre_box_order)
    prw_train = sum(r["split"] == "train" for r in records)
    train_pool = [r for r in destre if r["split"] == "train"]
    limit = max(1, math.floor(prw_train * pdestre_train_per_prw))
    chosen = set(r["key"] for r in random.Random(seed).sample(train_pool, min(limit, len(train_pool))))
    records += [r for r in destre if r["split"] != "train" or r["key"] in chosen]
    counts = Counter((r["source"], r["split"]) for r in records)
    if any(counts[source, split] == 0 for source in ("prw", "pdestre") for split in SPLITS):
        raise ValueError("Each source must have images in all three splits")
    print("MERGE PLAN |", dict(counts), flush=True)
    destination.mkdir(parents=True, exist_ok=False)
    for split in SPLITS:
        (destination / split).mkdir()
    merged = {s: empty_coco("PRW + P-DESTRE original scene person annotations") for s in SPLITS}
    hashes, clipped, skipped, duplicates = {}, 0, 0, 0
    annotation_hashes = {str(r["annotation"]): None for r in records}
    for name in annotation_hashes:
        with Path(name).open("rb") as stream:
            annotation_hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    try:
        for number, (record, image) in enumerate(iter_images(records, max_image_side, decode_workers), 1):
            original_width, original_height = record.get('decoded_original_size', image.size)
            valid = []
            for raw, identity in record["boxes"]:
                box = clip_xywh(raw, original_width, original_height)
                if box is None:
                    clipped += 1
                    continue
                if box != list(raw):
                    clipped += 1
                valid.append((box, identity))
            if record["boxes"] and not valid:
                skipped += 1  # Do not turn a discarded person into a false background image.
                continue
            image.thumbnail((max_image_side, max_image_side), Image.Resampling.LANCZOS)
            width, height = image.size
            digest = hashlib.sha256(f"{width}x{height}:".encode() + image.tobytes()).hexdigest()
            split = record["split"]
            if digest in hashes:
                old_split, old_key = hashes[digest]
                if old_split != split:
                    raise ValueError(f"Duplicate image pixels across splits: {old_key} / {record['key']}")
                duplicates += 1
            hashes[digest] = (split, record["key"])
            name = f"{record['source']}_{number:07d}.jpg"
            image.save(destination / split / name, quality=95, subsampling=0)
            payload = merged[split]
            image_id = number
            entry = dict(id=image_id, file_name=name, width=width, height=height,
                source_dataset=record["source"], source_key=record["key"], recording_group=record["group"],
                source_width=original_width, source_height=original_height, pixel_sha256=digest)
            if "frame_index" in record:
                entry["source_frame_index"] = record["frame_index"]
            payload["images"].append(entry)
            sx, sy = width / original_width, height / original_height
            for box, identity in valid:
                x, y, w, h = box
                box = [x * sx, y * sy, w * sx, h * sy]
                annotation = dict(id=len(payload["annotations"]) + 1,
                    image_id=image_id, category_id=1, bbox=box, area=box[2] * box[3], iscrowd=0)
                if identity is not None:
                    annotation["source_identity"] = f"{record['source']}:{identity}"
                payload["annotations"].append(annotation)
            if number == 1 or number % 100 == 0 or number == len(records):
                print(f"MERGE | {number}/{len(records)} | {record['source']} | {split}", flush=True)
        summary = {}
        for split, payload in merged.items():
            summary[split] = {}
            for source in ("prw", "pdestre"):
                ids = {r["id"] for r in payload["images"] if r["source_dataset"] == source}
                boxes = sum(a["image_id"] in ids for a in payload["annotations"])
                if not ids or not boxes:
                    raise ValueError(f"No usable person images/boxes for {source}/{split}")
                summary[split][source] = dict(images=len(ids), boxes=boxes)
                # Source-specific views use the same image IDs for reproducible evaluation.
                folder = destination / "by-source" / source / split
                folder.mkdir(parents=True)
                subset = empty_coco(f"{source} / {split} subset of merged experiment")
                subset["images"] = [dict(r) for r in payload["images"] if r["id"] in ids]
                subset["annotations"] = [a for a in payload["annotations"] if a["image_id"] in ids]
                for row in subset["images"]:
                    original = destination / split / row["file_name"]
                    # COCO paths resolve relative to the split image directory.
                    # These views share normalized images without symlink privileges
                    # or copying imagery into a second training corpus.
                    row["file_name"] = Path(os.path.relpath(original, folder)).as_posix()
                write_json(folder / "_annotations.coco.json", subset)
            write_json(destination / split / "_annotations.coco.json", payload)
        pdestre_input = dict(stride=pdestre_stride, max_frames_per_video=max_frames_per_video,
                frame_base=pdestre_frame_base, annotation_columns=pdestre_columns,
                box_order=pdestre_box_order,
                grouping="explicit recording sessions" if session_groups is not None else "capture date for official filenames; whole video otherwise",
                train_per_prw_cap=pdestre_train_per_prw,
                note="Custom grouped split, not the published P-DESTRE cross-validation protocol")
        if (pdestre_root / "p-destre-pilot-manifest.json").is_file():
            pilot = json.loads((pdestre_root / "p-destre-pilot-manifest.json").read_text(encoding="utf-8"))
            pdestre_input.update(input_format="pre-sampled person-only COCO pilot",
                selected_videos=pilot.get("selected_videos"), total_videos=pilot.get("total_videos"),
                pilot_selection=pilot.get("selection_policy"), note=pilot.get("note"))
        elif list((pdestre_root / "images").glob("*/annotations.json")):
            pdestre_input.update(input_format="P-DESTRE hiep_dataset full-scene frames + per-frame JSON xyxy",
                selected_videos=len({r["group"] for r in destre}), selected_frames=len(destre),
                max_frames_per_video=max_frames_per_video,
                note="Uses images/<video>/frames and annotations.json; ignores person-crop Re-ID folders. "
                     "Video groups are kept intact across splits.")
        manifest = dict(format_version=1, ready=True, datasets=["prw", "pdestre"], labels="original_scene_boxes",
            seed=seed, splits=summary, category=CATEGORIES, max_image_side=max_image_side,
            decode_workers=decode_workers,
            pdestre=pdestre_input,
            prw_split="Official test preserved; official train divided by camera/session into train/valid. "
                "Official train/test may share recording sessions; this is not an unseen-scene benchmark.",
            annotations_sha256=annotation_hashes, clipped_or_outside_boxes=clipped,
            skipped_all_boxes_outside=skipped, duplicate_pixels_within_split=duplicates,
            attribution=dict(prw="Zheng et al., Person Re-identification in the Wild, CVPR 2017",
                pdestre="Kumar et al., P-DESTRE, IEEE TIFS; CC BY-NC-SA 4.0"))
        write_json(destination / "dataset-manifest.json", manifest)
        print("MERGE COMPLETE |", json.dumps(summary), flush=True)
        return manifest
    except BaseException as error:
        write_json(destination / "prepare-failure.json", {"ready": False, "error": str(error)})
        raise


def preview(destination):
    from PIL import ImageDraw
    from IPython.display import display
    for split in SPLITS:
        payload = json.loads((Path(destination) / split / "_annotations.coco.json").read_text())
        for source in ("prw", "pdestre"):
            with_boxes = {a["image_id"] for a in payload["annotations"]}
            candidates = [r for r in payload["images"] if r["source_dataset"] == source and r["id"] in with_boxes]
            for record in spread(candidates, 2):
                with Image.open(Path(destination) / split / record["file_name"]) as original:
                    image = original.convert("RGB")
                draw = ImageDraw.Draw(image)
                for annotation in payload["annotations"]:
                    if annotation["image_id"] == record["id"]:
                        x, y, w, h = annotation["bbox"]
                        draw.rectangle((x, y, x + w, y + h), outline="lime", width=3)
                image.thumbnail((900, 600))
                print(source, split, record["source_key"])
                display(image)
