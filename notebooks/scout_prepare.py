"""Convert the official SCOUT sequence-1 COCO export to a one-class detector dataset.

Schema reference: https://github.com/cvlab-epfl/scout_toolkit/blob/main/src/loading.py
SCOUT category_id represents a trajectory identity, NOT a detection class.
Only the release's manually annotated cameras cam_0..cam_7 are accepted.
"""
import hashlib
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path

from PIL import Image


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def image_key(value):
    """Official sequence(1 digit), camera(2 digits), frame(5 digits) identifier."""
    match = re.fullmatch(r'(1)(\d{2})(\d{5})', str(value))
    if not match:
        raise ValueError(f'Unsupported SCOUT image ID {value!r}; inspect the downloaded export, do not guess.')
    sequence, camera, frame = map(int, match.groups())
    return sequence, camera, frame


def clipped_box(value, width, height):
    if isinstance(value, dict):
        value = [value[key] for key in ('x', 'y', 'w', 'h')]
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError('SCOUT bbox must be xywh or a dict with x/y/w/h')
    x, y, w, h = map(float, value)
    if not all(math.isfinite(v) for v in (x, y, w, h)):
        raise ValueError('Non-finite bounding box')
    if [x, y, w, h] == [-1., -1., -1., -1.]:
        return None  # explicit not-visible sentinel, never a training object
    if w <= 0 or h <= 0:
        raise ValueError('Non-positive bounding box; verify annotation format')
    x2, y2 = min(width, x+w), min(height, y+h)
    x, y = max(0., x), max(0., y)
    if x2-x < 2 or y2-y < 2:
        return None
    return [x, y, x2-x, y2-y]


def find_root(parent):
    parent = Path(parent)
    matches = sorted(parent.rglob('annotations_coco_sequence_1.json')) if parent.exists() else []
    roots = [p.parents[2] for p in matches if p.parent.name == 'coco_format' and p.parent.parent.name == 'annotations']
    if len(roots) != 1:
        raise FileNotFoundError('Attach authorized, extracted SCOUT data with '
            'annotations/coco_format/annotations_coco_sequence_1.json and images/sequence_1/cam_X/. '
            f'Found {len(roots)} matching roots. Set SCOUT_ROOT explicitly if needed.')
    return roots[0]


def prepare(root, destination, cameras=tuple(range(8)), stride_frames=10,
            max_timepoints=600, gap_frames=100, access_confirmed=False):
    if not access_confirmed:
        raise PermissionError('Confirm your authorized SCOUT research access before preparing data.')
    if (not cameras or len(set(cameras)) != len(cameras)
            or any(c not in range(8) for c in cameras)):
        raise ValueError('Only manually annotated sequence-1 cameras 0..7 are allowed; no pseudo-label fallback.')
    if stride_frames < 1 or max_timepoints < 12 or gap_frames < 1:
        raise ValueError('Invalid sampling or split parameters')
    root, destination = Path(root).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError('Prepared output exists; choose a new run directory, never overwrite a dataset.')
    source = root / 'annotations/coco_format/annotations_coco_sequence_1.json'
    payload = json.loads(source.read_text(encoding='utf-8'))
    rows, seen, grouped = {}, set(), defaultdict(list)
    for record in payload['images']:
        seq, cam, frame = image_key(record['id'])
        key = str(record['id'])
        if key in seen:
            raise ValueError('Duplicate SCOUT image ID')
        seen.add(key)
        if cam not in cameras:
            continue
        if (cam, frame) in rows:
            raise ValueError('Duplicate camera/frame')
        rows[cam, frame] = record
    for annotation in payload['annotations']:
        key = str(annotation['image_id'])
        if key not in seen:
            raise ValueError('Orphan annotation')
        _, cam, frame = image_key(key)
        if cam in cameras:
            if annotation.get('iscrowd', 0) or annotation.get('ignore', 0):
                raise ValueError('Ignored/crowd region found; audit loader semantics before training.')
            grouped[cam, frame].append(annotation)
    # Split all synchronized views of a timepoint together, BEFORE per-camera export.
    common = sorted(set.intersection(*[{f for c, f in rows if c == cam} for cam in cameras]))
    if len(common) < 30:
        raise ValueError('Too few common annotated timepoints across selected cameras')
    first, last = common[0], common[-1]
    boundary1, boundary2 = first + .7*(last-first), first + .85*(last-first)
    sampled = [f for f in common if (f-first) % stride_frames == 0]
    if len(sampled) > max_timepoints:
        sampled = [sampled[round(i*(len(sampled)-1)/(max_timepoints-1))] for i in range(max_timepoints)]
    splits = {'train': [], 'valid': [], 'test': []}
    for frame in sampled:
        if frame < boundary1-gap_frames/2:
            splits['train'].append(frame)
        elif boundary1+gap_frames/2 <= frame < boundary2-gap_frames/2:
            splits['valid'].append(frame)
        elif frame >= boundary2+gap_frames/2:
            splits['test'].append(frame)
    if any(len(frames) < 2 for frames in splits.values()):
        raise ValueError('Empty/short temporal split after gap; inspect annotation coverage')
    destination.mkdir(parents=True, exist_ok=False)
    summaries, hashes = {}, {}
    for split, frames in splits.items():
        folder = destination / split
        folder.mkdir()
        coco = {'info': {'description': 'SCOUT sequence 1, verified camera subset; temporal split'},
                'licenses': [], 'images': [], 'annotations': [],
                'categories': [{'id': 1, 'name': 'person', 'supercategory': 'person'}]}
        removed = 0
        for cam in cameras:
            for frame in frames:
                image_path = root / f'images/sequence_1/cam_{cam}/image_{frame}.jpg'
                resolved = image_path.resolve()
                if not resolved.is_relative_to(root) or not image_path.is_file():
                    raise FileNotFoundError(f'Missing original image: {image_path}')
                with Image.open(image_path) as image:
                    width, height = image.size
                    image.verify()
                record = rows[cam, frame]
                if any(int(record.get(k, v)) != v for k, v in (('width', width), ('height', height))):
                    raise ValueError('Image dimensions disagree with original annotation')
                digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
                if digest in hashes and hashes[digest] != split:
                    raise ValueError('Identical image content appears across temporal splits')
                hashes[digest] = split
                name = f's1_cam{cam}_{frame:05d}.jpg'
                # Symlinks avoid copying source imagery into publishable notebook outputs.
                try:
                    os.symlink(resolved, folder / name)
                except OSError as error:
                    if os.name != 'nt' or getattr(error, 'winerror', None) != 1314:
                        raise
                    # Windows unit tests without symlink privilege; still no pixel copy.
                    os.link(resolved, folder / name)
                image_id = len(coco['images']) + 1
                coco['images'].append(dict(id=image_id, file_name=name, width=width, height=height,
                                            scout_frame=frame, scout_camera=cam))
                for annotation in grouped[cam, frame]:
                    box = clipped_box(annotation['bbox'], width, height)
                    if box is None:
                        removed += 1
                        continue
                    coco['annotations'].append(dict(id=len(coco['annotations'])+1, image_id=image_id,
                        category_id=1, bbox=box, area=box[2]*box[3], iscrowd=0,
                        scout_identity=annotation.get('category_id')))
        if not coco['annotations']:
            raise ValueError(f'{split}: no valid person boxes')
        write_json(folder / '_annotations.coco.json', coco)
        summaries[split] = dict(images=len(coco['images']), boxes=len(coco['annotations']),
                                timepoints=len(frames), first_frame=min(frames), last_frame=max(frames),
                                clipped_or_invisible_removed=removed)
        print(f'DATA | {split} | {summaries[split]}', flush=True)
    manifest = dict(source='SCOUT official COCO sequence 1', source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        cameras=list(cameras), sequence=1, pseudo_labels_allowed=False, stride_frames=stride_frames,
        max_timepoints=max_timepoints, gap_frames=gap_frames, frame_rate_assumption=10,
        split_policy='all camera views grouped by frame time; 70/15/15 with excluded boundary gaps',
        note='Same people may recur; splits test temporal detection generalization, NOT unseen identities.',
        splits=summaries)
    write_json(destination / 'dataset-manifest.json', manifest)
    return manifest


def preview(root):
    from PIL import ImageDraw
    from IPython.display import display
    root = Path(root)
    for split in ('train', 'valid', 'test'):
        coco = json.loads((root / split / '_annotations.coco.json').read_text())
        record = next((r for r in coco['images'] if any(a['image_id'] == r['id'] for a in coco['annotations'])), None)
        if record is None:
            continue
        with Image.open(root / split / record['file_name']) as source:
            image = source.convert('RGB')
        draw = ImageDraw.Draw(image)
        for annotation in coco['annotations']:
            if annotation['image_id'] == record['id']:
                x, y, w, h = annotation['bbox']
                draw.rectangle((x, y, x+w, y+h), outline='lime', width=3)
        image.thumbnail((1000, 700))
        print(split, record['file_name'])
        display(image)
