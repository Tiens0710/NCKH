# RF-DETR scene fine-tuning. No OSNet, no artificial full-image ground truth.
from pathlib import Path
import hashlib
import json
import math
import uuid

DATASET_DIR = ''  # Real COCO dataset: train/valid/test with images + annotations.
RUN_SCENE_TRAIN = False
EPOCHS = 30
SEED = 42


def audit_scene_dataset(dataset_dir):
    root = Path(dataset_dir).resolve()
    seen_hashes, groups, summary = {}, {}, {}
    expected_categories = None
    for split in ('train', 'valid', 'test'):
        folder = root / split
        data = json.loads((folder / '_annotations.coco.json').read_text(encoding='utf-8'))
        info = json.dumps(data.get('info', {})).lower()
        if 'weak' in info or 'full-crop' in info:
            raise ValueError('Rejected weak crop labels: use real scene annotations.')
        categories = {c['id']: c['name'] for c in data['categories']}
        if not categories or 'person' not in categories.values():
            raise ValueError('A person category is required.')
        if expected_categories is not None and categories != expected_categories:
            raise ValueError('Category IDs/names differ between splits.')
        expected_categories = categories
        images = {im['id']: im for im in data['images']}
        if len(images) != len(data['images']) or not images:
            raise ValueError(f'{split}: duplicate image IDs or empty split.')
        counts = {i: 0 for i in images}
        full_boxes = 0
        annotation_ids = set()
        for annotation in data['annotations']:
            aid = annotation['id']
            if aid in annotation_ids:
                raise ValueError(f'{split}: duplicate annotation ID.')
            annotation_ids.add(aid)
            if annotation['image_id'] not in images or annotation['category_id'] not in categories:
                raise ValueError(f'{split}: orphan annotation/category.')
            im = images[annotation['image_id']]
            x, y, w, h = annotation['bbox']
            if not all(math.isfinite(v) for v in (x, y, w, h)) or min(w, h) <= 0:
                raise ValueError(f'{split}: invalid box.')
            if min(x, y) < 0 or x+w > im['width']+1 or y+h > im['height']+1:
                raise ValueError(f'{split}: box outside image.')
            counts[im['id']] += 1
            full_boxes += int(x <= 1 and y <= 1 and w >= .98*im['width'] and h >= .98*im['height'])
        if not data['annotations']:
            raise ValueError(f'{split}: no bounding boxes.')
        if full_boxes / len(data['annotations']) >= .9:
            raise ValueError(f'{split}: >=90% full-image boxes; verify scene labels before training.')
        for im in images.values():
            path = (folder / im['file_name']).resolve()
            if not path.is_relative_to(folder.resolve()) or not path.is_file():
                raise ValueError(f'{split}: missing image or unsafe path: {im["file_name"]}')
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen_hashes and seen_hashes[digest] != split:
                raise ValueError('Identical image found in different splits: data leakage.')
            seen_hashes[digest] = split
            # Optional scene/sequence IDs allow detection of same-video split leakage.
            group = im.get('sequence_id', im.get('scene_id'))
            if group is not None:
                if group in groups and groups[group] != split:
                    raise ValueError('Same sequence/scene present in different splits.')
                groups[group] = split
        summary[split] = {'images': len(images), 'boxes': len(data['annotations']),
                          'negative_images': sum(n == 0 for n in counts.values()),
                          'full_image_boxes': full_boxes}
    print('Dataset audit:', json.dumps(summary, indent=2), flush=True)
    print('Split by camera/video/session, not adjacent frames. Hash checks do not catch near-duplicates.')
    print('Labels still require source verification; syntactic checks cannot prove ground truth is correct.')
    return summary


def train_scene_model(dataset_dir):
    summary = audit_scene_dataset(dataset_dir)
    import gc
    import torch
    import importlib.metadata
    import subprocess
    import sys
    worker = globals().get('worker_process')
    if worker is not None and worker.poll() is None:
        raise RuntimeError('Stop the background worker before training; backend is not stopped automatically.')
    if not torch.cuda.is_available():
        raise RuntimeError('Enable a Kaggle GPU before training.')
    version = importlib.metadata.version('rfdetr')
    subprocess.run([sys.executable, '-m', 'pip', 'install', f'rfdetr[train]=={version}'], check=True)
    from rfdetr import RFDETRMedium
    gc.collect()
    torch.cuda.empty_cache()
    output = Path('/kaggle/working') / ('rfdetr-scene-' + uuid.uuid4().hex[:8])
    output.mkdir()
    config = dict(dataset_dir=str(Path(dataset_dir).resolve()), output_dir=str(output),
                  epochs=EPOCHS, batch_size=2, grad_accum_steps=8, lr=1e-4,
                  lr_encoder=1e-5, weight_decay=1e-4, device='cuda', num_workers=2,
                  seed=SEED, use_ema=True, early_stopping=True,
                  early_stopping_patience=5, early_stopping_min_delta=.001,
                  compute_val_loss=True, wandb=False, tensorboard=False)
    (output / 'experiment.json').write_text(json.dumps({'rfdetr_version': version,
        'config': config, 'audit': summary, 'test_used_for_training': False,
        'deployment_approved': False}, indent=2), encoding='utf-8')
    model = RFDETRMedium()  # Starts from original COCO weights, not weak-crop checkpoint.
    model.train(**config)
    print('Output:', output)
    print('Next: compare original and best checkpoint on the SAME held-out scene test set.')
    print('Keep test untouched during tuning. No automatic deployment; no 100% accuracy claim.')
    return output


if DATASET_DIR:
    SCENE_AUDIT = audit_scene_dataset(DATASET_DIR)
    if RUN_SCENE_TRAIN:
        SCENE_OUTPUT = train_scene_model(DATASET_DIR)
else:
    print('TRAIN PAUSED: Market-1501/MSMT17 crop images are not scene box ground truth.')
    print('Attach a real scene COCO dataset, set DATASET_DIR, then RUN_SCENE_TRAIN=True.')
    print('Original RF-DETR stays unchanged. Old 100% crop metrics are experimental only.')
