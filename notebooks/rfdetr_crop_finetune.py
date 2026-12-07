# RF-DETR crop experiment: Market-1501 + MSMT17; NOT OSNet/Re-ID.
# Full-crop boxes are weak labels, not original scene bounding-box annotations.
RUN_CROP_PREP = False
RUN_CROP_TRAIN = False
ALLOW_WEAK_CROP_EXPERIMENT = False  # Never use this experiment as production training.
EPOCHS = 30
SEED = 42
SMOKE_TEST = False  # Full original training partitions, split by identity.

def shallow_find(root, name):
    # Avoid scanning every image in Kaggle's network-mounted input folders.
    found = []
    for depth in range(4):
        found.extend(root.glob('*/' * depth + name))
        if found:
            break
    return sorted(set(found))

def prepare_crop_experiment():
    from pathlib import Path
    import hashlib, json, random, shutil
    from PIL import Image
    from concurrent.futures import ThreadPoolExecutor
    import io
    import kagglehub
    roots = {
        'market1501': Path(kagglehub.dataset_download('whurobin/market1501')),
        'msmt17': Path(kagglehub.dataset_download('ouassimaazzouzi/msmt17')),
    }
    records = []
    print('Dataset roots:', roots, flush=True)
    market_dirs = shallow_find(roots['market1501'], 'bounding_box_train')
    if not market_dirs:
        raise RuntimeError('Market-1501: missing bounding_box_train; attach extracted dataset.')
    for folder in market_dirs:
        for path in sorted(folder.glob('*.jpg')):
            pid = path.name.split('_')[0]
            if pid not in ('-1', '0000'):
                records.append(('market1501', pid, path))
    print('Market records:', len(records), flush=True)
    lists = shallow_find(roots['msmt17'], 'list_train.txt')
    if not lists:
        raise RuntimeError('MSMT17: missing list_train.txt; attach extracted dataset.')
    for listing in lists:
        for line in listing.read_text().splitlines():
            fields = line.split()
            if len(fields) != 2:
                raise ValueError(f'Invalid MSMT17 list line: {line}')
            relative, pid = fields
            candidates = [listing.parent / relative,
                          listing.parent / 'train' / relative,
                          listing.parent / 'mask_train_v2' / relative]
            records.append(('msmt17', pid, candidates))
    # Split identities per source, not adjacent images of the same person.
    assignments = {}
    for source in roots:
        identities = sorted({pid for src, pid, _ in records if src == source})
        if len(identities) < 10:
            raise RuntimeError(f'{source}: too few identities ({len(identities)})')
        random.Random(SEED).shuffle(identities)
        for i, pid in enumerate(identities):
            assignments[(source, pid)] = 'train' if i < int(.8*len(identities)) else ('valid' if i < int(.9*len(identities)) else 'test')
    if SMOKE_TEST:
        random.Random(SEED).shuffle(records)
        selected, counts = [], {}
        for source, pid, path in records:
            split = assignments[(source, pid)]
            key = (source, split)
            limit = 64 if split == 'train' else 16
            if counts.get(key, 0) < limit:
                selected.append((source, pid, path))
                counts[key] = counts.get(key, 0) + 1
        records = selected
        print('SMOKE TEST source/split counts:', counts, flush=True)
    output = Path('/kaggle/working') / f'rfdetr-crop-data-{__import__("uuid").uuid4().hex[:8]}'
    output.mkdir()
    coco = {s: {'info': {'description': 'Weak full-crop boxes; not scene ground truth'},
                'licenses': [], 'images': [], 'annotations': [],
                'categories': [{'id': 0, 'name': 'person', 'supercategory': 'person'}]}
            for s in ('train', 'valid', 'test')}
    print('Total source records:', len(records), '| preparing COCO...', flush=True)
    manifest, seen, duplicates = [], set(), 0
    def load_record(record):
        source, pid, path = record
        if isinstance(path, list):
            candidates = path
            path = next((p for p in candidates if p.is_file()), None)
            if path is None:
                raise FileNotFoundError(f'Missing MSMT17 image: {candidates}')
        payload = path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        with Image.open(io.BytesIO(payload)) as im:
            im.verify()
        with Image.open(io.BytesIO(payload)) as im:
            width, height = im.size
        return source, pid, path, payload, digest, width, height
    def loaded_records():
        # Bound memory and parallelize slow mounted-input reads.
        with ThreadPoolExecutor(max_workers=8) as pool:
            for start in range(0, len(records), 128):
                yield from pool.map(load_record, records[start:start+128])
    for index, (source, pid, path, payload, digest, width, height) in enumerate(loaded_records(), 1):
        if index % 512 == 0 or index == len(records):
            print(f'COCO preparation: {index}/{len(records)}', flush=True)
        if digest in seen:
            duplicates += 1
            continue
        seen.add(digest)
        if width < 2 or height < 2:
            raise ValueError(f'Invalid image size: {path}')
        split = assignments[(source, pid)]
        folder = output / split
        folder.mkdir(exist_ok=True)
        filename = digest + path.suffix.lower()
        (folder / filename).write_bytes(payload)
        image_id = len(coco[split]['images']) + 1
        coco[split]['images'].append({'id': image_id, 'file_name': filename, 'width': width, 'height': height})
        coco[split]['annotations'].append({'id': image_id, 'image_id': image_id,
            'category_id': 0, 'bbox': [0, 0, width, height], 'area': width*height,
            'iscrowd': 0, 'segmentation': []})
        manifest.append({'source': source, 'identity': pid, 'split': split, 'sha256': digest,
                         'original_path': str(path), 'annotation': 'weak_full_crop'})
    for split, data in coco.items():
        if not data['images']:
            raise RuntimeError(f'Empty {split} split')
        (output / split / '_annotations.coco.json').write_text(json.dumps(data), encoding='utf-8')
    (output / 'manifest.json').write_text(json.dumps({'seed': SEED, 'duplicates_removed': duplicates,
        'warning': 'Crop-only experiment; cannot validate campus detection or motorbike riders.',
        'records': manifest}, ensure_ascii=False), encoding='utf-8')
    print('COCO crop data:', output)
    print({split: len(data['images']) for split, data in coco.items()}, '| duplicates:', duplicates)
    return output

if RUN_CROP_PREP:
    CROP_DATA_DIR = prepare_crop_experiment()
else:
    print('Chưa chuẩn bị dữ liệu. Đặt RUN_CROP_PREP=True rồi chạy riêng cell này.')

if RUN_CROP_TRAIN:
    if not ALLOW_WEAK_CROP_EXPERIMENT:
        raise RuntimeError('Weak full-crop labels are disabled. Use rfdetr_scene_finetune.py with real COCO boxes.')
    from pathlib import Path
    import gc, torch
    import subprocess, sys, importlib.metadata
    try:
        rfdetr_version = importlib.metadata.version('rfdetr')
    except importlib.metadata.PackageNotFoundError:
        rfdetr_version = '1.11.0'  # Version used in the previous successful trial.
    subprocess.run([sys.executable, '-m', 'pip', 'install',
                    f'rfdetr[train]=={rfdetr_version}'], check=True)
    from rfdetr import RFDETRMedium
    if 'CROP_DATA_DIR' not in globals() or not Path(CROP_DATA_DIR).is_dir():
        raise RuntimeError('Chuẩn bị COCO trước khi train.')
    active_worker = globals().get('worker_process')
    if active_worker is not None and active_worker.poll() is None:
        raise RuntimeError('Dừng worker trước để tránh tranh GPU; cell không tự dừng backend.')
    if not torch.cuda.is_available():
        raise RuntimeError('Bật GPU Kaggle trước khi train.')
    gc.collect()
    torch.cuda.empty_cache()
    train_output = Path('/kaggle/working') / f'rfdetr-crop-run-{__import__("uuid").uuid4().hex[:8]}'
    crop_model = RFDETRMedium()
    print(f'Experimental crop training: max {EPOCHS} epochs; no deployment.', flush=True)
    crop_model.train(dataset_dir=str(CROP_DATA_DIR), output_dir=str(train_output),
        epochs=EPOCHS, batch_size=2, grad_accum_steps=8, lr=1e-5,
        device='cuda', num_workers=2, seed=SEED, early_stopping=True,
        lr_encoder=1e-6, weight_decay=1e-4, use_ema=True, compute_val_loss=True,
        early_stopping_patience=5, early_stopping_min_delta=.001,
        wandb=False, tensorboard=False)
    print('Checkpoint thử nghiệm:', sorted(str(p) for p in train_output.glob('*.pth')))
    print('Không tự thay checkpoint trên web. Cần đánh giá độc lập bằng ảnh toàn cảnh trước.')
else:
    print('Chưa train. Đặt RUN_CROP_TRAIN=True khi muốn chạy; đây là fine-tune từ COCO, không pretrain từ đầu.')
