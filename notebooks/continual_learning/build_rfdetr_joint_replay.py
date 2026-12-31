import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
script = (root / 'notebooks/continual_learning/rfdetr_joint_replay.py').read_text(encoding='utf-8')
cells = []
clothing = '--lv-mhp-clothing' in sys.argv[1:]
stage1 = '--lv-mhp-stage1' in sys.argv[1:]
pilot = stage1 or clothing or '--lv-mhp' in sys.argv[1:]
def add(kind, source):
    cell = dict(cell_type=kind, id=f'joint-replay-{len(cells)}', metadata={}, source=source.splitlines(keepends=True))
    if kind == 'code':
        cell.update(execution_count=None, outputs=[])
    cells.append(cell)

add('markdown', """# RF-DETR Medium · LV-MHP v1

Lượt thử dùng mask chính thức của LV-MHP v1 để tạo box người, mặt, áo và quần/váy.
Dùng danh sách test chính thức. Lọc ảnh trùng chính xác khỏi train/validation rồi chia theo seed 42.
Ảnh hỏng được ghi vào rejected-images.json và bỏ qua trước khi train.
Xem nguồn và điều khoản tại https://lv-mhp.github.io/dataset và https://lv-mhp.github.io/#license.
""" if pilot else """# RF-DETR Medium · Train chung và học tiếp với replay

Gắn một Kaggle Dataset COCO có box người, mặt, áo và quần. Mỗi split có ảnh và `_annotations.coco.json`.
Gắn checkpoint RF-DETR Medium một lớp `person` từ lượt trước. Notebook tự dò hai đầu vào hoặc nhận đường dẫn ở cell cấu hình.
Lượt kiểm tra đầu vào chạy được trên CPU. Đặt `RUN_TRAIN = True` và bật GPU để train sau khi kiểm tra đạt.
""")
add('code', """from pathlib import Path

DATASET = None  # Hoặc Path('/kaggle/input/.../dataset')
PERSON_WEIGHTS = None  # Hoặc Path('/kaggle/input/.../finetune/checkpoint_best_total.pth')
OUTPUT = Path('/kaggle/working/rfdetr-joint-replay')
EPOCHS = 10
REPLAY_FRACTION = 0.25
EXPORT_ONNX = False
RUN_TRAIN = False
JOINT_ONLY = False
DOWNLOAD_LV_MHP = False
""" if not pilot else """from pathlib import Path

DATASET = Path('/kaggle/temp/lv-mhp-coco')
PERSON_WEIGHTS = None
OUTPUT = Path('/kaggle/working/rfdetr-lv-mhp-pilot')
EPOCHS = 2
REPLAY_FRACTION = 0.25
EXPORT_ONNX = False
RUN_TRAIN = True
JOINT_ONLY = True
DOWNLOAD_LV_MHP = True
""".replace('EPOCHS = 2', 'EPOCHS = 5' if clothing else 'EPOCHS = 2'))
if clothing:
    add('code', """JOINT_WEIGHTS = next(Path('/kaggle/input').rglob(
    'rfdetr-lv-mhp-pilot/joint/checkpoint_best_total.pth'))
print('LV-MHP initialization', JOINT_WEIGHTS, flush=True)
""")
if stage1:
    add('markdown', """## Stage 1 · Học bốn lớp từ checkpoint PRW + P-DESTRE
Lưu W0 sau khi mở rộng đầu phân lớp. Lưu W1 theo validation LV-MHP.
Hai file này là đầu vào cho thí nghiệm SVD ở Stage 2.
""")
    add('code', '''STAGE1 = True
OUTPUT = Path('/kaggle/working/rfdetr-svr-stage1')
EPOCHS = 2
PERSON_WEIGHTS = next(Path('/kaggle/input').rglob(
    '20261216-133533-2e2bed/finetune/checkpoint_best_total.pth'), None)
if PERSON_WEIGHTS is None:
    raise FileNotFoundError('Attach PRW + P-DESTRE Epoch Milestone version 2 output.')
print('STAGE 1 | checkpoint nguồn:', PERSON_WEIGHTS, flush=True)
''')
color_source = (root / 'backend/ai/clothing/clothing_colors.py').read_text(encoding='utf-8')
embedded = '\n'.join(
    name + ' = (\n' + '\n'.join(repr(line) for line in source.splitlines(keepends=True)) + '\n)'
    for name, source in (('SOURCE', script), ('COLORS', color_source),
                         ('CONVERTER', (root / 'notebooks/continual_learning/prepare_lv_mhp_v1.py').read_text(encoding='utf-8')))
)
add('code', embedded + """
SCRIPT = Path('/kaggle/working/rfdetr_joint_replay.py')
SCRIPT.write_text(SOURCE, encoding='utf-8')
COLORS_PATH = SCRIPT.parent / 'backend' / 'ai' / 'clothing_colors.py'
COLORS_PATH.parent.mkdir(parents=True, exist_ok=True)
COLORS_PATH.write_text(COLORS, encoding='utf-8')
CONVERTER_PATH = SCRIPT.with_name('prepare_lv_mhp_v1.py')
CONVERTER_PATH.write_text(CONVERTER, encoding='utf-8')
""")
add('code', """import json
import subprocess
import sys

if DOWNLOAD_LV_MHP:
    from zipfile import is_zipfile

    archive = next(Path('/kaggle/input').rglob('LV-MHP-v1.zip'), None)
    if archive is None:
        extracted = next(Path('/kaggle/input').rglob('LV-MHP-v1/train_list.txt'), None)
        if extracted is not None:
            archive = extracted.parent.parent
    if archive is None:
        archive = Path('/kaggle/temp/LV-MHP-v1.zip')
        archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        # Only the temporary download path is writable. Mounted inputs are read-only.
        temporary = archive.with_suffix('.download')
        print('Đang tải LV-MHP v1 từ nguồn chính thức', flush=True)
        subprocess.run(['curl', '-fSL', '--retry', '3', '--max-time', '600',
                        'https://drive.usercontent.google.com/download?id=1hTS8QJBuGdcppFAr_bvW2tsD9hW_ptr5&export=download&confirm=t',
                        '-o', str(temporary)], check=True)
        if not is_zipfile(temporary):
            raise ValueError('LV-MHP download did not return a ZIP archive. Attach the original ZIP as an input.')
        temporary.rename(archive)
    if not archive.is_dir() and not is_zipfile(archive):
        raise ValueError(f'Invalid LV-MHP ZIP input at {archive}')
    if not DATASET.exists():
        subprocess.run([sys.executable, '-u', str(CONVERTER_PATH), str(archive), str(DATASET)], check=True)
    rejected = {split: json.loads((DATASET / split / 'rejected-images.json').read_text(encoding='utf-8'))
                for split in ('train', 'valid', 'test')}
    Path('/kaggle/working/rejected-images.json').write_text(json.dumps(rejected, indent=2), encoding='utf-8')

input_root = Path('/kaggle/input')
annotation_file = '_annotations.coco.json'
checkpoint_name = 'checkpoint_best_total.pth'
dataset_candidates = sorted({
    path.parent.parent for path in input_root.rglob(f'train/{annotation_file}')
    if all((path.parent.parent / split / annotation_file).is_file() for split in ('valid', 'test'))
}) if DATASET is None else [Path(DATASET)]
checkpoint_candidates = sorted({
    path for path in input_root.rglob(f'finetune/{checkpoint_name}')
    if 'prw-pdestre-runs' in path.parts
}) if PERSON_WEIGHTS is None else [Path(PERSON_WEIGHTS)]
qualified = []
issues = []
for candidate in dataset_candidates:
    audit = subprocess.run([sys.executable, '-u', str(SCRIPT), str(candidate), '--audit-only'],
                           capture_output=True, text=True)
    if audit.returncode == 0:
        qualified.append(candidate)
        print(audit.stdout, end='')
    else:
        issues.append(f'{candidate}: {audit.stderr.strip().splitlines()[-1]}')

checkpoint_candidates = [path for path in checkpoint_candidates if path.is_file()]
if len(qualified) != 1:
    issues.append('Gắn một bộ COCO đủ box person, face, upper_clothing, lower_clothing. '
                  'Nếu có nhiều bộ hợp lệ, đặt DATASET trỏ đến bộ cần dùng.')
if not JOINT_ONLY and len(checkpoint_candidates) != 1:
    issues.append('Đặt PERSON_WEIGHTS trỏ đến một checkpoint_best_total.pth đã train lớp person.')
requires_checkpoint = not JOINT_ONLY or globals().get('STAGE1', False)
ready = len(qualified) == 1 and (not requires_checkpoint or len(checkpoint_candidates) == 1)
status = {
    'status': 'ready' if ready else 'waiting_for_input',
    'valid_datasets': [str(path) for path in qualified],
    'checkpoint_candidates': [str(path) for path in checkpoint_candidates],
    'issues': issues,
    'train_requested': RUN_TRAIN,
}
status_path = Path('/kaggle/working/input-check.json')
status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding='utf-8')
print(status_path.read_text(encoding='utf-8'))
if RUN_TRAIN:
    if not ready:
        raise RuntimeError('Thiếu input hợp lệ. Xem input-check.json.')
    subprocess.run([sys.executable, '-m', 'pip', 'install', 'rfdetr[train]==1.11.2', 'pycocotools',
                    'scikit-learn'], check=True)
    command = [sys.executable, '-u', str(SCRIPT), str(qualified[0])]
    if JOINT_ONLY:
        command.append('--joint-only')
    if globals().get('STAGE1', False):
        command.append('--stage1')
    if globals().get('JOINT_WEIGHTS') is not None:
        command.extend(['--joint-weights', str(JOINT_WEIGHTS)])
    if len(checkpoint_candidates) == 1:
        command.extend(['--person-weights', str(checkpoint_candidates[0])])
    subprocess.run(command + ['--output', str(OUTPUT), '--epochs', str(EPOCHS),
                              '--replay-fraction', str(REPLAY_FRACTION)], check=True)
""")
add('code', """import json
import pandas as pd
from IPython.display import FileLink, display

for filename in ('validation-comparison.json', 'test-selected.json'):
    path = OUTPUT / filename
    if not path.is_file():
        continue
    report = json.loads(path.read_text(encoding='utf-8'))
    variants = report if filename.startswith('validation') else {'test': report}
    rows = []
    for variant, domains in variants.items():
        if variant == 'selected':
            print('Checkpoint được chọn:', domains)
            continue
        for domain, classes in domains.items():
            for name, values in classes.items():
                rows.append({'model': variant, 'domain': domain, 'class': name, **values})
    display(pd.DataFrame(rows))
    accuracy = pd.DataFrame(rows).reindex(columns=[
        'model', 'domain', 'class', 'frame_accuracy', 'frame_balanced_accuracy',
        'frame_always_present_accuracy', 'frame_tp', 'frame_tn', 'frame_fp', 'frame_fn',
    ])
    if accuracy['frame_accuracy'].notna().any():
        print('Frame Accuracy · Có/không có đối tượng trong ảnh · Confidence ≥ 0,50')
        display(accuracy.style.format({
            'frame_accuracy': '{:.2%}', 'frame_balanced_accuracy': '{:.2%}',
            'frame_always_present_accuracy': '{:.2%}',
        }, na_rep='—'))
    display(FileLink(str(path)))
""")
add('code', """if EXPORT_ONNX:
    import json
    from rfdetr import RFDETR

    subprocess.run([sys.executable, '-m', 'pip', 'install', 'rfdetr[onnx]==1.11.2'], check=True)
    report = json.loads((OUTPUT / 'validation-comparison.json').read_text(encoding='utf-8'))
    checkpoint = (JOINT_WEIGHTS if report['selected'] == 'initial_joint'
                  else OUTPUT / report['selected'] / 'checkpoint_best_total.pth')
    model = RFDETR.from_checkpoint(checkpoint, device='cpu')
    exported = model.export(output_dir=str(OUTPUT / 'export'), format='onnx')
    display(FileLink(str(exported)))
""")
n = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(
    display_name='Python 3', language='python', name='python3')), cells=cells)
filename = ('rfdetr_svr_stage1.ipynb' if stage1 else
            'rfdetr_lv_mhp_clothing.ipynb' if clothing else
            'rfdetr_lv_mhp_pilot.ipynb' if pilot else 'rfdetr_joint_replay.ipynb')
(root / 'notebooks/continual_learning' / filename).write_text(json.dumps(n, ensure_ascii=False, indent=1), encoding='utf-8')
