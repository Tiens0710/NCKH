"""Build a self-contained Kaggle notebook for RF-DETR SVR Stage 2."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
run = sys.argv[1] if len(sys.argv) > 1 else "joint"
balanced = run == "color" and "--balanced" in sys.argv[2:]
if run not in ("joint", "face", "color"):
    raise ValueError("Expected joint, face or color")
stage1 = json.loads((ROOT / "rfdetr_svr_stage1_30_epochs.ipynb").read_text(encoding="utf-8"))
conversion = "".join(stage1["cells"][5]["source"]).split("input_root = Path('/kaggle/input')", 1)[0]
files = {
    name: ((ROOT.parent / "people" if name == "prw_pdestre_prepare.py" else ROOT) / name).read_text(encoding="utf-8")
    for name in ("rfdetr_svr_stage2.py", "rfdetr_joint_replay.py", "prepare_lv_mhp_v1.py", "prw_pdestre_prepare.py")
}
if run != "joint":
    files["rfdetr_domain_sequence.py"] = (ROOT / "rfdetr_domain_sequence.py").read_text(encoding="utf-8")
if run == "color":
    files["prepare_cfpd_color.py"] = (ROOT.parent / "clothing/prepare_cfpd_color.py").read_text(encoding="utf-8")
if balanced:
    files["report_cfpd_balanced.py"] = (ROOT.parent / "clothing/report_cfpd_balanced.py").read_text(encoding="utf-8")
cells = []


def add(kind, source):
    cell = dict(cell_type=kind, id=f"svr-stage2-{len(cells)}", metadata={},
                source=source.splitlines(keepends=True))
    if kind == "code":
        compile(source, cell["id"], "exec")
        cell.update(execution_count=None, outputs=[])
    cells.append(cell)


add("markdown", """# RF-DETR Medium | SVR Stage 2

Use W0 and W1 from Stage 1 (30 epochs on LV-MHP). Apply truncated SVD to
the updates of the linear layers, and train only their sigmoid gates.
Use LV-MHP and 10% of each old-domain training split for rehearsal.
Compare Stage 1 and Stage 2 on PRW, P-DESTRE and LV-MHP.
Checkpoint selection uses validation. The held-out test splits are evaluated at the end.

[SVR paper](https://arxiv.org/html/2601.18266v1#S3)
""" if run == "joint" else f"""# RF-DETR Medium | {run.title()} continual learning

Stage 1 fine-tunes the new task. Stage 2 learns SVD gates with replay.
The previous tasks provide 10% of training images to the replay memory and
a separate 10% of validation images for checkpoint comparison.
Color requires reviewed garment color bounding boxes in COCO format.
""")
add("code", f"ROUND = {run!r}\nBALANCED = {balanced!r}\n" + """from pathlib import Path

EPOCHS = 30
SVD_RANK = 64
REPLAY_FRACTION = 0.10
WORK = Path('/kaggle/working')
TEMP = Path('/kaggle/temp')
DATASET = TEMP / 'lv-mhp-coco'
OLD_DATASET = TEMP / 'prw-pdestre-coco'
OUTPUT = WORK / ('rfdetr-svr-stage2' if ROUND == 'joint' else f'rfdetr-svr-{ROUND}')
COLOR_DATASET = None  # Set a mounted COCO directory with upper_<color> / lower_<color> categories.
DOWNLOAD_LV_MHP = True
TEMP.mkdir(exist_ok=True)
""")
add("code", f"FILES = {files!r}\n" + """CODE = TEMP / 'rfdetr-svr-code'
CODE.mkdir(exist_ok=True)
for name, content in FILES.items():
    (CODE / name).write_text(content, encoding='utf-8')
CONVERTER_PATH = CODE / 'prepare_lv_mhp_v1.py'
""")
add("code", """import subprocess
import sys

input_root = Path('/kaggle/input')
checkpoints = list(input_root.rglob('rfdetr-svr-stage1/joint/checkpoint_best_total.pth'))
if len(checkpoints) != 1:
    raise RuntimeError(f'Attach the Stage 1 30-epoch output. Found: {checkpoints}')
w1 = checkpoints[0]
w0 = w1.parents[1] / 'stage1-w0.pth'
if not w0.is_file():
    raise FileNotFoundError(w0)
print('Stage 1 input verified:', w0, w1, flush=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', 'rfdetr[train]==1.11.2',
                'pycocotools'], check=True)
""" if run == "joint" else """import subprocess
import sys

input_root = Path('/kaggle/input')
pattern = ('20261216-133533-2e2bed/finetune/checkpoint_best_total.pth' if ROUND == 'face'
           else 'rfdetr-svr-face/checkpoint_best.pth')
checkpoints = list(input_root.rglob(pattern))
if len(checkpoints) != 1:
    raise RuntimeError(f'Expected exactly one predecessor checkpoint ({pattern}): {checkpoints}')
predecessor = checkpoints[0]
print('Predecessor:', predecessor, flush=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', 'rfdetr[train]==1.11.2',
                'pycocotools'], check=True)
""")
add("code", conversion)
add("code", """sys.path.insert(0, str(CODE))
from prw_pdestre_prepare import discover, prepare

if not (OLD_DATASET / 'dataset-manifest.json').is_file():
    prw, pdestre = discover(input_root)
    print('Preparing previous domains:', prw, pdestre, flush=True)
    prepare(prw, pdestre, OLD_DATASET, seed=42)
subprocess.run([
    sys.executable, '-u', str(CODE / 'rfdetr_svr_stage2.py'),
    '--new', str(DATASET), '--old', str(OLD_DATASET), '--w0', str(w0), '--w1', str(w1),
    '--output', str(OUTPUT), '--replay', str(TEMP / 'svr-replay'),
    '--epochs', str(EPOCHS), '--rank', str(SVD_RANK), '--fraction', str(REPLAY_FRACTION),
], check=True)
""" if run == "joint" else """sys.path.insert(0, str(CODE))
from prw_pdestre_prepare import discover, prepare

if ROUND == 'color' and COLOR_DATASET is None:
    import hashlib
    subprocess.run([sys.executable, '-m', 'pip', 'install', 'h5py'], check=True)
    from prepare_cfpd_color import convert
    COLOR_DATASET = TEMP / 'cfpd-coco'
    if not (COLOR_DATASET / 'test' / '_annotations.coco.json').is_file():
        archive = TEMP / 'CFPD.zip'
        subprocess.run(['curl', '-fsSL', '--retry', '3', '--max-time', '600',
                        'https://drive.usercontent.google.com/download?id=0BwIcx4kBjPrcTzlQYi1VbmthVVU&export=download&confirm=t',
                        '-o', str(archive)], check=True)
        with archive.open('rb') as stream:
            print('CFPD archive SHA256:', hashlib.file_digest(stream, 'sha256').hexdigest(), flush=True)
        convert(archive, COLOR_DATASET)
if not (OLD_DATASET / 'dataset-manifest.json').is_file():
    prw, pdestre = discover(input_root)
    print('Preparing People:', prw, pdestre, flush=True)
    prepare(prw, pdestre, OLD_DATASET, seed=42)
command = [
    sys.executable, '-u', str(CODE / 'rfdetr_domain_sequence.py'), ROUND,
    '--people', str(OLD_DATASET), '--face', str(DATASET), '--checkpoint', str(predecessor),
    '--output', str(OUTPUT), '--workspace', str(TEMP / f'svr-{ROUND}-data'),
    '--epochs', str(EPOCHS), '--rank', str(SVD_RANK), '--fraction', str(REPLAY_FRACTION),
]
if ROUND == 'color':
    command.extend(['--color', str(COLOR_DATASET)])
if BALANCED:
    original, = input_root.rglob('rfdetr-svr-color/checkpoint_best.pth')
    command.append('--balance-color')
subprocess.run(command, check=True)
""")
add("code", """import pandas as pd
from IPython.display import display

report = json.loads((OUTPUT / 'comparison.json').read_text(encoding='utf-8'))
rows = [
    {'stage': stage, 'dataset': dataset, 'class': name,
     **{key: scores[key] for key in ('ap50', 'ap50_95', 'frame_accuracy')}}
    for stage in ('stage_1', 'stage_2')
    for dataset, classes in report[f'{stage}_test'].items()
    for name, scores in classes.items()
]
display(pd.DataFrame(rows))
print('Selected on validation:', report['selected_on_validation'])
""" if run == "joint" else """import pandas as pd
from IPython.display import display

summary = json.loads((OUTPUT / 'summary.json').read_text(encoding='utf-8'))
reports = dict(summary['validation'])
if 'held_out_test' in summary:
    reports['held_out_test'] = summary['held_out_test']
display(pd.DataFrame([
    {'checkpoint': checkpoint, 'domain': domain, 'class': name,
     **{key: metric[key] for key in ('ap50', 'ap50_95', 'box_precision', 'box_recall', 'box_f1')}}
    for checkpoint, report in reports.items()
    for domain, classes in report.items()
    for name, metric in classes.items()
]))
print('Selected on validation:', summary['selected'])
""")

if balanced:
    add("code", """from report_cfpd_balanced import report
from IPython.display import Image, display

report(COLOR_DATASET, original, OUTPUT / 'checkpoint_best.pth', OUTPUT)
display(Image(filename=str(OUTPUT / 'color-comparison.png')))
""")

stage1["cells"] = cells
filename = "rfdetr_svr_color_balanced.ipynb" if balanced else (
    "rfdetr_svr_stage2.ipynb" if run == "joint" else f"rfdetr_svr_{run}.ipynb")
destination = ROOT / filename
destination.write_text(json.dumps(stage1, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
