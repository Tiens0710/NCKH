"""Generate the standalone Kaggle merge notebook from reviewable Python sources."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def build():
    sources = {name: (ROOT / name).read_text(encoding='utf-8')
               for name in ('prw_pdestre_prepare.py', 'prw_pdestre_train.py')}
    cells = []

    def add(kind, source):
        cell = dict(cell_type=kind, metadata={}, source=source.splitlines(keepends=True), id=f'prw-pdestre-{len(cells)}')
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add('markdown', '''# RF-DETR Medium · PRW + P-DESTRE
Gộp **ảnh nguyên cảnh + bounding box gốc** thành COCO một lớp `person`.

1. Add Input: PRW gốc (`frames/`, `annotations/`, `frame_train.mat`, `frame_test.mat`).
2. Add Input: P-DESTRE **video gốc + TXT**, không chọn bản cropped ROIs.
3. Run All để gộp, thống kê và xem trước box. Mặc định chưa train (`RUN_TRAIN=False`).
4. Sau khi xem box, đặt `RUN_TRAIN=True` để smoke test rồi fine-tune tối đa 5 epoch.

Nguồn: [PRW](https://zheng-lab-anu.github.io/Project/project_prw.html),
[P-DESTRE](https://p-destre.di.ubi.pt/download.html),
[RF-DETR](https://rfdetr.roboflow.com/learn/train/).
P-DESTRE: CC BY-NC-SA 4.0. Dùng dữ liệu theo điều khoản nguồn; không tự động tải/rehost dữ liệu.
Ảnh và nhãn chuyển đổi ở `/kaggle/temp`; output chỉ giữ source code, audit, log và checkpoint.
Đây là fine-tuning detector, không train OSNet hoặc mô hình nhận diện danh tính.
''')
    add('code', '''from pathlib import Path
from datetime import datetime, timezone
import json, os, subprocess, sys, uuid
PROJECT = Path('/kaggle/working/prw-pdestre-code')
PROJECT.mkdir(parents=True, exist_ok=True)
''' + 'SOURCES = ' + repr(sources) + '\n' + '''for name, source in SOURCES.items():
    compile(source, name, 'exec')
    (PROJECT / name).write_text(source, encoding='utf-8')
if str(PROJECT) not in sys.path: sys.path.insert(0, str(PROJECT))
print('Code PRW + P-DESTRE đã sẵn sàng.')
''')
    add('markdown', '''## 1. Cấu hình
PRW giữ nguyên test chính thức; validation lấy các camera/session nguyên vẹn từ train chính thức.
P-DESTRE giữ chung ngày quay với tên file gốc `DD-MM-YYYY-session-clip`; tên khác chia theo toàn video.
Không xáo trộn frame qua các split. Nếu nhiều video cùng phiên quay mà tên không theo mẫu này,
đặt `PDESTRE_GROUPS_JSON` trỏ tới mapping `{"relative/video.mp4": "session-1", ...}` để giữ chung split.
Split P-DESTRE này phục vụ thử nghiệm riêng, không phải protocol 10-fold công bố.
PRW test chính thức có thể chung recording session với train; không gọi đây là test cảnh hoàn toàn mới.
Mặc định P-DESTRE lấy một frame mỗi 30 frame, tối đa 250 frame/video trải đều toàn clip;
số ảnh P-DESTRE train tối đa bằng 50% số ảnh PRW train. Validation/test không bị cân bằng lại.
''')
    add('code', '''PRW_ROOT = None        # Path('/kaggle/input/.../PRW-v16.04.20')
PDESTRE_ROOT = None    # Shared root of original videos and annotation TXT files
PDESTRE_GROUPS_JSON = None  # Optional explicit recording-session map (see above)
PDESTRE_FRAME_BASE = 1  # Verified official dataset.tar sample has labels 1..775 for a 775-frame clip.
PDESTRE_BOX_ORDER = 'xywh'  # Actual archive differs from website's xyhw description; see previews.
PDESTRE_COLUMNS = 26   # Current official TXT schema; other releases require explicit confirmation.
PDESTRE_STRIDE = 30
MAX_FRAMES_PER_VIDEO = 250
PDESTRE_TRAIN_PER_PRW = 0.5
MAX_IMAGE_SIDE = 1280
SEED = 42
RUN_TRAIN = False
EPOCHS = 5
RUN_NAME = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:6]
PREPARED = Path('/kaggle/temp') / ('prw-pdestre-' + RUN_NAME)
OUTPUT = Path('/kaggle/working/prw-pdestre-runs') / RUN_NAME
os.environ['RF_HOME'] = '/kaggle/temp/rfdetr-model-cache'
DATA_READY = PREPARATION_OK = TRAINING_COMPLETED = False
''')
    add('markdown', '## 2. Tìm dữ liệu gốc\nThiếu một nguồn sẽ báo rõ và chờ input; không tạo dataset hay kết quả giả.\n')
    add('code', '''from prw_pdestre_prepare import discover, prepare, preview
try:
    if PRW_ROOT is None or PDESTRE_ROOT is None:
        found_prw, found_pdestre = discover('/kaggle/input', PRW_ROOT, PDESTRE_ROOT)
        PRW_ROOT = Path(PRW_ROOT) if PRW_ROOT is not None else found_prw
        PDESTRE_ROOT = Path(PDESTRE_ROOT) if PDESTRE_ROOT is not None else found_pdestre
    PRW_ROOT, PDESTRE_ROOT = Path(PRW_ROOT), Path(PDESTRE_ROOT)
    if not PRW_ROOT.is_dir() or not PDESTRE_ROOT.is_dir():
        raise FileNotFoundError('Kiểm tra PRW_ROOT và PDESTRE_ROOT.')
    DATA_READY = True
    print('PRW:', PRW_ROOT, '| P-DESTRE:', PDESTRE_ROOT)
except FileNotFoundError as error:
    print('CHỜ INPUT:', error)
    print('Cần PRW nguyên cảnh và P-DESTRE video + TXT. Hiện chưa gộp dữ liệu hoặc train.')
''')
    add('markdown', '''## 3. Chuyển đổi, gộp và kiểm tra nhãn
PRW `[ID,x,y,w,h]`; bản P-DESTRE đã kiểm tra `[frame,ID,x,y,w,h,...]`, frame bắt đầu từ 1.
Trang P-DESTRE mô tả thứ tự/frame khác file thực tế: cấu hình theo release và đối chiếu ảnh vẽ box.
Giữ người PRW có ID -2 và P-DESTRE chưa rõ ID. ID nguồn chỉ là metadata audit, không là lớp detector.
Decoder đi tuần tự, giữ chính xác frame index; chỉ dùng frame có nhãn được cung cấp.
Ảnh resize giữ tỉ lệ với box được scale tương ứng. Ảnh trùng pixel giữa các split sẽ dừng audit.
''')
    add('code', '''if DATA_READY:
    groups = json.loads(Path(PDESTRE_GROUPS_JSON).read_text()) if PDESTRE_GROUPS_JSON else None
    manifest = prepare(PRW_ROOT, PDESTRE_ROOT, PREPARED, seed=SEED,
        pdestre_stride=PDESTRE_STRIDE, max_frames_per_video=MAX_FRAMES_PER_VIDEO,
        pdestre_train_per_prw=PDESTRE_TRAIN_PER_PRW, max_image_side=MAX_IMAGE_SIDE,
        pdestre_frame_base=PDESTRE_FRAME_BASE, pdestre_columns=PDESTRE_COLUMNS,
        session_groups=groups, pdestre_box_order=PDESTRE_BOX_ORDER)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    (OUTPUT / 'dataset-manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    import pandas as pd
    display(pd.DataFrame([{'Split': split, 'Nguồn': source, **stats}
        for split, sources in manifest['splits'].items() for source, stats in sources.items()]))
    preview(PREPARED)
    PREPARATION_OK = True
    print('ĐÃ GỘP:', PREPARED)
    print('Đánh giá từng nguồn:', PREPARED / 'by-source')
else:
    print('CHỜ INPUT: chưa có dữ liệu thật để gộp.')
''')
    add('markdown', '''## 4. Fine-tune tùy chọn · mặc định tắt
Một T4, FP16, batch 2 × accumulation 8, workers=0. Smoke test 8 train/4 validation batch,
sau đó khởi tạo mới từ RF-DETR Medium pretrained để train tối đa 5 epoch.
Lưu checkpoint mỗi epoch, recovery mỗi 15 phút, log và heartbeat. Test không dùng chọn checkpoint.
''')
    add('code', '''if PREPARATION_OK and RUN_TRAIN:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                    'rfdetr[train]==1.11.2'], check=True)
    import queue, threading, time
    def launch(command, logfile):
        messages = queue.Queue()
        process = subprocess.Popen(command, cwd=PROJECT, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1,
            env={**os.environ, 'PYTHONUNBUFFERED': '1', 'OMP_NUM_THREADS': '2'})
        def drain():
            try:
                for line in process.stdout: messages.put(line)
            finally: messages.put(None)
        reader = threading.Thread(target=drain, daemon=True)
        reader.start()
        started = last_progress = time.monotonic()
        try:
            with logfile.open('w', encoding='utf-8') as log:
                while True:
                    try: line = messages.get(timeout=30)
                    except queue.Empty:
                        print(f'HEARTBEAT | elapsed={time.monotonic()-started:.0f}s | '
                              f'no progress={time.monotonic()-last_progress:.0f}s', flush=True)
                        if time.monotonic()-last_progress > 900:
                            raise RuntimeError('15 phút không có tiến độ. Dừng tiến trình; giữ recovery/checkpoint.')
                        continue
                    if line is None: break
                    print(line, end='', flush=True)
                    log.write(line); log.flush()
                    if line.startswith(('START |', 'PROGRESS |', 'METRICS |', 'CHECKPOINT', 'COMPLETE |')):
                        last_progress = time.monotonic()
                if process.wait(): raise RuntimeError(f'Train thất bại; xem {logfile}')
        finally:
            if process.poll() is None:
                process.terminate()
                try: process.wait(timeout=15)
                except subprocess.TimeoutExpired: process.kill(); process.wait()
            process.stdout.close()
            reader.join(timeout=2)
    command = [sys.executable, '-u', str(PROJECT / 'prw_pdestre_train.py'), '--data', str(PREPARED)]
    launch(command + ['--output', str(OUTPUT / 'smoke'), '--smoke'], OUTPUT / 'smoke.log')
    print('SMOKE PASSED. Khởi tạo lại model pretrained cho lượt fine-tune đầy đủ.')
    launch(command + ['--output', str(OUTPUT / 'finetune'), '--epochs', str(EPOCHS)], OUTPUT / 'train.log')
    TRAINING_COMPLETED = True
else:
    print('Chỉ gộp dữ liệu. Đặt RUN_TRAIN=True khi sẵn sàng fine-tune trên GPU.')
''')
    add('markdown', '## 5. Kết quả và lưu checkpoint\nĐiểm validation không thay thế kết quả test PRW/P-DESTRE riêng. Tải weights hoặc Save Version riêng tư trước khi tắt phiên.\n')
    add('code', '''if TRAINING_COMPLETED:
    import matplotlib.pyplot as plt
    from IPython.display import FileLink, display
    run = OUTPUT / 'finetune'
    display(json.loads((run / 'completed.json').read_text()))
    history = json.loads((run / 'validation-history.json').read_text())
    rows = [{'Epoch': row['completed_epoch'], **{key: row[key] for key in
        ('val/precision', 'val/recall', 'val/F1', 'val/mAP_50_95') if key in row}} for row in history]
    table = pd.DataFrame(rows).set_index('Epoch')
    display(table)
    if len(table.columns):
        axis = table.plot(marker='o', ylim=(0, 1.02), title='PRW + P-DESTRE: validation')
        axis.set_ylabel('Score'); axis.grid(alpha=.2)
        plt.tight_layout(); plt.savefig(run / 'validation.png', dpi=160); plt.show()
    print('Checkpoint đã kiểm tra:')
    for entry in json.loads((run / 'checkpoints.json').read_text()):
        print(entry['file'], '| bytes:', entry['bytes'], '| SHA256:', entry['sha256'])
        display(FileLink(str(run / entry['file'])))
    display(FileLink(str(run / 'completed.json')))
    print('Test chưa chạy. Các view theo nguồn được giữ riêng trong PREPARED/by-source.')
elif PREPARATION_OK:
    print('Đã gộp + audit + xem trước box. Chưa train; chưa có checkpoint mới.')
else:
    print('Chưa có dataset đã gộp. Cần gắn hai nguồn dữ liệu gốc trước.')
''')
    notebook = dict(nbformat=4, nbformat_minor=5, cells=cells,
        metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3')))
    path = ROOT / 'rfdetr_prw_pdestre_finetune.ipynb'
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding='utf-8')
    print(path)
    return path


if __name__ == '__main__':
    build()
