"""Generate the standalone Kaggle merge notebook from reviewable Python sources."""
import base64
import json
import textwrap
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def build(output_path=None, *, epochs=10, early_stop_start=None):
    stop_start = min(5, epochs) if early_stop_start is None else early_stop_start
    if not 2 <= epochs <= 100 or not 1 <= stop_start <= epochs:
        raise ValueError('Use 2–100 epochs and an early stopping start within that range.')
    sources = {name: (ROOT / name).read_text(encoding='utf-8')
               for name in ('prw_pdestre_prepare.py', 'prw_pdestre_train.py')}

    # Kaggle's editor truncates very long physical lines. Embed compressed
    # source as short adjacent string chunks so importing the notebook cannot
    # silently cut the loader halfway through a Python literal.
    embedded_sources = ['SOURCES_B64 = {']
    for name, source in sources.items():
        encoded = base64.b64encode(zlib.compress(source.encode('utf-8'), level=9)).decode('ascii')
        embedded_sources.append(f'    {name!r}: (')
        embedded_sources.extend(f'        {chunk!r}' for chunk in textwrap.wrap(encoded, 500))
        embedded_sources.append('    ),')
    embedded_sources.append('}')
    embedded_sources.append('SOURCES = {name: zlib.decompress(base64.b64decode(payload)).decode("utf-8")')
    embedded_sources.append('           for name, payload in SOURCES_B64.items()}')
    embedded_source = '\n'.join(embedded_sources)
    cells = []

    def add(kind, source):
        cell = dict(cell_type=kind, metadata={}, source=source.splitlines(keepends=True), id=f'prw-pdestre-{len(cells)}')
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add('markdown', '''# RF-DETR Medium · PRW + P-DESTRE pilot
Fine-tune detector người từ trọng số RF-DETR Medium COCO pretrained trên **ảnh nguyên cảnh có bounding box**.

1. PRW gốc được gắn làm Kaggle Input (`frames/`, `annotations/`, hai file `frame_*.mat`).
2. P-DESTRE tự dò `hiep_dataset`: dùng ảnh toàn khung trong `images/<video>/frames/` và nhãn
   `images/<video>/annotations.json`; bỏ qua các thư mục ảnh crop theo ID. Có thể thay bằng pilot COCO
   đã chuẩn bị hoặc video + TXT gốc nếu cần.
3. Sau khi gắn hai dataset, Run All sẽ gộp dữ liệu, kiểm tra bounding box và fine-tune từ trọng số RF-DETR Medium pretrained.
4. Ghi Precision, Recall, F1 và mAP trên validation; checkpoint detection tốt nhất chọn theo mAP.
5. Ghi Frame Accuracy có/không có người ở ngưỡng confidence cố định và điểm mốc nếu luôn đoán có người.

Nguồn: [PRW](https://zheng-lab-anu.github.io/Project/project_prw.html),
[P-DESTRE](https://p-destre.di.ubi.pt/download.html),
[RF-DETR](https://rfdetr.roboflow.com/learn/train/).
P-DESTRE: CC BY-NC-SA 4.0. Dùng phi thương mại, ghi nguồn và giữ cùng giấy phép với bản chuyển đổi.
Loader lấy box người từ frame gốc; ID theo dõi không được dùng làm lớp detector. Không công khai dataset/checkpoint.
Ảnh hợp nhất được lưu tạm ở `/kaggle/temp`; output lưu log, audit và checkpoint.
Đây là fine-tuning detector, không train OSNet hoặc mô hình nhận diện danh tính.
''')
    add('code', '''from pathlib import Path
from datetime import datetime, timezone
import base64, json, os, subprocess, sys, uuid, zipfile, zlib
PROJECT = Path('/kaggle/working/prw-pdestre-code')
PROJECT.mkdir(parents=True, exist_ok=True)
pilot_archives = list(Path('/kaggle/input').rglob('pdestre-pilot-input.zip'))
if len(pilot_archives) > 1:
    raise RuntimeError('Attach only one P-DESTRE pilot input archive.')
pilot_root = Path('/kaggle/temp/pdestre-pilot-input').resolve()
if pilot_archives:
    marker = pilot_root / 'p-destre-pilot-manifest.json'
    if not marker.is_file():
        pilot_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(pilot_archives[0]) as archive:
            for member in archive.infolist():
                target = (pilot_root / member.filename).resolve()
                if not target.is_relative_to(pilot_root):
                    raise RuntimeError('Unsafe path in P-DESTRE pilot archive.')
            archive.extractall(pilot_root)
print('P-DESTRE pilot input:', pilot_root if pilot_archives else 'searching Kaggle inputs')
PDESTRE_PILOT_ROOT = pilot_root if pilot_archives else None
''' + embedded_source + '\n' + '''for name, source in SOURCES.items():
    compile(source, name, 'exec')
    (PROJECT / name).write_text(source, encoding='utf-8')
if str(PROJECT) not in sys.path: sys.path.insert(0, str(PROJECT))
print('Code PRW + P-DESTRE đã sẵn sàng.')
''')
    add('markdown', f'''## 1. Cấu hình
PRW giữ nguyên test chính thức; validation lấy camera/session nguyên vẹn từ train chính thức.
P-DESTRE HIEP được chia theo video; tối đa 250 frame đã gắn nhãn/video, lấy đều từ đầu đến cuối.
Split P-DESTRE này là thử nghiệm riêng, không phải protocol 10-fold công bố.
PRW test chính thức có thể chung recording session với train; không gọi đây là test cảnh hoàn toàn mới.
P-DESTRE train bị giới hạn tối đa 50% số ảnh PRW train; validation/test giữ nguyên.

Fine-tune tối đa {epochs} epoch từ trọng số RF-DETR Medium pretrained. Giữ nguyên phiên bản
dataset, seed và cách lấy mẫu để so sánh cùng tập validation.
Learning rate khởi động trong 0,2 epoch, rồi giảm theo cosine xuống 10% mức đỉnh nếu chạy đủ lịch.
Mức đỉnh là 1e-4 cho phần detector và 1e-5 cho encoder. Lượt chính dùng một GPU,
FP16 và batch 2 tích lũy qua 8 microbatch. Dừng sớm theo EMA mAP từ epoch 5.
''')
    add('code', '''PRW_ROOT = None        # Path('/kaggle/input/.../PRW-v16.04.20')
PDESTRE_ROOT = None    # Auto-detect hiep_dataset, prepared pilot COCO, or original videos + TXT
PDESTRE_GROUPS_JSON = None  # Only for raw P-DESTRE releases with nonstandard session names
PDESTRE_FRAME_BASE = 1  # Verified official dataset.tar sample has labels 1..775 for a 775-frame clip.
PDESTRE_BOX_ORDER = 'xywh'  # Actual archive differs from website's xyhw description; see previews.
PDESTRE_COLUMNS = 26   # Current official TXT schema; other releases require explicit confirmation.
PDESTRE_STRIDE = 30   # Chỉ dùng với video + TXT gốc; hiep_dataset dùng các frame đã gắn nhãn.
MAX_FRAMES_PER_VIDEO = 250  # HIEP: lấy đều tối đa 250 frame có nhãn mỗi video.
PDESTRE_TRAIN_PER_PRW = 0.5
MAX_IMAGE_SIDE = 1280
SEED = 42
RUN_TRAIN = True
EPOCHS = __EPOCHS__
EARLY_STOP_START_EPOCH = __STOP_START__
FRAME_CONFIDENCE = 0.50  # Ngưỡng cố định cho Frame Accuracy trên validation.
CHECKPOINT_EPOCH = 2  # Mốc lưu riêng trong lượt fine-tune.
SAVE_CHECKPOINTS_TO_DRIVE = True
DRIVE_BACKUP_ROOT = 'gdrive:RF-DETR-checkpoints'
if CHECKPOINT_EPOCH is not None and not 1 <= CHECKPOINT_EPOCH <= EPOCHS:
    raise ValueError('CHECKPOINT_EPOCH must be between 1 and EPOCHS.')
RUN_NAME = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:6]
PREPARED = Path('/kaggle/temp') / ('prw-pdestre-' + RUN_NAME)
OUTPUT = Path('/kaggle/working/prw-pdestre-runs') / RUN_NAME
os.environ['RF_HOME'] = '/kaggle/temp/rfdetr-model-cache'
DATA_READY = PREPARATION_OK = TRAINING_COMPLETED = False
'''.replace('__EPOCHS__', str(epochs)).replace('__STOP_START__', str(stop_start)))
    add('markdown', '''## 2. Kiểm tra input trước khi chạy
Trước khi chuyển đổi, notebook liệt kê các dataset đã mount và kiểm tra PRW có đủ
`frame_train.mat`, `frame_test.mat`, `frames/`, `annotations/`. Nếu Kaggle không mount
đúng dataset, output sẽ nói rõ cần gắn input nào và đường dẫn thư mục cần chọn.
PRW gốc và `pdestre_filtered/processed/processed/hiep_dataset` được dò tự động trong
`/kaggle/input`. Loader dùng ảnh toàn khung + JSON bounding box của HIEP, không dùng
thư mục ảnh crop Re-ID. Thiếu một nguồn thì các cell train sẽ không chạy.
''')
    add('code', '''from prw_pdestre_prepare import discover, prepare, preview
input_diagnostics = {'input_root': '/kaggle/input', 'mounts': [], 'prw_mat_files': []}
try:
    if PDESTRE_ROOT is None and PDESTRE_PILOT_ROOT is not None:
        PDESTRE_ROOT = PDESTRE_PILOT_ROOT
    if PRW_ROOT is None or PDESTRE_ROOT is None:
        found_prw, found_pdestre = discover('/kaggle/input', PRW_ROOT, PDESTRE_ROOT,
                                            diagnostics=input_diagnostics)
        PRW_ROOT = Path(PRW_ROOT) if PRW_ROOT is not None else found_prw
        PDESTRE_ROOT = Path(PDESTRE_ROOT) if PDESTRE_ROOT is not None else found_pdestre
    PRW_ROOT, PDESTRE_ROOT = Path(PRW_ROOT), Path(PDESTRE_ROOT)
    if not PRW_ROOT.is_dir() or not PDESTRE_ROOT.is_dir():
        raise FileNotFoundError('Kiểm tra PRW_ROOT và PDESTRE_ROOT.')
    DATA_READY = True
    print('PRW:', PRW_ROOT, '| P-DESTRE:', PDESTRE_ROOT)
except FileNotFoundError as error:
    print('INPUT CHƯA SẴN SÀNG:', error)
    print('Kaggle input mounts:', input_diagnostics.get('mounts', []))
    print('PRW-like MAT files:', input_diagnostics.get('prw_mat_files', [])[:12])
    print('Cách khắc phục: bên phải mở Input → Add Input → thêm PRW gốc và P-DESTRE.')
    print('PRW_ROOT phải trỏ đúng thư mục chứa frame_train.mat, frame_test.mat, frames/ và annotations/.')
    if RUN_TRAIN:
        raise
''')
    add('markdown', '''## 3. Chuyển đổi, gộp và kiểm tra nhãn
PRW `[ID,x,y,w,h]`; P-DESTRE HIEP dùng ảnh nguyên cảnh và `annotations.json` với box `[x1,y1,x2,y2]`.
Loader chuyển xyxy sang COCO xywh, đối chiếu frame index với tên ảnh, và bỏ qua ảnh crop theo ID.
Clip thiếu thư mục ảnh hoặc frame thiếu ảnh tương ứng sẽ được ghi log và bỏ qua.
ID theo dõi trong JSON không được dùng làm lớp detector. Pilot COCO và video + TXT gốc vẫn được hỗ trợ.
Với video gốc, decoder đọc tuần tự để giữ đúng frame index.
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
    add('markdown', '''## 4. Fine-tune và theo dõi chỉ số
Một T4, FP16, batch 2 × accumulation 8, workers=0. Notebook chạy thử 8 batch train và 4 batch
validation, rồi tải trọng số RF-DETR Medium pretrained để bắt đầu lượt fine-tune chính.
Từ `EARLY_STOP_START_EPOCH`, theo dõi EMA mAP@0.50:0.95 để dừng sớm nếu hai epoch
validation liên tiếp sau đó không tăng đủ 0,001. Mặc định có thể dừng sớm nhất sau epoch 7.
RF-DETR ghi Precision, Recall, F1 tại IoU 0.5 và COCO mAP. Chọn checkpoint phát hiện người theo
validation mAP@0.5:0.95; không dùng test để chọn model.
Frame Accuracy là tỷ lệ ảnh đoán đúng có/không có người. Một ảnh được dự đoán có người
khi có ít nhất một box lớp person đạt `FRAME_CONFIDENCE`. Chỉ số này đo ở cấp ảnh.
Lưu checkpoint mới nhất sau mỗi epoch, giữ mốc riêng và recovery mỗi 15 phút.
Ở cuối `CHECKPOINT_EPOCH`, checkpoint mang tên `milestone-epoch-N.ckpt`. Khi log hiện
`CHECKPOINT MILESTONE SAVED`, file đã được xác minh và có thể tải từ Output của phiên.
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
    command = [sys.executable, '-u', str(PROJECT / 'prw_pdestre_train.py'), '--data', str(PREPARED),
               '--frame-confidence', str(FRAME_CONFIDENCE)]
    launch(command + ['--output', str(OUTPUT / 'smoke'), '--smoke'], OUTPUT / 'smoke.log')
    print('SMOKE PASSED. Khởi tạo lại model pretrained cho lượt fine-tune đầy đủ.')
    train_command = command + ['--output', str(OUTPUT / 'finetune'), '--epochs', str(EPOCHS),
                               '--early-stop-start-epoch', str(EARLY_STOP_START_EPOCH)]
    if CHECKPOINT_EPOCH is not None:
        train_command += ['--checkpoint-epoch', str(CHECKPOINT_EPOCH)]
    launch(train_command, OUTPUT / 'train.log')
    TRAINING_COMPLETED = True
else:
    print('Train đang tắt hoặc dữ liệu chưa sẵn sàng. Không tạo checkpoint giả.')
''')
    add('markdown', '''## 5. Lưu checkpoint lên Google Drive
Khi lượt fine-tune hoàn tất, cell này sao lưu checkpoint của epoch cuối để train tiếp,
trọng số EMA tốt nhất để dự đoán và `completed.json` để tra thông tin.
Mỗi lượt có một thư mục riêng trong `RF-DETR-checkpoints`.

Trên máy, cấu hình Google Drive với rclone và đặt tên remote là `gdrive`.
Trên Kaggle, vào **Add-ons → Secrets**, lưu nội dung cấu hình rclone vào `RCLONE_CONF`
và bật quyền truy cập cho notebook. Bật Internet để tải rclone và sao lưu.
Nếu upload gián đoạn, chạy lại riêng cell này trong phiên đang giữ checkpoint.
[Cấu hình Google Drive cho rclone](https://rclone.org/drive/#configuration)
''')
    add('code', '''def backup_checkpoints_to_drive():
    import hashlib
    import platform
    import shutil
    from tempfile import TemporaryDirectory
    from urllib.request import urlopen
    from kaggle_secrets import UserSecretsClient

    run_dir = Path(OUTPUT) / 'finetune'
    summary_path = run_dir / 'completed.json'
    if not summary_path.is_file():
        raise FileNotFoundError('Chưa có completed.json cho lượt fine-tune này.')
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    if summary.get('successful') is not True or summary.get('smoke') is not False:
        raise ValueError('Cần kết quả của lượt fine-tune đã hoàn tất.')
    last = max(summary['checkpoints'], key=lambda entry: entry['epoch'])
    best = summary.get('best_checkpoint')
    files = [run_dir / last['file']]
    if best:
        files.append(run_dir / best['file'])
    if not all(path.is_file() for path in files):
        raise FileNotFoundError('Thiếu file checkpoint được ghi trong completed.json.')
    if files[0].stat().st_size != last['bytes']:
        raise ValueError(f"Kích thước {files[0].name} không khớp với completed.json.")

    try:
        secret = UserSecretsClient().get_secret('RCLONE_CONF')
    except Exception:
        raise RuntimeError('Thêm RCLONE_CONF vào Kaggle Secrets và cấp quyền cho notebook.') from None

    destination = f"{DRIVE_BACKUP_ROOT.rstrip('/')}/{Path(OUTPUT).name}"
    with TemporaryDirectory(prefix='rfdetr-drive-') as temp:
        temp = Path(temp)
        config_path = temp / 'rclone.conf'
        config_path.touch(mode=0o600)
        config_path.write_text(secret, encoding='utf-8')
        del secret
        rclone = shutil.which('rclone')
        if rclone is None:
            arch = {'x86_64': 'amd64', 'aarch64': 'arm64'}.get(platform.machine())
            if platform.system() != 'Linux' or arch is None:
                raise RuntimeError('Cần cài rclone trong môi trường này.')
            release = 'v1.76.1'
            package = f'rclone-{release}-linux-{arch}'
            url = f'https://downloads.rclone.org/{release}'
            archive_path = temp / f'{package}.zip'
            print('Đang tải rclone cho phiên Kaggle...', flush=True)
            with urlopen(f'{url}/{archive_path.name}', timeout=60) as response:
                with archive_path.open('wb') as archive_file:
                    shutil.copyfileobj(response, archive_file)
            with urlopen(f'{url}/MD5SUMS', timeout=30) as response:
                sums = dict((name.lstrip('*'), digest)
                            for digest, name in (line.split(maxsplit=1) for line in
                                                 response.read().decode('ascii').splitlines() if line.strip()))
            with archive_path.open('rb') as archive_file:
                digest = hashlib.file_digest(archive_file, 'md5').hexdigest()
            if digest != sums.get(archive_path.name):
                raise RuntimeError('Gói rclone không khớp checksum của bản phát hành.')
            binary = temp / 'rclone'
            with zipfile.ZipFile(archive_path) as archive:
                with archive.open(f'{package}/rclone') as source, binary.open('wb') as target:
                    shutil.copyfileobj(source, target)
            binary.chmod(0o700)
            rclone = str(binary)

        # Upload the summary last, after the checkpoint copies succeed.
        for path in [*files, summary_path]:
            print(f'Đang sao lưu {path.name}...', flush=True)
            subprocess.run([rclone, '--config', str(config_path), 'copyto',
                            str(path), f'{destination}/{path.name}', '--checksum', '--progress'],
                           check=True)
    print('DRIVE BACKUP COMPLETE |', destination)

if SAVE_CHECKPOINTS_TO_DRIVE and (Path(OUTPUT) / 'finetune' / 'completed.json').is_file():
    try:
        backup_checkpoints_to_drive()
    except Exception as error:
        print(f'DRIVE BACKUP FAILED | {error}')
        print('Checkpoint ở:', Path(OUTPUT) / 'finetune')
elif SAVE_CHECKPOINTS_TO_DRIVE:
    print('DRIVE BACKUP WAITING | Chờ lượt fine-tune hoàn tất.')
''')
    add('markdown', '''## 6. Kết quả train và checkpoint tốt nhất
Bảng và biểu đồ dùng tập validation gộp. RF-DETR chọn checkpoint theo mAP@0.50:0.95.
Precision, Recall và F1 dùng IoU 0.50 và ngưỡng confidence đạt F1 cao nhất ở từng epoch.
Frame Accuracy dùng ngưỡng confidence cố định. Đường “Always person” là điểm nếu luôn đoán ảnh có người.
Balanced Accuracy lấy trung bình tỷ lệ phát hiện đúng ảnh có người và tỷ lệ nhận đúng ảnh vắng.
Biểu đồ loss theo optimizer step gồm loss gốc trung bình trên các microbatch của mỗi lần cập nhật
và trung bình trượt 25 step. Train loss và validation loss theo epoch được vẽ riêng.
Kết quả test PRW/P-DESTRE cần được đánh giá riêng.
Tải weights hoặc Save Version riêng tư trước khi tắt phiên.
''')
    add('code', '''if TRAINING_COMPLETED or (OUTPUT / 'finetune' / 'checkpoints.json').is_file():
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.ticker import MaxNLocator, MultipleLocator, PercentFormatter, StrMethodFormatter
    from IPython.display import FileLink, Markdown, display
    run = OUTPUT / 'finetune'
    summary_path = run / 'completed.json'
    checkpoint_index = run / 'checkpoints.json'
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding='utf-8'))
        display(summary)
    else:
        summary = {'checkpoints': json.loads(checkpoint_index.read_text(encoding='utf-8'))}
        print('Phiên train chưa hoàn tất. Các checkpoint dưới đây đã được lưu.')
    best = summary.get('best_checkpoint')
    best_epoch = best.get('epoch') if best else None
    if best and (run / best['file']).is_file():
        print(f"Checkpoint RF-DETR của lượt này | epoch {best_epoch or 'chưa rõ'} | "
              f"trọng số: {best.get('source') or 'chưa rõ'}")
        display(FileLink(str(run / best['file'])))
    elif not best:
        print('Chưa có checkpoint tốt nhất được RF-DETR xác nhận.')
    for entry in summary.get('checkpoints', []):
        path = run / entry['file']
        if path.is_file():
            if entry.get('milestone'):
                print(f"Checkpoint tại mốc đã đặt | epoch {entry['epoch']}")
            print(path.name, '| bytes:', entry['bytes'], '| SHA256:', entry['sha256'])
            display(FileLink(str(path)))
    history_path = run / 'validation-history.json'
    for path in (summary_path, history_path, OUTPUT / 'train.log'):
        if path.is_file():
            display(FileLink(str(path)))
    history = json.loads(history_path.read_text(encoding='utf-8')) if history_path.is_file() else []
    for row in history:
        tp, tn, fp, fn = (row.get(f'val/frame_{name}', 0) for name in ('tp', 'tn', 'fp', 'fn'))
        if tp + fn and tn + fp:
            row['val/frame_balanced_accuracy'] = .5 * (tp / (tp + fn) + tn / (tn + fp))
    accuracy_rows = {row['completed_epoch']: row for row in history if 'val/frame_accuracy' in row}
    last_frame_row = accuracy_rows[max(accuracy_rows)] if accuracy_rows else None
    frame_confidence = last_frame_row['val/frame_confidence'] if last_frame_row else None
    display(Markdown('### Accuracy trên validation'))
    if last_frame_row is not None:
        best_frame_row = accuracy_rows.get(best_epoch)
        shown_rows = []
        if best_frame_row is not None:
            shown_rows.append(('Checkpoint được chọn', best_frame_row))
        if last_frame_row is not best_frame_row:
            shown_rows.append(('Epoch cuối', last_frame_row))
        for stage, row in shown_rows:
            tp, tn, fp, fn = (row[f'val/frame_{name}'] for name in ('tp', 'tn', 'fp', 'fn'))
            display(Markdown(
                f"**{stage}, epoch {row['completed_epoch']} · Accuracy {row['val/frame_accuracy']:.2%}**  "
                + chr(10)
                + f"{tp + tn:,}/{tp + tn + fp + fn:,} ảnh được dự đoán đúng có người hoặc vắng người "
                f"ở confidence ≥ {row['val/frame_confidence']:.2f}."
            ))
    else:
        print('Chưa có Accuracy trên validation cho lượt chạy này.')
    labels = {
        'val/frame_accuracy': 'Frame Accuracy', 'val/frame_balanced_accuracy': 'Balanced Accuracy',
        'val/precision': 'Precision', 'val/recall': 'Recall', 'val/F1': 'F1',
        'val/mAP_50': 'mAP@0.50', 'val/mAP_75': 'mAP@0.75',
        'val/mAP_50_95': 'mAP@0.50:0.95', 'val/mAR': 'mAR@500',
        'val/frame_always_person_accuracy': 'Always person',
        'train/loss': 'Train loss', 'val/loss': 'Validation loss',
    }
    metric_keys = tuple(labels)
    rows = [{'Epoch': row['completed_epoch'], **{key: row[key] for key in metric_keys if key in row}}
            for row in history]
    table = pd.DataFrame(rows, columns=['Epoch', *metric_keys]).set_index('Epoch').sort_index()
    steps = {row['completed_epoch']: row['global_step'] for row in history if 'global_step' in row}
    csv_path = run / 'metrics.csv'
    if csv_path.is_file() and len(steps) < len(table):
        logged = pd.read_csv(csv_path)
        if {'epoch', 'step', 'val/mAP_50_95'}.issubset(logged.columns):
            # Lightning's CSV indexes validation steps from zero.
            for epoch, step in logged.loc[logged['val/mAP_50_95'].notna(), ['epoch', 'step']].dropna().itertuples(index=False, name=None):
                steps.setdefault(int(epoch) + 1, int(step) + 1)
    use_steps = bool(len(table)) and all(epoch in steps for epoch in table.index)
    x_values = [steps[epoch] for epoch in table.index] if use_steps else table.index
    best_x = x_values[table.index.get_loc(best_epoch)] if best_epoch in table.index else None
    for key in metric_keys:
        values = pd.to_numeric(table[key], errors='coerce')
        table[key] = values.where(values.between(0, 1) if not key.endswith('/loss')
                                  else values.between(0, float('inf'), inclusive='left'))
    available = [key for key in metric_keys if table[key].notna().any()]
    missing = [labels[key] for key in metric_keys if key not in available]
    if missing:
        print('Chưa có số liệu:', ', '.join(missing))
    if available:
        report_table = table[available].reset_index().rename(columns=labels)
        if use_steps:
            report_table.insert(1, 'Optimizer step', x_values)
        report_table.to_csv(run / 'validation-summary.csv', index=False)
        display(report_table.style.format(
            {labels[key]: '{:.4f}' if key.endswith('/loss') else '{:.2%}' for key in available},
            na_rep='—').hide(axis='index'))
        display(FileLink(str(run / 'validation-summary.csv')))
    if last_frame_row is not None:
        print(f"Epoch {last_frame_row['completed_epoch']} | báo đúng có người: {last_frame_row['val/frame_tp']} | "
              f"báo đúng ảnh vắng: {last_frame_row['val/frame_tn']} | "
              f"báo nhầm có người: {last_frame_row['val/frame_fp']} | "
              f"bỏ sót ảnh có người: {last_frame_row['val/frame_fn']}")
    if available:
        palette = {
            'val/precision': '#0072B2', 'val/recall': '#E69F00', 'val/F1': '#009E73',
            'val/mAP_50': '#0072B2', 'val/mAP_75': '#CC79A7',
            'val/mAP_50_95': '#D55E00', 'val/mAR': '#009E73',
            'val/frame_accuracy': '#0072B2', 'val/frame_always_person_accuracy': '#667085',
            'val/frame_balanced_accuracy': '#009E73',
            'train/loss': '#0072B2', 'val/loss': '#D55E00',
        }
        panels = (
            ('Detection at IoU 0.50', ('val/precision', 'val/recall', 'val/F1')),
            ('COCO localization metrics', ('val/mAP_50', 'val/mAP_75', 'val/mAP_50_95', 'val/mAR')),
            ('Accuracy by frame', ('val/frame_accuracy', 'val/frame_balanced_accuracy',
                                          'val/frame_always_person_accuracy')),
            ('Loss', ('train/loss', 'val/loss')),
        )
        panels = [(title, [key for key in keys if key in available])
                  for title, keys in panels if any(key in available for key in keys)]
        fig, grid = plt.subplots((len(panels) + 1) // 2, 2,
                                 figsize=(11.2, 4.25 * ((len(panels) + 1) // 2)))
        axes = grid.ravel()
        fig.suptitle('RF-DETR Medium | PRW + P-DESTRE validation', fontsize=15, fontweight='bold')
        for axis in axes[len(panels):]:
            axis.remove()
        for panel_index, (axis, (title, keys)) in enumerate(zip(axes, panels)):
            for key in keys:
                baseline = key == 'val/frame_always_person_accuracy'
                axis.plot(x_values, table[key], marker='s' if baseline else 'o',
                    linestyle='--' if baseline else '-', markersize=4,
                    markeredgecolor='white', markeredgewidth=.55,
                    linewidth=1.65, color=palette[key], label=labels[key], zorder=3)
            axis.set_title(f'({chr(97 + panel_index)}) {title}',
                loc='left', fontsize=9, fontweight='bold', pad=25)
            axis.set_xlabel('Optimizer step' if use_steps else 'Epoch')
            axis.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
            axis.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
            if title == 'Loss':
                axis.set_ylabel('Loss')
            else:
                axis.set_ylabel('Validation score (%)')
                axis.set_ylim(0, 1.02)
                axis.yaxis.set_major_locator(MultipleLocator(.2))
                axis.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
            if len(x_values):
                margin = max(1, (max(x_values) - min(x_values)) * .04)
                axis.set_xlim(min(x_values) - margin, max(x_values) + margin)
            axis.grid(axis='y', color='#D7DEE8', linewidth=.6)
            axis.set_axisbelow(True)
            axis.spines['top'].set_visible(False)
            axis.spines['right'].set_visible(False)
            axis.spines['left'].set_color('#98A2B3')
            axis.spines['bottom'].set_color('#98A2B3')
            axis.tick_params(colors='#344054', length=3, width=.7)
            axis.legend(loc='lower left', bbox_to_anchor=(0, 1.02), fontsize=8.5,
                frameon=False, ncol=len(keys),
                handlelength=1.6, columnspacing=.9, borderaxespad=.2)
            if best_x is not None:
                axis.axvline(best_x, color='#475467', linestyle=(0, (3, 2)),
                    linewidth=.85, alpha=.7, zorder=1)
                if 'val/mAP_50_95' in keys:
                    best_value = table.at[best_epoch, 'val/mAP_50_95']
                    if pd.notna(best_value):
                        axis.scatter([best_x], [best_value], marker='*', s=68,
                            color=palette['val/mAP_50_95'], edgecolor='white',
                            linewidth=.6, zorder=5)
        caption = 'Precision, Recall and F1 use the best F1 confidence threshold at each epoch.'
        if use_steps:
            caption += chr(10) + 'Points are recorded at epoch-end validation.'
        if frame_confidence is not None:
            caption += chr(10) + f'Frame Accuracy uses a fixed confidence threshold of {frame_confidence:.2f}.'
        if best_epoch in table.index:
            caption += chr(10) + f'Dashed line marks the exported RF-DETR checkpoint (epoch {best_epoch}).'
        fig.text(.5, .015, caption, ha='center', color='#475467', fontsize=7.5)
        fig.tight_layout(rect=(0, .09, 1, .96), h_pad=1.5)
        figure_name = 'validation_metrics_by_step' if use_steps else 'validation_metrics'
        fig.savefig(run / f'{figure_name}.png', dpi=300, bbox_inches='tight', facecolor='white')
        fig.savefig(run / f'{figure_name}.pdf', bbox_inches='tight', facecolor='white')
        display(fig)
        plt.close(fig)
        display(FileLink(str(run / f'{figure_name}.png')))
        display(FileLink(str(run / f'{figure_name}.pdf')))
    step_path = run / 'training-steps.csv'
    if step_path.is_file():
        trace = pd.read_csv(step_path)
        display(FileLink(str(step_path)))
        if not trace.empty:
            window = 25
            steps = trace['optimizer_step']
            losses = trace['train_loss'].where(trace['train_loss'].between(
                0, float('inf'), inclusive='left'))
            bad_steps = int(losses.isna().sum())
            if bad_steps:
                print(f'Có {bad_steps} step có loss không hợp lệ. Giá trị gốc vẫn nằm trong CSV.')
            mean_loss = losses.rolling(window, min_periods=1).mean().where(losses.notna())
            fig, (loss_ax, lr_ax) = plt.subplots(2, 1, sharex=True, figsize=(11.2, 6.2),
                height_ratios=(3, 1), layout='constrained')
            fig.suptitle('RF-DETR Medium | Training by optimizer step', fontsize=15, fontweight='bold')
            loss_ax.plot(steps, losses, color='#6999B7', linewidth=.65, alpha=.55, label='Raw step loss')
            loss_ax.plot(steps, mean_loss, color='#005A92', linewidth=2,
                         label=f'Trailing mean ({window} steps)')
            loss_ax.legend(frameon=False, loc='upper right')
            loss_ax.set_ylabel('Train loss')
            lr_ax.plot(steps, trace['max_lr'], color='#167653', linewidth=1.7)
            lr_ax.set_ylabel('Max group LR')
            lr_ax.set_xlabel('Optimizer step')
            lr_ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
            for axis in (loss_ax, lr_ax):
                axis.grid(axis='y', color='#D7DEE8', linewidth=.6)
                axis.set_axisbelow(True)
                axis.spines[['top', 'right']].set_visible(False)
            for extension in ('png', 'pdf'):
                path = run / f'training_loss_by_step.{extension}'
                fig.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
                display(FileLink(str(path)))
            display(fig)
            plt.close(fig)
    print('Test PRW/P-DESTRE chưa chạy. Các view theo nguồn được giữ riêng trong PREPARED/by-source.')
elif PREPARATION_OK:
    print('Đã gộp + audit + xem trước box. Chưa train; chưa có checkpoint mới.')
else:
    print('Chưa có dataset đã gộp. Cần gắn hai nguồn dữ liệu gốc trước.')
''')
    add('markdown', '''## 7. MSMT17 và RPIField: đánh giá phần tìm người
Hai bộ này là benchmark **Person Re-ID**: ảnh người đã được cắt sẵn kèm ID/camera (RPIField còn có thời gian).
Chúng phù hợp để đánh giá phần xếp hạng/tìm lại người bằng CMC Rank-1/Rank-5 và retrieval mAP;
không phải ảnh toàn cảnh để đo bounding-box Precision/Recall/F1 của RF-DETR.

RF-DETR chỉ phát hiện và định vị người, không tạo đặc trưng danh tính. Vì vậy kết quả trên hai bộ này
cần chạy qua một mô-đun Re-ID/ranking riêng. Notebook hiện tại chỉ huấn luyện RF-DETR; chưa gắn hai dataset
hoặc mô-đun Re-ID, nên sẽ không tạo số liệu MSMT17/RPIField giả.

Nguồn: [MSMT17 paper](https://openaccess.thecvf.com/content_cvpr_2018/papers/Wei_Person_Transfer_GAN_CVPR_2018_paper.pdf),
[RPIField paper](https://openaccess.thecvf.com/content_cvpr_2018_workshops/papers/w36/Zheng_RPIfield_A_New_CVPR_2018_paper.pdf),
[RPIField data/metadata](https://github.com/MZhengRPI/RPIfield).
''')
    notebook = dict(nbformat=4, nbformat_minor=5, cells=cells,
        metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3')))
    path = Path(output_path) if output_path else ROOT / 'rfdetr_prw_pdestre_finetune_v2.ipynb'
    if not path.is_absolute():
        path = (ROOT / path).resolve()
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding='utf-8')
    print(path)
    return path


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Build the standalone Kaggle PRW + P-DESTRE notebook.')
    parser.add_argument('--output', help='Optional output .ipynb path (defaults to the existing notebook).')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--early-stop-start', type=int)
    args = parser.parse_args()
    build(args.output, epochs=args.epochs, early_stop_start=args.early_stop_start)
