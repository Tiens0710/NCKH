# Notebook và thí nghiệm Campus Trace

| Thư mục | Nội dung |
|---|---|
| [people/](people/) | PRW + P-DESTRE, RF-DETR People |
| [face/](face/) | ArcFace/AdaFace, CASIA/FaceScrub |
| [clothing/](clothing/) | CFPD, SCHP, CNN, phân đoạn và màu |
| [continual_learning/](continual_learning/) | Joint training, SVR/SVD và LV-MHP |
| [benchmarks/](benchmarks/) | Video campus, pose, tốc độ và so sánh |
| [workers/](workers/) | Notebook phục vụ web và worker |

Notebook huấn luyện màu tổng hợp hiện tại: [cfpd_full_clothing_finetune.ipynb](clothing/cfpd_full_clothing_finetune.ipynb).

## Luồng nối tiếp People → Face → Color

- **People** lấy checkpoint PRW + P-DESTRE từ [luồng People](people/).
- **Face** khởi tạo từ checkpoint People và lưu `checkpoint_best.pth`, `validation-history.json` và `summary.json`. [Notebook Face](continual_learning/rfdetr_svr_face.ipynb)
- **Color** khởi tạo từ checkpoint Face, chọn checkpoint theo validation và ghi phép đo cuối trên test của các domain vào `summary.json` dưới trường `held_out_test`. [Notebook Color](continual_learning/rfdetr_svr_color.ipynb)

Để so điểm của một tác vụ sau các mốc train, đánh giá lại các checkpoint trên cùng split và cùng quy tắc chấm. Các báo cáo validation của từng vòng có thể dùng tập con khác nhau.

Notebook phục vụ web sử dụng cấu hình riêng với People MOT17 v7. Xem [hướng dẫn worker](PUBLIC_DEMO.md) và [script sinh notebook](workers/build_public_demo_worker.py).

## Hướng dẫn các luồng hiện có

## RF-DETR Medium · Người, mặt và trang phục

Mở `rfdetr_joint_replay.ipynb` trên Kaggle và gắn hai input gồm bộ ảnh COCO đã
gắn nhãn và checkpoint RF-DETR Medium một lớp `person` từ lượt trước. Notebook
mặc định kiểm tra input trên CPU. Xem `input-check.json` để xác nhận dữ liệu và
checkpoint đã được gắn. Khi kiểm tra đạt, đặt `RUN_TRAIN=True`, chọn GPU và bật
Internet. Có thể điền `DATASET` và `PERSON_WEIGHTS` nếu cần chọn đường dẫn cụ thể.
Có thể chạy riêng bước kiểm tra bằng `python notebooks/continual_learning/rfdetr_joint_replay.py <dataset> --audit-only`.

Mỗi split `train/valid/test` chứa ảnh và `_annotations.coco.json`. Dùng cùng bộ
ID lớp `1=person`, `2=face`, `3=upper_clothing`, `4=lower_clothing`.
Mỗi ảnh có `domain` bằng `old` hoặc `new`, `group_id` đại diện cho clip hoặc phiên ghi hình,
và `labels_reviewed: true` sau khi kiểm tra đủ bốn loại box. Có thể thêm trường
`color` vào annotation áo/quần bằng tên màu trong `backend/ai/clothing_colors.py`.
Audit phát hiện clip hoặc ảnh trùng qua các split. PRW + P-DESTRE hiện có nhãn
người và cần bổ sung nhãn trước khi dùng làm input bốn lớp.

Nhánh A train chung từ trọng số COCO. Nhánh B khởi tạo từ checkpoint người rồi
train với ảnh mới và 25% ảnh cũ lấy mẫu cố định. Notebook so AP theo lớp và
domain, chọn theo trung bình AP@0.50:0.95 trên validation rồi đánh giá checkpoint đã chọn
trên test. Khi có nhãn màu, báo cáo thêm macro-F1 trên các box trang phục ghép được
ở IoU 0.50 và confidence 0.50, kèm số box có nhãn và số box ghép được.

Worker nhiều camera hỗ trợ checkpoint bốn lớp ở trường `checkpoint` trong manifest.
Để bật ArcFace cục bộ, cài thêm `onnxruntime`, đặt `face_enabled: true`,
`face_recognizer: "arcface"` và `face_checkpoint` trỏ đến ONNX RGB 112×112
chuẩn hóa bằng `(pixel - 127.5) / 127.5`. Trường `face_gallery` tùy chọn trỏ đến
JSON ánh xạ ID thử nghiệm sang vector ArcFace 512 chiều từ cùng model.
Chỉ dùng dữ liệu người đã đồng ý tham gia. Kết quả cục bộ ghi `face_id` trên track,
với `Unknown` khi thiếu mẫu, điểm thấp, hoặc có ứng viên cạnh tranh. Cần hiệu chỉnh
ngưỡng so khớp trước khi đọc kết quả ghép Face ID.

## RF-DETR Medium · PRW + P-DESTRE

Notebook độc lập: `rfdetr_prw_pdestre_finetune_v2.ipynb`, tạo bằng
`python notebooks/people/build_prw_pdestre_finetune.py`.
Converter: `prw_pdestre_prepare.py`; train tùy chọn: `prw_pdestre_train.py`.

Gắn PRW gốc (frames, annotation MAT, frame_train.mat, frame_test.mat) và
P-DESTRE nguyên cảnh (ảnh kèm JSON, COCO pilot hoặc video gốc kèm TXT).
Notebook tự tìm nguồn hoặc nhận `PRW_ROOT` / `PDESTRE_ROOT`. Run All mặc định
gộp dữ liệu, chạy smoke test rồi fine-tune từ trọng số RF-DETR Medium pretrained.
Lượt chính tối đa 10 epoch trên một T4. Từ epoch 5, theo dõi EMA mAP@0.50:0.95
để dừng sớm nếu hai epoch validation liên tiếp sau đó không cải thiện đủ 0,001.
Learning rate khởi động trong 0,2 epoch rồi giảm theo cosine xuống 10% mức đỉnh
nếu chạy hết lịch. Mức đỉnh của detector là 1e-4 và encoder là 1e-5.
Đặt `RUN_TRAIN=False` nếu chỉ muốn gộp và xem trước box.

Cell kết quả báo Frame Accuracy trên validation ở ngưỡng `FRAME_CONFIDENCE=0.50`,
Balanced Accuracy khi có cả hai loại ảnh và điểm mốc nếu luôn đoán ảnh có người.
Checkpoint tốt nhất vẫn chọn theo EMA mAP@0.50:0.95. Trong `finetune/`, báo cáo
`validation_metrics_by_step` (PNG/PDF) và `validation-summary.csv` ghi Precision,
Recall, F1, mAP@0.50, mAP@0.75, mAP@0.50:0.95, mAR@500, các chỉ số cấp ảnh và
train/validation loss cuối mỗi epoch. Biểu đồ `training_loss_by_step` (PNG/PDF)
vẽ loss từng lần cập nhật trọng số, trung bình trượt 25 step và learning rate.
Số liệu gốc nằm trong `training-steps.csv`.

Sau khi fine-tune xong, cell `Lưu checkpoint lên Google Drive` sao lưu file
`.ckpt` của epoch cuối, file `.pth` tốt nhất và `completed.json` vào thư mục
`RF-DETR-checkpoints/<tên lượt chạy>`. Cần bật Internet và cấp quyền dùng
Kaggle Secret `RCLONE_CONF` chứa cấu hình remote `gdrive`. Khi thấy
`DRIVE BACKUP COMPLETE`, các file đã được sao lưu. Có thể chạy lại riêng cell
này nếu lần upload trước bị lỗi. [Cấu hình rclone cho Drive](https://rclone.org/drive/#configuration)

Box PRW là xywh. Đã đọc trực tiếp archive P-DESTRE chính thức ngày 28/10/2026:
sample `14-07-2019-1-1` có 775 frame, nhãn 1..775, 26 cột và box xywh;
ảnh vẽ box xác nhận xywh khớp người, xyhw tạo box nằm ngang sai. Trang web mô tả
xyhw/frame từ 0 nhưng không khớp sample archive. Mặc định theo dữ liệu đã kiểm tra:
`PDESTRE_FRAME_BASE=1`, `PDESTRE_BOX_ORDER='xywh'`, `PDESTRE_COLUMNS=26`.
Bản release khác phải đặt rõ các giá trị này. Vẽ 2 ảnh/nguồn/split
để kiểm tra nhãn và frame alignment. Giữ người có ID chưa rõ; chỉ train lớp person.

PRW giữ test chính thức, chia validation theo camera/session từ train chính thức.
Test PRW có thể chung recording session với train; không xem đây là unseen-scene evaluation.
P-DESTRE gom nguyên ngày quay với mẫu tên gốc DD-MM-YYYY-session-clip vào cùng split;
tên khác chia nguyên video. Nếu video thuộc cùng phiên quay mà tên không theo mẫu gốc,
cung cấp `PDESTRE_GROUPS_JSON` (đường dẫn video tương đối → session ID).
Đây là custom split, không phải protocol 10-fold P-DESTRE công bố.
P-DESTRE mặc định lấy mỗi 30 frame, tối đa 250 frame/video trải đều;
train tối đa 0.5 × số ảnh PRW train. Không cân bằng lại validation/test.

COCO đã resize giữ tỉ lệ nằm trong `/kaggle/temp`; nhãn được scale theo ảnh.
`by-source/prw` và `by-source/pdestre` giữ view riêng train/valid/test để đánh giá
theo nguồn. Hash pixel kiểm tra ảnh trùng qua các split. Không tạo background
từ frame không có nhãn. Manifest chỉ có `ready=true` khi xuất đủ cả hai nguồn.
Checkpoint/log/audit nằm trong `/kaggle/working`; giữ checkpoint từng epoch
và recovery mỗi 15 phút, tải weights/Save Version trước khi tắt session.
P-DESTRE có giấy phép CC BY-NC-SA 4.0; giữ attribution và điều khoản của dữ liệu
chuyển đổi. Tham khảo [PRW](https://zheng-lab-anu.github.io/Project/project_prw.html),
[P-DESTRE](https://p-destre.di.ubi.pt/download.html),
[protocol P-DESTRE](https://p-destre.di.ubi.pt/experiments.html).

Kiểm thử converter bằng MAT/TXT/video giả lập:
`.venv/Scripts/python.exe -m unittest tests.test_prw_pdestre_prepare -v`.

## RetinaNet Worker

Notebook: [`retinanet_kaggle.ipynb`](retinanet_kaggle.ipynb). Đây là nơi chạy AI
theo yêu cầu, **không phải backend API luôn trực tuyến**. FastAPI miễn phí trên
Render tiếp tục nhận video cho [giao diện Next.js](https://nckh-reid.vercel.app/videos)
và sẽ tự ngủ khi không có truy cập.

1. Import phiên bản mới của `retinanet_kaggle.ipynb` vào Kaggle (hoặc cập nhật
   các cell theo notebook này). Chưa có kết nối Kaggle trong dự án nên bước
   cập nhật notebook cần bạn thực hiện.
2. Trong Settings của Notebook, bật **Internet**. Có thể chọn **GPU** nếu tài
   khoản được cấp GPU; Notebook cũng chạy được bằng CPU.
3. Ở ô thứ hai, khi Notebook hỏi khóa, dán `sb_secret_...` của dự án Supabase
   rồi nhấn Enter. Ô nhập ẩn ký tự và không lưu khóa trong file Notebook.
   Nếu muốn khỏi nhập lại, có thể lưu khóa dưới tên `SUPABASE_SECRET_KEY`
   trong **Add-ons → Secrets** và gắn nó với Notebook. Không ghi khóa cố định
   vào ô mã, không chia sẻ ảnh chụp màn hình chứa khóa.
4. Bấm **Run All** một lần và để phiên Kaggle chạy. Worker chạy nền, kiểm tra
   hàng đợi mỗi 10 giây và tự xử lý video mới; không cần quay lại Kaggle để bấm
   chạy cho từng video. Trên web, thêm camera rồi gửi video mẫu hoặc upload video
   (tối đa 48 MB). Kết quả JSON được lưu trong bucket riêng tư `raw-detections`,
   phần tóm tắt lưu trong `videos.metadata.detection`.
5. Tải lại trang kết quả trên web để xem video đã xử lý. Có thể chạy lại cell
   trạng thái trong Kaggle để xem log/trạng thái gần nhất. Khi demo xong, dừng phiên
   Kaggle để worker không tiếp tục dùng tài nguyên. Nếu phiên Kaggle tự dừng,
   worker ngừng nhận việc cho đến lần khởi động tiếp theo. Video mẫu hình vẽ có
   thể cho 0 khung bao.

Notebook hiển thị mã commit và phiên bản PyTorch/TorchVision để đối chiếu các
lần chạy. Cell Worker có thể chỉnh `score_threshold`, `sample_seconds`,
`max_frames` và `max_image_side` **trước khi khởi động**. Mặc định 120 frame với
chu kỳ 0,5 giây chỉ quét khoảng 60 giây đầu; web sẽ cảnh báo nếu chưa quét hết.
Đặt `max_frames = 0` để quét toàn video (tốn thêm GPU/thời gian). Nếu đổi các
giá trị này sau khi Worker đã chạy, cần dừng worker cũ rồi chạy lại cell Worker.
Cell kiểm tra trực quan ở cuối notebook sẽ lấy frame đầu có người và vẽ box;
trang Kết quả của Streamlit có video phủ box trong quá trình phát.

Kaggle Notebook có giới hạn phiên chạy và không cung cấp API ổn định cho web;
vì vậy không dùng nó thay toàn bộ FastAPI. Không đưa dữ liệu hình ảnh cá nhân
hoặc video camera lên dịch vụ bên ngoài khi chưa có quyền và sự đồng ý cần thiết.

Nếu code từ GitHub thay đổi, chạy lại ô đầu tiên để `git pull --ff-only` trước
khi xử lý. Không lưu output Notebook chứa thông tin nhạy cảm.
