# Chạy RetinaNet trên Kaggle khi cần

## RF-DETR Medium · PRW + P-DESTRE

Notebook độc lập: `rfdetr_prw_pdestre_finetune.ipynb`, tạo bằng
`python notebooks/build_prw_pdestre_finetune.py`.
Converter: `prw_pdestre_prepare.py`; train tùy chọn: `prw_pdestre_train.py`.

Gắn PRW gốc (frames, annotation MAT, frame_train.mat, frame_test.mat) và
P-DESTRE video gốc cùng TXT; không dùng gói crop ROI. Notebook tự tìm nguồn
hoặc nhận `PRW_ROOT` / `PDESTRE_ROOT`. Run All mặc định chỉ gộp/audit/xem box;
`RUN_TRAIN=True` mới chạy smoke test rồi fine-tune tối đa 5 epoch trên một T4.
Không có dữ liệu gốc trong repository; chưa có kết quả gộp hoặc train thực tế
trên hai bộ này được ghi nhận tại thời điểm thêm notebook.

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

## RF-DETR Medium · SCOUT campus (notebook riêng)

Notebook: `rfdetr_scout_campus_finetune.ipynb`, tạo bằng `python notebooks/build_scout_finetune.py`.
Mã chuyển nhãn: `scout_prepare.py`; tiến trình train: `scout_train.py`.
Mặc định 5 epoch, một GPU T4, FP16, batch 2 × gradient accumulation 8, workers=0.
Chạy smoke test 8 train/4 validation batch trước, rồi khởi tạo lại từ pretrained để fine-tune đầy đủ.
Checkpoint mỗi epoch, recovery mỗi 15 phút, log và heartbeat; không thay model trên web tự động.

Phải tự đăng ký/chấp nhận điều khoản SCOUT và gắn input riêng tư được phép dùng.
`SCOUT_ACCESS_CONFIRMED=False` mặc định: Run All chỉ báo WAITING, không tải dữ liệu hoặc train.
Không gắn worker token hay Supabase/Gemini key vào notebook này.
Chọn đúng annotation COCO của sequence 1, camera 0–7; không dùng pseudo-label camera khác.
SCOUT `category_id` là identity, được chuyển thành lớp `person` (giữ identity chỉ để audit).
Tất cả camera cùng thời điểm thuộc cùng split thời gian; bỏ khoảng đệm ở hai ranh giới.
Test không được dùng để chọn checkpoint và không đo danh tính mới/chưa thấy.
Ảnh/annotation chuyển đổi nằm trong `/kaggle/temp`, không đưa vào output công khai.
Tải checkpoint hoặc lưu Version riêng tư trước khi dừng phiên; không có bảo đảm lưu trữ bền vững nếu chưa làm bước này.
Kiểm thử: `.venv/Scripts/python.exe -m unittest tests.test_scout_prepare -v`.

## Demo MARS nhiều camera và thuộc tính trang phục

Notebook `mars_multicam_selective.ipynb` chạy RF-DETR → StrongSORT với đặc trưng
HSV bên ngoài → ghép ứng viên giữa camera. Mỗi detection có `clothing_colors`
cho vùng thân trên/dưới; mỗi track tổng hợp nhãn màu qua các frame đã quan sát.
`vote_fraction` là tỷ lệ frame ủng hộ nhãn màu, còn `dominant_fraction` là tỷ lệ
pixel cùng màu trong vùng ảnh. Hai số này không phải xác suất cùng danh tính.

Cell kết quả hiển thị ảnh đối chiếu các camera, bảng màu, video H.264 có box/ID/màu
và JSON mở rộng. ZIP cuối cùng chứa cả JSON, video gốc, video đã vẽ nhãn và ảnh.
Loader dùng lại manifest và clip MARS còn trong phiên; khi chưa có cache, nó
giới hạn metadata ở 20.000 mục và chỉ tải tối đa 36 ảnh. Dữ liệu là ảnh crop MARS
ghép thành clip giả lập, chỉ dùng kiểm tra pipeline. Màu áo/quần còn chịu ảnh hưởng
của ánh sáng, ba lô và che khuất; ghép liên camera vẫn là ứng viên.

Tạo lại notebook từ source bằng `python notebooks/build_mars_multicam_selective.py --overwrite`.

## Fine-tune RF-DETR trên CrowdHuman + CityPersons

Notebook mới: [`rfdetr_crowdhuman_citypersons_finetune.ipynb`](rfdetr_crowdhuman_citypersons_finetune.ipynb).
Notebook chuyển annotation CrowdHuman ODGT và CityPersons MAT gốc sang COCO
một lớp `person`, gộp train split và giữ riêng validation, kiểm tra đường dẫn/box
rồi xem trước box. Mặc định **Run All fine-tune tối đa 5 epoch** từ RF-DETR Medium
pretrained. Gắn ba input Kaggle: `leducnhuan/crowdhuman`,
`wildred/city-persons-annotations` (có `anno_train.mat`, `anno_val.mat`) và
`leducnhuan/citypersons-trainvaltest` (ảnh `leftImg8bit/train` và `val`). Bộ ảnh
CityPersons và annotation là hai nguồn riêng; cần cả hai. Test split không dùng.

Nếu Kaggle mount vào tên thư mục khác, sửa `CROWDHUMAN_ROOT`, `CITYPERSONS_ROOT`
và `CITYSCAPES_LEFTIMG_ROOT` trong cell cấu hình. Notebook chỉ dò cây input một
lần, audit không hash từng ảnh, và lưu `last.ckpt` mỗi epoch cùng archive checkpoint
mỗi hai epoch. Ảnh được symlink vào
`/kaggle/working` để tránh nhân đôi dung lượng. Nếu filesystem không hỗ trợ
symlink, mặc định notebook dừng với hướng dẫn thay vì âm thầm copy hàng chục GB.
Tải output hoặc lưu Kaggle Version để giữ checkpoint sau khi phiên kết thúc.
Phiên bản notebook này đã được kiểm thử bằng dữ liệu giả cục bộ; kết quả Kaggle
được ghi nhận riêng sau khi chạy dữ liệu thật.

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
