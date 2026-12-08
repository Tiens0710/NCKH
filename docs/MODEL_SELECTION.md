# Mô hình theo yêu cầu Campus Trace

## Cấu hình đề xuất

| Nhiệm vụ | Chọn hiện tại | Lợi ích / giới hạn | Hướng so sánh |
|---|---|---|---|
| Phát hiện nhiều người | RF-DETR Medium | Box và điểm phát hiện; cần đo FPS và recall trên cảnh trường, không suy ra danh tính | RF-DETR Small khi ưu tiên tốc độ; slicing ảnh khi người nhỏ, đổi lại chi phí tăng |
| Phát hiện khuôn mặt | RetinaFace | Phát hiện mặt và landmark, kể cả nhiều kích thước; mặt quá nhỏ hoặc mờ không đủ để so khớp | SCRFD: detector mặt hiệu quả; benchmark cùng video trước thay |
| So khớp khuôn mặt | AdaFace sau kiểm tra chất lượng | Embedding và cosine; chỉ sử dụng mặt đủ rõ, ngưỡng phải hiệu chỉnh | ArcFace là phương án đối chứng; không kết luận bằng detector đơn thuần |
| Theo dõi trong camera | StrongSORT | ID cục bộ, vị trí qua thời gian; có thể đổi ID khi che khuất | Đo IDF1, HOTA và số lần đổi ID |
| Tìm bằng đặc điểm | Màu áo/quần + BM25 | BM25 xếp hạng độ phù hợp văn bản; lọc AND/OR và điều kiện loại trừ trước khi xếp hạng | Embedding ảnh toàn thân cho Re-ID là mô-đun riêng, chưa được thay bằng màu áo |
| Cử chỉ / hành vi | Chưa tích hợp classifier | Chỉ có hướng dịch chuyển từ box; không gọi đó là nhận dạng hành vi | Pose estimation + PoseC3D / ST-GCN; cần nhãn theo clip và đánh giá từng hành vi |

RetinaNet là detector vật thể; RetinaFace là detector khuôn mặt. Cả hai không tự nhận dạng danh tính, cử chỉ hoặc hành vi. Không có mô hình bảo đảm nhận diện chính xác mặt nhỏ thiếu chi tiết.

## Ranking và camera

- Tìm người mặc định sắp theo BM25 của mô tả. Điểm ranking không phải xác suất cùng người. Chế độ trợ lý giữ bộ lọc intent đã kiểm chứng, không bịa embedding hay điểm danh tính.
- Camera video gốc có JSON phân tích hiển thị tất cả box/ID tại thời điểm phát; người đang đối chiếu được tô nổi bật. Box hết hạn sau 0,6 giây để không giữ box cũ trên frame không có bằng chứng.
- Vệt theo dõi dùng điểm chân từ box của cùng local ID; ngắt khi mất phát hiện. Video kết quả đã vẽ box không vẽ chồng thêm box.
- Bản đồ hiện liên kết quan sát giữa các camera có tọa độ. Muốn đưa vị trí người chính xác xuống mặt đất cần hiệu chuẩn camera/homography; không chuyển trực tiếp pixel sang GPS hay tự đặt video mẫu vào trường.
- Supabase và GPU worker phải kết nối được mới có phân tích mới. Thay đổi UI không khắc phục được dự án Storage đang không truy cập được.

## Kiểm chứng trước chọn mô hình

So trên cùng test độc lập theo camera/phiên: Precision, Recall, F1, mAP; FPS đầu-cuối, latency p50/p95 và VRAM. Mặt nhỏ đánh giá theo nhóm kích thước; face matching đo TAR/FAR, tracking đo IDF1/HOTA, hành vi đo F1 từng lớp. Không dùng điểm COCO hay accuracy frame có người làm độ chính xác danh tính.

## Tài liệu chính thức đã đối chiếu

- RF-DETR: https://rfdetr.roboflow.com/latest/faq/
- Slicing vật thể nhỏ: https://github.com/roboflow/supervision/blob/develop/docs/how_to/detect_small_objects.md
- RetinaFace / SCRFD: https://github.com/deepinsight/insightface
- Pose và hành vi: https://github.com/open-mmlab/mmaction2/blob/main/demo/README.md

SCRFD và PoseC3D là phương án đề xuất, chưa tích hợp hoặc đo trên dự án. Kiểm tra điều kiện sử dụng của từng checkpoint trước triển khai.
