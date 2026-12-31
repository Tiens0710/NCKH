# Quy tắc dự án Campus Trace

Áp dụng cho công việc liên quan đến mô hình, notebook Kaggle, worker và web trong repo này. Xem [skill Campus Trace](skills/campus-trace/SKILL.md) để tra cứu luồng và các bước kiểm tra theo tác vụ.

## 0. Cố định mô hình phát hiện người của nghiên cứu

- Worker xử lý clip được phép dùng bản fine-tune tiếp MOT17 30 epoch theo quyết định triển khai mới nhất. Nạp đúng Output Kaggle MOT17 v7 và SHA-256 ở mục 1. Các vùng crop xa cấu hình riêng theo camera. Gateway và các benchmark cũ tiếp tục dùng checkpoint mà từng luồng đã công bố.

- Dùng **RF-DETR Medium fine-tune trên PRW + P-DESTRE** cho phát hiện người trong luồng nghiên cứu, gồm notebook, worker, gateway, pilot và kết quả demo được tạo mới từ luồng này. Checkpoint đã chốt là `checkpoint_best_total.pth` từ run `20261216-133533-2e2bed`, SHA-256 `4b3785a3b40f91e7d5936391f84a2659090c4199d11c4fd7f25fd37b2d74740a`.
- **RF-DETR Medium pretrained COCO chỉ dùng làm baseline đối chứng.** Ghi riêng kết quả theo từng checkpoint. Không dùng COCO làm detector chính, dự phòng hoặc gộp dự đoán vào kết quả của bản fine-tune. Điểm baseline cao hơn không tự động thay đổi mô hình đã chốt.
- Trước khi chạy hoặc triển khai luồng nghiên cứu, kiểm tra cấu hình thực tế, checkpoint nạp và đường fallback. Nếu thiếu hoặc sai checkpoint, dừng lần chạy đó và báo rõ nguyên nhân. Chỉ đổi checkpoint khi người dùng yêu cầu hoặc đồng ý rõ ràng. Khi tối ưu, giữ checkpoint đã chốt và ghi rõ thay đổi về suy luận hoặc xử lý ảnh.

## 1. Gắn kết quả với đúng lần chạy

- Giữ bản People fine-tune tiếp **30 epoch trên MOT17** để dùng lại cho thử nghiệm nhận diện người ở xa. Nguồn là Output của notebook `tiens07102004/rf-detr-people-fixed-camera-mot17`, lượt chạy có `max_epochs=30`. Checkpoint lưu tại `outputs/mot17-30-epochs/people-fixed-camera/checkpoint_best_total.pth`, SHA-256 `e2ed41b48c88d9630839949642e4bc4f108eb5effb58731a09047ac241342662`. Giữ riêng với checkpoint PRW + P-DESTRE đang dùng ở luồng chính.
- Với ảnh `MOT17-02-SDP/000001.jpg`, giữ cấu hình toàn ảnh cộng hai vùng crop đã thử ở confidence và IoU 0,50. Kết quả mẫu tăng từ 7 lên 10 box khớp nhãn, từ 5 lên 7 box báo nhầm. Dùng cấu hình này để tái lập ca thử trên đúng ảnh, ghi số box báo nhầm theo nhãn thật và đánh giá riêng khi đổi cảnh. [Tọa độ crop và kết quả](outputs/mot17-30-epochs/people-fixed-camera/mot17-02-frame-000001-crop-ab.json)

- Trước khi sửa, chạy hoặc báo điểm, xác định notebook theo `owner/slug` và version hoặc run ID, số epoch, dữ liệu và split. Với checkpoint, ghi tên file, nguồn và SHA-256. Nếu có nhiều mô hình, ghi rõ checkpoint của từng bước.
- Kiểm tra input thực tế mà phiên chạy nhìn thấy. Với bước nối tiếp, ghi rõ checkpoint nạp từ lần nào và log xác nhận đã nạp. Nếu thiếu input hoặc checkpoint, nêu rõ file thiếu và giữ nguyên kết quả cũ để đối chiếu.
- Chỉ báo **đã lưu checkpoint** sau khi xác nhận file nằm trong Output của đúng version, có nội dung và nạp được từ phiên mới hoặc môi trường khác. Kiểm tra checkpoint trước khi tắt phiên đang giữ bản duy nhất.

## 2. Đo đúng bài toán

| Tác vụ | Cách đánh giá |
| --- | --- |
| Phát hiện người hoặc mặt | Dùng tập có box nhãn thật. Ghép dự đoán và nhãn một–một theo ảnh và lớp, đếm box thừa và box bỏ sót. Báo Precision, Recall, F1 tại confidence 0,50 và IoU 0,50 nếu đây là ngưỡng đã thống nhất, cùng AP50 và mAP50–95 khi có. Ghi riêng số liệu cấp ảnh dưới tên **ảnh có người**. |
| Nhận diện màu | Báo Accuracy, macro F1, số mẫu từng màu và số ca `chưa rõ` riêng cho áo và quần. Với bài test toàn luồng, tính cả các ca có nhãn nhưng mất box, mất vùng vải hoặc thiếu dự đoán. Nếu chỉ chấm trên crop hoặc mask nhãn thật, ghi rõ phạm vi đó. |
| Face ID hoặc Re-ID | Dùng nhãn danh tính và phép đo ghép người phù hợp. Báo chỉ số nhận dạng riêng với chỉ số phát hiện mặt hoặc người. |

- So sánh trước và sau trên cùng mẫu, nhãn, quy tắc ghép và ngưỡng. Dùng validation để chọn ngưỡng hoặc checkpoint trong phạm vi đã thống nhất. Giữ tập test riêng để đánh giá, tránh đưa cùng clip, track hoặc khung hình gần trùng vào cả train và test.
- Lấy số liệu và biểu đồ từ output của đúng run. Ghi split, số mẫu và cách tính. Nếu bộ mẫu đã dùng để điều chỉnh pipeline, mô tả kết quả là điểm trên bộ phát triển. Ghi rõ năng lực chưa đo được khi thiếu nhãn hoặc chưa chạy test.

## 3. Giữ ca lỗi để kiểm tra hồi quy

- Tái hiện lỗi trên đúng clip, timestamp và track. Xem box, crop, mask và dự đoán trước khi sửa để xác định bước gây lỗi. Với màu, kiểm tra vùng vải có lẫn nền, người khác, balô hoặc áo khoác che phần dưới hay không.
- Chạy lại ca lỗi qua entry point thực tế và kiểm tra các ca liên quan trên cùng bộ mẫu. Ví dụ, dùng CAM-2/L9 để kiểm tra áo tối khi bị balô che và quần trắng. Dùng clip camera có nhãn giữ riêng để đo mức cải thiện ngoài ca đó.

## 4. Chỉ báo trạng thái đã kiểm chứng

- **Notebook đã cập nhật** khi xác minh được version và mã đã lưu. **Đã chạy xong** khi version đó hoàn tất và có output mong đợi. Khi notebook sinh từ script, cập nhật script, build lại notebook và kiểm tra bản đã lưu.
- **Đã lên Vercel** khi URL production trả về đúng bản và dữ liệu mới. Với video mẫu, kiểm tra clip mở được, overlay khớp và nhãn mới được dùng trong Giám sát hoặc Tìm người theo phạm vi yêu cầu.
- **Realtime đã chạy** khi xác nhận đúng bản worker có heartbeat, nhận job mới, xử lý xong và kết quả của chính job đó hiện trên web. Báo trạng thái video mẫu và worker realtime theo bằng chứng riêng.
- Trước khi báo hoàn thành, chạy kiểm tra phù hợp với yêu cầu và đọc kết quả mới nhất. Trong báo cáo cuối, ghi rõ phiên bản hoặc đường dẫn, phần đã xác minh và phần còn thiếu bằng chứng. Nếu bị chặn, nêu đúng bước đang vướng và lý do.
