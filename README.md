# Campus Trace

Campus Trace phân tích video nhiều camera để phát hiện người, theo dõi lượt xuất hiện và tìm lại đoạn video theo mô tả màu trang phục. Web vận hành tại [Giám sát Campus Trace](https://frontend-peach-zeta-37.vercel.app/workspace).

## Đường chạy hiện tại

| Nhu cầu | Điểm vào | Cấu hình |
| --- | --- | --- |
| Huấn luyện và đánh giá | [Danh mục notebook](notebooks/README.md) | Luồng nghiên cứu People → Face → Color. Đối chiếu checkpoint, split và báo cáo theo từng lượt chạy. |
| Phân tích clip trên web | [Hướng dẫn worker Kaggle](notebooks/PUBLIC_DEMO.md) | Vercel tạo job, Supabase lưu video và kết quả, worker Kaggle xử lý bằng People MOT17 30 epoch, Face SVR v2, ByteTrack, OpenCV GrabCut + HSV, AdaFace và OSNet theo cấu hình notebook. |
| Xem camera trực tiếp | [Hướng dẫn gateway](docs/REALTIME.md) | Gateway đọc RTSP và phát hiện người bằng checkpoint PRW + P-DESTRE. Web hiển thị frame mới nhất cùng khung người. |
| Xem dữ liệu mẫu | [Khu thử nghiệm](https://frontend-peach-zeta-37.vercel.app/workspace?demo=muvi) | Phát lại video và dữ liệu đã xử lý. |

[Quy tắc checkpoint và đánh giá](AGENTS.md) ghi nguồn và SHA-256 của People MOT17 v7 và PRW + P-DESTRE. COCO dùng làm đối chứng. Kết quả ghép liên camera cần người vận hành kiểm tra.

## Mã nguồn

- [frontend/](frontend/) chứa web Next.js và API job/workspace. Xem [cách chạy local](frontend/README.md).
- [backend/multicam/](backend/multicam/) chứa luồng suy luận video, ghép track, xuất kết quả và giao thức worker.
- [backend/ai/](backend/ai/) chứa detector, tracker, trích xuất đặc trưng và xử lý màu.
- [backend/realtime_gateway.py](backend/realtime_gateway.py) là entry point camera trực tiếp.
- [notebooks/workers/](notebooks/workers/) chứa notebook worker và script sinh notebook.
- [tests/](tests/) và [frontend/tests/](frontend/tests/) chứa kiểm thử cục bộ.
- [backend/README.md](backend/README.md) mô tả FastAPI và các đường chạy cũ. Render, Streamlit và RetinaNet vẫn có entry point riêng trong repo.

## Kiểm tra trước khi cập nhật

Từ thư mục gốc, dùng môi trường Python đã cài dependency của backend.

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -q
Set-Location frontend
node --test tests/*.test.cjs
npm exec -- tsc --noEmit
```

Sau khi sửa logic worker, sinh lại notebook bằng `python notebooks/workers/build_public_demo_worker.py` từ thư mục gốc. Để kiểm tra triển khai, đối chiếu heartbeat, mã job mới và kết quả của đúng job trên web. Quy trình và điều kiện cấu hình nằm trong [hướng dẫn worker](notebooks/PUBLIC_DEMO.md).
