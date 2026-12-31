# Campus Trace Web

Từ thư mục này, chạy:

```powershell
npm ci
npm run dev
```

Mở [Giám sát cục bộ](http://localhost:3000/workspace). Hai màn hình chính là **Giám sát** và **Tìm người**. Dùng **Tải video lên** để gửi clip, hoặc mở **Khu thử nghiệm** để xem lại dữ liệu mẫu.

Để xử lý clip, cấu hình Supabase và khóa worker ở phía server, rồi khởi động worker Kaggle theo [hướng dẫn worker](../notebooks/PUBLIC_DEMO.md). Các biến FastAPI trong `.env.local.example` phục vụ các API cũ qua proxy. `NEXT_PUBLIC_API_URL` chỉ chứa URL công khai.

```powershell
node --test tests/*.test.cjs
npm exec -- tsc --noEmit
```
