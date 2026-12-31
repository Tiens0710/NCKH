import type { Metadata } from "next";
import Link from "next/link";
import { LiveDemoUpload } from "@/components/LiveDemoUpload";
import "./public-demo.css";

export const metadata: Metadata = {
  title: "Chạy AI · Campus Trace",
  description: "Chọn video, gửi sang worker Kaggle và xem kết quả phân tích.",
};

export default function DemoPage() {
  return <main id="main-content" className="pd-page">
    <a className="pd-skip-link" href="#upload-videos">Đến khu vực xử lý video</a>
    <header className="pd-topbar"><Link className="pd-brand" href="/workspace">Campus Trace · Giám sát</Link></header>
    <section className="pd-live-intro"><h1>Chạy AI</h1>
      <p>Chọn video, gửi xử lý và xem kết quả ngay trên trang này.</p></section>
    <LiveDemoUpload />
    <footer className="pd-live-footer">Nghiên cứu phi thương mại · Ngoại hình ước lượng, không xác minh danh tính.</footer>
  </main>;
}
