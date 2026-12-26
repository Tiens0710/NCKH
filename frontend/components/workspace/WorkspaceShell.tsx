"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useState } from "react";
import { Building2, Camera, Download, Menu, Search, Video, X, History, Settings2 } from "lucide-react";
import { downloadJson, useWorkspace } from "./WorkspaceProvider";
import { Modal } from "./Modal";

const navigation = [
  { href: "/workspace", label: "Giám sát", Icon: Camera },
  { href: "/workspace/videos", label: "Phân tích video", Icon: Video },
  { href: "/workspace/people", label: "Tìm người", Icon: Search },
  { href: "/workspace/history", label: "Kết quả đã lưu", Icon: History },
];
export function WorkspaceShell({ children }: { children: React.ReactNode }) {
  const path = usePathname();
  const app = useWorkspace();
  const [menu, setMenu] = useState(false);
  const [settings, setSettings] = useState(false);
  const [busy, setBusy] = useState(false);
  const [name, setName] = useState("Đại học Cần Thơ · Khu II");
  async function create() {
    setBusy(true); app.setError("");
    try { await app.create(name); setSettings(false); }
    catch (failure) { app.setError((failure as Error).message); }
    finally { setBusy(false); }
  }
  async function restore(file?: File) {
    if (!file) return;
    setBusy(true); app.setError("");
    try { if (file.size > 4096) throw new Error("File không hợp lệ."); const saved = JSON.parse(await file.text());
      if (saved.kind !== "campus-trace-workspace") throw new Error("Chọn file sao lưu quyền truy cập Campus Trace.");
      await app.restore(saved); setSettings(false);
    } catch (failure) { app.setError((failure as Error).message); }
    finally { setBusy(false); }
  }
  return <div className="ct-app ct-operator ct-glass ct-simple">
    <a className="ct-skip" href="#main-content">Đến nội dung chính</a>
    <header className="ct-header"><div className="ct-header-inner">
      <Link href="/workspace" className="ct-brand"><Building2 size={22} strokeWidth={1.7} /><span>Campus Trace<small>Đại học Cần Thơ</small></span></Link>
      <div className="ct-header-actions">
        <span className="ct-gpu" role="status"><i className={app.online ? "online" : ""} />{app.online === null ? "Đang kiểm tra AI" : app.online ? "AI sẵn sàng" : "AI chưa kết nối"}</span>
        <button className="ct-workspace-switch" onClick={() => setSettings(true)}><Settings2 size={16} /><span>Cài đặt</span></button>
        <button className="ct-mobile-menu" aria-label={menu ? "Đóng điều hướng" : "Mở điều hướng"} aria-expanded={menu} onClick={() => setMenu(!menu)}>{menu ? <X /> : <Menu />}</button>
      </div>
    </div></header>
    <nav className={`ct-navigation ${menu ? "is-open" : ""}`} aria-label="Chức năng chính"><div>
      {navigation.map(({ href, label, Icon }) => <Link key={href} href={href} aria-current={path === href || href === "/workspace/people" && path === "/workspace/journey" ? "page" : undefined} onClick={() => { setMenu(false); app.setSearchOpen(false); }}><Icon size={18} />{label}</Link>)}
      <div className="ct-nav-tail"><Link href="/workspace/cameras" aria-current={path === "/workspace/cameras" ? "page" : undefined} onClick={() => setMenu(false)}><Settings2 size={17} />Thiết lập camera</Link><button className="ct-nav-settings" onClick={() => { setMenu(false); setSettings(true); }}>Quyền truy cập</button></div>
    </div></nav>
    <main id="main-content" className="ct-main">
      {app.error ? <div className="ct-message ct-error" role="alert"><span>{app.error}</span><button onClick={() => { app.setError(""); void app.refresh().catch(failure => app.setError(failure.message)); }}>Thử lại</button></div> : null}
      {children}
    </main>
    {settings ? <Modal titleId="workspace-settings-title" onClose={() => !busy && setSettings(false)}>
      <div className="ct-section-head"><h2 id="workspace-settings-title">Không gian làm việc</h2><button aria-label="Đóng" onClick={() => setSettings(false)}><X size={18} /></button></div>
      {app.access ? <><p>{app.data?.name ?? "Không gian đang mở"}. Camera, lịch sử và ghi chú được lưu trên máy chủ. Trình duyệt chỉ giữ quyền truy cập.</p>
        <button className="ct-button ct-primary" onClick={() => downloadJson({ kind: "campus-trace-workspace", ...app.access }, "campus-trace-access.json")}><Download size={16} />Sao lưu quyền truy cập</button>
        <p className="ct-muted">Tệp này cho phép truy cập dữ liệu từ thiết bị khác. Vui lòng lưu giữ ở nơi an toàn. Hiện chưa hỗ trợ phân quyền theo vai trò.</p></> : null}
      {!app.access ? <><label>Tên không gian<input value={name} maxLength={80} onChange={event => setName(event.target.value)} /></label>
        <button className="ct-button ct-primary" disabled={busy || !name.trim()} onClick={create}>{busy ? "Đang tạo…" : "Tạo không gian riêng"}</button></> : null}
      <label className="ct-file-control">Mở từ file sao lưu<input type="file" accept="application/json,.json" disabled={busy} onChange={event => { void restore(event.target.files?.[0]); event.currentTarget.value = ""; }} /></label>
      <p className="ct-muted">Mỗi không gian có quyền truy cập riêng. Tệp quyền truy cập và thông tin đăng nhập camera cần được giữ riêng tư.</p>
    </Modal> : null}
  </div>;
}
