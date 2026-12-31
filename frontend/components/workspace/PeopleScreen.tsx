"use client";

import { useMemo, useState } from "react";
import { useRouter } from "next/navigation";
import { ArrowRight, Search } from "lucide-react";
import { appearances, seconds } from "@/lib/evidence";
import { EMPTY_SEARCH, filterAppearances } from "@/lib/search-filters";
import { TrackPortrait } from "./TrackPortrait";
import { useWorkspace } from "./WorkspaceProvider";

export function PeopleScreen() {
  const app = useWorkspace();
  const router = useRouter();
  const [query, setQuery] = useState("");
  const [cameraId, setCameraId] = useState("");
  const [page, setPage] = useState(1);
  const result = app.job?.result;
  const rows = useMemo(() => result ? appearances(result) : [], [result]);
  const matches = useMemo(() => filterAppearances(rows, { ...EMPTY_SEARCH, query, cameraId }), [rows, query, cameraId]);
  const pageCount = Math.max(1, Math.ceil(matches.length / 12));
  const visiblePage = Math.min(page, pageCount);
  return <>
    <h1>Tìm người</h1>
    {result ? <>
      <section className="ct-panel ct-people-filters ct-quick-search">
        <label className="ct-search-field"><Search size={18} /><span className="ct-sr-only">Màu áo hoặc quần</span>
          <input type="search" value={query} onChange={event => { setQuery(event.target.value); setPage(1); }}
            maxLength={500} placeholder="Ví dụ: áo cam quần xanh" />
        </label>
        <label>Camera<select value={cameraId} onChange={event => { setCameraId(event.target.value); setPage(1); }}>
          <option value="">Tất cả camera</option>
          {result.cameras.map(camera => <option key={camera.camera_id} value={camera.camera_id}>{camera.name}</option>)}
        </select></label>
      </section>
      <p role="status">{matches.length ? `${matches.length} lượt xuất hiện` : "Không tìm thấy lượt xuất hiện phù hợp."}</p>
      <div className="ct-person-grid">{matches.slice((visiblePage - 1) * 12, visiblePage * 12).map(({ row }) => (
        <article className="ct-person-card" key={row.track.track_key}>
          <TrackPortrait row={row} />
          <div className="ct-person-body">
            <h2>{row.camera.name}</h2>
            <p>{seconds(row.first)} · L{row.track.local_track_id}</p>
            <p>Áo {row.track.clothing_colors?.upper?.label ?? "chưa rõ"} · Quần/váy {row.track.clothing_colors?.lower?.label ?? "chưa rõ"}</p>
            <button className="ct-button" onClick={() => {
              app.setSelection({ trackKey: row.track.track_key, cameraId: row.camera.camera_id,
                trackId: row.track.local_track_id, seconds: row.first, revision: Date.now() });
              router.push("/workspace");
            }}>Xem đoạn <ArrowRight size={15} /></button>
          </div>
        </article>
      ))}</div>
      {pageCount > 1 ? <div className="ct-pagination">
        <button disabled={visiblePage === 1} onClick={() => setPage(visiblePage - 1)}>Trước</button>
        <span>{visiblePage} / {pageCount}</span>
        <button disabled={visiblePage === pageCount} onClick={() => setPage(visiblePage + 1)}>Sau</button>
      </div> : null}
    </> : <p>Mở một cảnh mẫu hoặc phân tích video trong Giám sát để tìm người.</p>}
  </>;
}
