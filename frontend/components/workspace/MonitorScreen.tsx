"use client";

import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";
import { Maximize2, Minimize2, Play, Pause, Search, MapPinned, Video, X } from "lucide-react";
import { DEMO_SAMPLES } from "@/lib/demo-samples";
import type { DemoCamera } from "@/lib/public-demo";
import { appearances, cameraJourney, seconds, type Appearance } from "@/lib/evidence";
import { CameraVideo, type EvidenceCue } from './CameraVideo';
import { TrackPortrait } from './TrackPortrait';
import { CampusExplorer } from './CampusExplorer';
import { PeopleScreen } from './PeopleScreen';
import { Modal } from './Modal';
import { useWorkspace } from "./WorkspaceProvider";
import { HlsStream } from './HlsStream';
import { RealtimeCamera } from './RealtimeCamera';
import type { RealtimeConnection } from '@/lib/realtime';

type Feed = { zone?: string; id: string; name: string; src?: string; stream?: boolean; realtime?: RealtimeConnection; pendingRtsp?: boolean; poster?: string; location?: { lat: number; lng: number }; analysis?: DemoCamera };

export function MonitorScreen() {
  const app = useWorkspace();
  const [selectedId, setSelectedId] = useState('');
  const [mapOpen, setMapOpen] = useState(false);
  const [paused, setPaused] = useState(false);
  const [grid, setGrid] = useState("auto");
  const [fullscreen, setFullscreen] = useState(false);
  const wall = useRef<HTMLElement>(null);
  const [wallError, setWallError] = useState("");
  useEffect(() => {
    const update = () => setFullscreen(document.fullscreenElement === wall.current);
    document.addEventListener("fullscreenchange", update);
    return () => document.removeEventListener("fullscreenchange", update);
  }, []);
  async function toggleFullscreen(element: HTMLElement | null) {
    if (!element) return;
    setWallError("");
    try {
      if (document.fullscreenElement === element) await document.exitFullscreen();
      else await element.requestFullscreen();
    } catch {
      setWallError("Trình duyệt không mở được chế độ toàn màn hình.");
    }
  }
  function controlPlayback() {
    const next = !paused;
    for (const tile of Object.values(tiles.current)) for (const player of tile?.querySelectorAll('video') ?? []) { if (next) player.pause(); else void player.play().catch(() => {}); }
    setPaused(next);
  }
  const { searchOpen, setSearchOpen } = app;
  const [showRecording, setShowRecording] = useState(true);
  const [clipState, setClipState] = useState<{ source: string; cues: Record<string, EvidenceCue> }>({ source: '', cues: {} });
  const tiles = useRef<Record<string, HTMLElement | null>>({});
  const configured = app.data?.cameras ?? [];
  const hasStreams = configured.some(camera => camera.connection?.stream_url || camera.connection?.realtime_url);
  const result = (!hasStreams || showRecording) ? app.job?.result : undefined;
  const sourceId = result ? result.cameras[0]?.media_path ?? app.job?.id ?? '' : 'configured';
  const rows = useMemo(() => result ? appearances(result) : [], [result]);
  const reference = rows.find(row => row.track.track_key === app.selection?.trackKey);
  const personKey = reference?.track.track_key ?? '';
  const cues = clipState.source === sourceId ? clipState.cues : {};
  const journey = useMemo(() => result && personKey ? cameraJourney(result, app.notes, personKey) : null, [result, app.notes, personKey]);
  const ObservationList = journey?.synchronized ? 'ol' : 'ul';
  const index = app.data?.jobs.find(job => job.id === app.jobId);
  const sample = DEMO_SAMPLES[0];
  const allFeeds: Feed[] = result ? result.cameras.map(camera => {
    const config = index?.camera_snapshots?.[camera.camera_id];
    return { id: camera.camera_id, name: config?.name ?? camera.name, zone: config?.zone, src: camera.raw_media_path ?? camera.media_path,
      location: camera.location ?? config?.location, analysis: camera };
  }) : configured.length ? configured.map(camera => ({ id: camera.id, name: camera.name, zone: camera.zone, location: camera.location, src: camera.connection?.stream_url, stream: !!camera.connection?.stream_url, pendingRtsp: camera.source === 'rtsp', realtime: camera.connection?.realtime_url ? { url: camera.connection.realtime_url, token: camera.connection.realtime_token! } : undefined }))
    : sample.cameras.map((camera, i) => ({ id: `sample-${i}`, name: camera.name, src: `/demo/samples/${camera.file}`, poster: `/demo/samples/${camera.file.replace(/\.mp4$/, '.jpg')}` }));
  const feeds = allFeeds;
  const sampleMode = !!(result && app.replay) || (!result && !configured.length);
  const autoColumns = feeds.length <= 1 ? 1 : feeds.length <= 4 ? 2 : feeds.length <= 9 ? 3 : 4;
  const columns = grid === "auto" ? autoColumns : Math.min(feeds.length || 1, Number(grid));
  const sourceLabel = sampleMode ? "Video mẫu" : result ? "Phát lại" : "Nguồn đã cấu hình";
  function openEvidence(row: Appearance) {
    const duration = row.camera.duration_seconds;
    const start = Math.max(0, Math.min(row.first, Math.max(0, duration - .01)));
    const revision = (app.selection?.revision ?? 0) + 1;
    setSelectedId(row.camera.camera_id);
    setClipState(previous => ({ source: sourceId, cues: { ...(previous.source === sourceId ? previous.cues : {}), [row.camera.camera_id]: { seconds: start, until: Math.min(duration, Math.max(start + .25, row.last + 1 / Math.max(1, row.camera.fps))), revision } } }));
    app.setSelection({ trackKey: row.track.track_key, cameraId: row.camera.camera_id, trackId: row.track.local_track_id, seconds: start, revision });
    tiles.current[row.camera.camera_id]?.scrollIntoView({ block: 'nearest' });
  }
  function clearClip(id: string) {
    setClipState(previous => ({ source: sourceId, cues: Object.fromEntries(Object.entries(previous.cues).filter(([key]) => key !== id)) }));
    const player = tiles.current[id]?.querySelector('video'); if (player) { player.currentTime = 0; void player.play().catch(() => {}); }
  }
  return <>
    <div className="ct-monitor-heading ct-console-heading">
      <div>
        <h1>Giám sát khuôn viên</h1>
        <p className="ct-location-line">Đại học Cần Thơ · Khu II</p>
      </div>
      <span className="ct-operator-health" role="status" data-online={app.online === true}>
        <i aria-hidden="true" />{app.online === null ? "Đang kiểm tra worker AI" : app.online ? "Worker AI sẵn sàng" : "Worker AI chưa kết nối"}
      </span>
    </div>
    {searchOpen ? <Modal titleId="person-search-title" className="ct-search-drawer" onClose={() => setSearchOpen(false)}><div className="ct-drawer-head"><h2 id="person-search-title">Tìm người</h2><button aria-label="Đóng tìm người" onClick={() => setSearchOpen(false)}><X size={20} /></button></div><PeopleScreen embedded resultOverride={result ?? null} onLoadSample={async () => { await app.showReplay(); setShowRecording(true); }} onInspect={row => { openEvidence(row); setSearchOpen(false); requestAnimationFrame(() => tiles.current[row.camera.camera_id]?.focus({ preventScroll: true })); }} /></Modal> : null}
    <div className={`ct-monitor-layout ct-simple-monitor${mapOpen || reference ? " has-details" : ""}`}>
      <section ref={wall} className="ct-monitor-feeds ct-video-wall" aria-label="Tường camera">
        <div className="ct-wall-head">
          <div className="ct-wall-title">
            <h2>{sourceLabel}</h2>
            <span role="status">{feeds.length} nguồn</span>
          </div>
          <div className="ct-wall-tools">
            <select aria-label="Chọn cảnh mẫu" value="" onChange={event => {
              const scene = event.target.value;
              if (scene === "comparison" || scene === "mall" || scene === "campus") void app.showReplay(scene).then(() => { setShowRecording(true); setPaused(false); }).catch(failure => app.setError(failure.message));
            }}><option value="" disabled>Chọn video mẫu</option><option value="comparison">Trung tâm thương mại và khuôn viên</option><option value="mall">Trung tâm thương mại</option><option value="campus">Khuôn viên trường</option></select>
            {hasStreams && app.job?.result ? <button onClick={() => { setShowRecording(!showRecording); setPaused(false); }}>{showRecording ? 'Camera trực tiếp' : 'Kết quả đã mở'}</button> : null}
            <label className="ct-grid-picker">
              <span className="ct-sr-only">Bố cục camera</span>
              <select value={grid} onChange={event => setGrid(event.target.value)}>
                <option value="auto">Bố cục tự động</option>
                <option value="1">1 cột</option>
                <option value="2">2 cột</option>
                <option value="3">3 cột</option>
              </select>
            </label>
            <div className="ct-wall-buttons" role="group" aria-label="Điều khiển tường camera">
            <button type="button" onClick={controlPlayback} disabled={!feeds.some(feed => feed.src && !feed.realtime)} aria-label={paused ? "Phát các video" : "Tạm dừng các video"} title={paused ? "Phát các video" : "Tạm dừng các video"}>{paused ? <Play size={17}/> : <Pause size={17}/>}</button>
            {!fullscreen ? <>
              <button type="button" onClick={() => setMapOpen(!mapOpen)} aria-expanded={mapOpen} aria-label="Bản đồ" title="Bản đồ"><MapPinned size={17}/></button>
              <button type="button" onClick={() => setSearchOpen(true)} aria-label="Tìm người trong video đang xem" title="Tìm người"><Search size={17}/></button>
            </> : null}
            <button type="button" onClick={() => void toggleFullscreen(wall.current)} aria-label={fullscreen ? "Thoát toàn màn hình" : "Toàn màn hình"} title={fullscreen ? "Thoát toàn màn hình" : "Toàn màn hình"}>{fullscreen ? <Minimize2 size={17}/> : <Maximize2 size={17}/>}</button>
            </div>
          </div>
        </div>
        {wallError ? <p className="ct-wall-error" role="alert">{wallError}</p> : null}
        <div className="ct-camera-wall" data-columns={columns}>{feeds.map(camera => {
          const observation = journey?.rows.find(row => row.camera.camera_id === camera.id);
          return <article key={camera.id} ref={element => { tiles.current[camera.id] = element; }} tabIndex={-1} className={`ct-camera-tile${selectedId === camera.id ? ' is-selected' : ''}`} aria-label={camera.name}>
            <div className="ct-feed-heading">
              <h3 title={camera.name}>{camera.name}</h3>
              <span className="ct-feed-mode" data-mode={camera.realtime || camera.stream ? "stream" : camera.src ? "recording" : "waiting"}>
                {observation?.relationship === 'candidate' ? 'Đề xuất AI' : camera.realtime ? 'Luồng AI' : camera.stream ? 'HLS' : camera.pendingRtsp ? 'Chờ kết nối' : camera.analysis ? 'Đã phân tích' : camera.src ? 'Ghi sẵn' : 'Chưa có video'}
              </span>
              {camera.src || camera.realtime ? <button type="button" aria-label={`Toàn màn hình ${camera.name}`} title="Toàn màn hình hoặc thu nhỏ" onClick={() => void toggleFullscreen(tiles.current[camera.id])}><Maximize2 size={16} /></button> : null}
            </div>
            {camera.realtime ? <RealtimeCamera key={camera.realtime.url} connection={camera.realtime} name={camera.name} /> : camera.src ? camera.stream ? <HlsStream key={camera.src} src={camera.src} name={camera.name} /> : <CameraVideo key={camera.src} src={camera.src} poster={camera.poster} name={camera.name} analysis={camera.analysis} trackIds={journey?.rows.filter(row => row.camera.camera_id === camera.id).map(row => row.track.local_track_id) ?? []} showTrail={!!reference} cue={cues[camera.id]} /> : <div className="ct-monitor-empty"><Video size={24} /><p>{camera.pendingRtsp ? 'Đang chờ luồng HLS từ bộ kết nối camera' : 'Chưa có video'}</p><Link className="ct-button" href='/workspace/cameras'>Thiết lập camera</Link></div>}
            {observation ? <div className="ct-feed-evidence"><button onClick={() => openEvidence(observation)}><Play size={13} />{seconds(observation.first)}–{seconds(observation.last)} · Xem đoạn</button>{cues[camera.id] ? <button onClick={() => clearClip(camera.id)}>Xem toàn bộ</button> : null}</div> : null}
          </article>;
        })}</div>
        <div className="ct-wall-footer"><span>{sampleMode ? !result && sample.synchronized === false ? 'P-DESTRE · góc quay UAV · 3 phiên ghi hình độc lập, chưa đồng bộ' : 'Video mẫu · chưa kết nối camera tại trường' : result ? 'Phát lại video của phiên đã lưu' : configured.some(camera => camera.connection?.realtime_url) ? 'Phân tích tự động qua bộ kết nối · độ trễ hiển thị tại từng camera' : hasStreams ? 'Luồng HLS chỉ phát video · cần kết nối máy chủ AI để phân tích' : 'Nguồn camera đã cấu hình'}</span></div>
        {result && app.replay ? <details className="ct-source-credit"><summary>Nguồn video và giấy phép</summary><p>{result.source.name} · <a href={result.source.url} target="_blank" rel="noreferrer">Nguồn dữ liệu</a></p>{result.source.name.includes("PersonPath22") ? <p><a href="https://amazon-science.github.io/tracking-dataset/personpath22.html">PersonPath22 (ECCV 2022)</a> · <a href="https://creativecommons.org/licenses/by-nc/4.0/">CC BY-NC 4.0</a></p> : null}{result.source.name.includes("P-DESTRE") || result.source.url.includes("p-destre") ? <p>P-DESTRE (IEEE TIFS 2020) · <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a></p> : null}</details> : null}
        {!result && !configured.length ? <details className="ct-source-credit"><summary>Nguồn video và giấy phép sử dụng</summary><p>{sample.attribution ?? sample.source_name} <a href={sample.source_url} target="_blank" rel="noreferrer">Nguồn dữ liệu</a> · <a href={sample.license_url ?? sample.source_url} target="_blank" rel="noreferrer">{sample.license}</a></p><p>{sample.changes}</p></details> : null}
        {!result && app.job && app.job.status !== 'completed' ? <p className="ct-caption" role="status">{app.job.stage}</p> : null}
      </section>
      {mapOpen || reference ? <aside className="ct-monitor-rail" aria-label="Bản đồ và lần xuất hiện">
        {mapOpen ? <section className="ct-monitor-map"><div className="ct-section-head"><h2>Bản đồ Khu II</h2><button aria-label="Đóng bản đồ" onClick={() => setMapOpen(false)}><X size={16} /></button></div>
          <CampusExplorer key={sourceId || 'raw-samples'} cameras={feeds.map(camera => ({ ...camera, observation: journey?.rows.find(row => row.camera.camera_id === camera.id) }))} edges={journey?.edges ?? []} selectedId={selectedId} onOpenGrid={id => { const row = journey?.rows.find(row => row.camera.camera_id === id); if (row) openEvidence(row); else { setSelectedId(id); tiles.current[id]?.scrollIntoView({ block: 'nearest' }); tiles.current[id]?.focus({ preventScroll: true }); } }} />
          <p className="ct-map-note">{feeds.some(camera => camera.location) ? 'Chọn camera để xem video.' : 'Camera chưa có tọa độ tại trường.'} <Link href="/workspace/cameras">Thiết lập</Link></p>
        </section> : null}
        {reference && journey ? <section className="ct-monitor-route"><div className="ct-section-head"><h2>Người đã chọn</h2><button aria-label="Bỏ chọn người" onClick={() => { Object.keys(cues).forEach(clearClip); setClipState({ source: sourceId, cues: {} }); app.setSelection(null); setSelectedId(""); }}> <X size={16} /></button></div>
          <section className="ct-reference-person"><TrackPortrait row={reference} /><div><h3>{reference.camera.name} · L{reference.track.local_track_id}</h3><p>Áo {reference.track.clothing_colors?.upper?.label ?? 'chưa rõ'} · Quần {reference.track.clothing_colors?.lower?.label ?? 'chưa rõ'}</p><p>Khuôn mặt: {reference.track.face?.status === 'available' ? 'Có mẫu đạt chất lượng' : 'Chưa có mẫu đạt chất lượng'}</p></div></section>
          <ObservationList className="ct-observation-list">{journey.rows.map(row => <li key={row.track.track_key} data-relationship={row.relationship}><button className="ct-evidence-jump" onClick={() => openEvidence(row)}><TrackPortrait row={row} /><span><strong>{row.camera.name}</strong><span className="ct-observation-time">{seconds(row.first)}–{seconds(row.last)}</span><small>{row.relationship === 'candidate' ? 'Đề xuất từ AI · chờ xác nhận' : row.relationship === 'confirmed' ? 'Đã xác nhận' : 'Người tham chiếu'}</small></span><Play size={14} /></button></li>)}</ObservationList>
          <Link className="ct-button" href="/workspace/journey">Xem hành trình</Link>
        </section> : null}
      </aside> : null}
    </div>
  </>;
}
