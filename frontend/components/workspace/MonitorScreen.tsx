"use client";

import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";
import { Maximize2, Minimize2, Play, Pause, Video, X } from "lucide-react";
import type { DemoCamera } from "@/lib/public-demo";
import { appearances, cameraJourney, type Appearance } from "@/lib/evidence";
import { CameraVideo, type EvidenceCue } from './CameraVideo';
import { LiveDemoUpload } from "@/components/LiveDemoUpload";
import { Modal } from './Modal';
import { useWorkspace } from "./WorkspaceProvider";
import { HlsStream } from './HlsStream';
import { RealtimeCamera } from './RealtimeCamera';
import type { RealtimeConnection } from '@/lib/realtime';

type Feed = { zone?: string; id: string; name: string; src?: string; stream?: boolean; realtime?: RealtimeConnection; pendingRtsp?: boolean; poster?: string; location?: { lat: number; lng: number }; analysis?: DemoCamera };

export function MonitorScreen() {
  const app = useWorkspace();
  const [selectedId, setSelectedId] = useState('');
  const [analysisOpen, setAnalysisOpen] = useState(false);
  const [paused, setPaused] = useState(false);
  const [fullscreen, setFullscreen] = useState(false);
  const [expanded, setExpanded] = useState<string | null>(null);
  const wall = useRef<HTMLElement>(null);
  useEffect(() => {
    const update = () => setFullscreen(document.fullscreenElement === wall.current);
    document.addEventListener("fullscreenchange", update);
    return () => document.removeEventListener("fullscreenchange", update);
  }, []);
  useEffect(() => {
    if (!expanded) return;
    const close = (event: KeyboardEvent) => { if (event.key === "Escape") setExpanded(null); };
    document.addEventListener("keydown", close);
    return () => document.removeEventListener("keydown", close);
  }, [expanded]);
  async function toggleFullscreen(element: HTMLElement | null, target: string) {
    if (!element) return;
    try {
      if (document.fullscreenElement === element) await document.exitFullscreen();
      else if (expanded === target) setExpanded(null);
      else if (document.fullscreenEnabled) await element.requestFullscreen();
      else setExpanded(target);
    } catch {
      setExpanded(target);
    }
  }
  function controlPlayback() {
    const next = !paused;
    for (const tile of Object.values(tiles.current)) for (const player of tile?.querySelectorAll('video') ?? []) { if (next) player.pause(); else void player.play().catch(() => {}); }
    setPaused(next);
  }
  const [showRecording, setShowRecording] = useState(true);
  const tiles = useRef<Record<string, HTMLElement | null>>({});
  const configured = app.data?.cameras ?? [];
  const hasStreams = configured.some(camera => camera.connection?.stream_url || camera.connection?.realtime_url);
  const result = (!hasStreams || showRecording) ? app.job?.result : undefined;
  const rows = useMemo(() => result ? appearances(result) : [], [result]);
  const reference = rows.find(row => row.track.track_key === app.selection?.trackKey);
  const personKey = reference?.track.track_key ?? '';
  const selection = app.selection;
  const selectedCue = reference && selection ? {
    seconds: Math.max(0, Math.min(selection.seconds, reference.camera.duration_seconds - .01)),
    until: Math.min(reference.camera.duration_seconds, Math.max(selection.seconds + .25, reference.last + 1 / Math.max(1, reference.camera.fps))),
    revision: selection.revision,
    pause: true,
  } : undefined;
  const journey = useMemo(() => result && personKey ? cameraJourney(result, app.notes, personKey) : null, [result, app.notes, personKey]);
  const linked = journey?.rows.filter(row => row.camera.camera_id !== reference?.camera.camera_id) ?? [];
  function linkedCue(cameraId: string): EvidenceCue | undefined {
    const row = linked.find(item => item.camera.camera_id === cameraId);
    if (!row || !selection || !reference) return;
    const sharedTime = selection.seconds + reference.camera.timeline_start_seconds - row.camera.timeline_start_seconds;
    const time = journey?.synchronized && sharedTime >= row.first && sharedTime <= row.last ? sharedTime : row.first;
    return { seconds: time, until: row.last, revision: selection.revision, pause: true };
  }
  const link = result?.links.find(item => linked.some(row =>
    (item.from_track === personKey && item.to_track === row.track.track_key) ||
    (item.to_track === personKey && item.from_track === row.track.track_key)));
  const method = link?.method === "body_reid" ? "Body Re-ID" : link?.method === "face" ? "Khuôn mặt" : link?.method === "clothing" ? "Trang phục" : undefined;
  const index = app.data?.jobs.find(job => job.id === app.jobId);
  const feeds: Feed[] = result ? result.cameras.map(camera => {
    const config = index?.camera_snapshots?.[camera.camera_id];
    return { id: camera.camera_id, name: config?.name ?? camera.name, zone: config?.zone, src: camera.raw_media_path ?? camera.media_path,
      location: camera.location ?? config?.location, analysis: camera };
  }) : configured.map(camera => ({ id: camera.id, name: camera.name, zone: camera.zone, location: camera.location, src: camera.connection?.stream_url, stream: !!camera.connection?.stream_url, pendingRtsp: camera.source === 'rtsp', realtime: camera.connection?.realtime_url ? { url: camera.connection.realtime_url, token: camera.connection.realtime_token! } : undefined }));
  const sampleMode = app.job?.id === "sample-replay";
  const autoColumns = feeds.length <= 1 ? 1 : feeds.length <= 4 ? 2 : feeds.length <= 9 ? 3 : 4;
  const columns = autoColumns;
  const sourceLabel = sampleMode ? "Video mẫu" : result ? "Phát lại" : "Nguồn đã cấu hình";
  function selectPerson(cameraId: string, trackId: number, time: number) {
    const row = rows.find(item => item.camera.camera_id === cameraId && item.track.local_track_id === trackId);
    if (!row) return;
    const revision = (app.selection?.revision ?? 0) + 1;
    setSelectedId(cameraId);
    setPaused(true);
    for (const tile of Object.values(tiles.current)) tile?.querySelector("video")?.pause();
    app.setSelection({ trackKey: row.track.track_key, cameraId, trackId, seconds: time, revision });
  }
  return <>
    <div className="ct-monitor-heading ct-console-heading ct-quick-actions">
      <div><h1>Giám sát</h1><p className="ct-location-line">{sampleMode ? "Khu thử nghiệm · Video ghi sẵn" : "Campus Trace"}</p></div>
      <div className="ct-main-actions">
        {sampleMode ? <button type="button" className="ct-button" onClick={app.closeReplay}>Về giám sát</button> : null}
        <button type="button" className="ct-button ct-primary" onClick={() => setAnalysisOpen(true)}>Tải video lên</button>
      </div>
    </div>
    {analysisOpen ? <Modal titleId="clip-analysis-title" className="ct-analysis-dialog" onClose={() => setAnalysisOpen(false)}>
      <div className="ct-section-head"><h2 id="clip-analysis-title">Tải video lên</h2><button aria-label="Đóng" onClick={() => setAnalysisOpen(false)}><X size={20} /></button></div>
      <LiveDemoUpload onView={async access => { await app.openGuest(access); setShowRecording(true); setAnalysisOpen(false); }} />
    </Modal> : null}
    {feeds.length === 0 ? <section className="ct-panel ct-empty ct-source-empty">
      <Video size={28} aria-hidden="true" />
      <h2>{app.loading ? "Đang tải nguồn video…" : "Chưa có nguồn video"}</h2>
      {!app.loading ? <>
        <p>Kết nối camera để giám sát, hoặc tải video ghi sẵn để phân tích.</p>
        <Link href="/workspace/cameras" className="ct-button">Kết nối camera</Link>
        <button type="button" className="ct-button" onClick={() => void app.showReplay("muvi").catch(failure => app.setError(failure.message))}>Mở khu thử nghiệm</button>
      </> : null}
    </section> : <div className="ct-monitor-layout ct-simple-monitor">
      <section ref={wall} className={`ct-monitor-feeds ct-video-wall${expanded === "wall" ? " is-expanded" : ""}`} aria-label="Tường camera">
        <div className="ct-wall-head">
          <div className="ct-wall-title">
            <h2>{sourceLabel}</h2>
            <span role="status">{feeds.length} nguồn</span>
          </div>
          <div className="ct-wall-tools">
            {sampleMode ? <select aria-label="Đổi cảnh" value="" onChange={event => {
              const scene = event.target.value;
              if (scene === "muvi" || scene === "mall" || scene === "school") {
                void app.showReplay(scene).then(() => { setShowRecording(true); setPaused(false); }).catch(failure => app.setError(failure.message));
              }
            }}><option value="" disabled>Đổi cảnh</option><option value="muvi">Giao lộ MuVi</option><option value="mall">Trung tâm thương mại</option><option value="school">Khuôn viên trường</option></select> : null}
            {hasStreams && app.job?.result ? <button onClick={() => { setShowRecording(!showRecording); setPaused(false); }}>{showRecording ? 'Camera trực tiếp' : 'Video đã phân tích'}</button> : null}
            <div className="ct-wall-buttons" role="group" aria-label="Điều khiển camera">
            <button type="button" onClick={controlPlayback} disabled={!feeds.some(feed => feed.src && !feed.realtime)} aria-label={paused ? "Phát các video" : "Tạm dừng các video"} title={paused ? "Phát các video" : "Tạm dừng các video"}>{paused ? <Play size={17}/> : <Pause size={17}/>}</button>
            <button type="button" onClick={() => void toggleFullscreen(wall.current, "wall")} aria-label={fullscreen || expanded === "wall" ? "Thoát toàn màn hình" : "Toàn màn hình"}>{fullscreen || expanded === "wall" ? <Minimize2 size={17}/> : <Maximize2 size={17}/>}</button>
            </div>
          </div>
        </div>
        <div className="ct-camera-wall" data-columns={columns}>{feeds.map(camera => {
          const observation = journey?.rows.find(row => row.camera.camera_id === camera.id);
          return <article key={camera.id} ref={element => { tiles.current[camera.id] = element; }} tabIndex={-1} className={`ct-camera-tile${selectedId === camera.id ? ' is-selected' : ''}${expanded === camera.id ? ' is-expanded' : ''}`} aria-label={camera.name}>
            <div className="ct-feed-heading">
              <h3 title={camera.name}>{camera.name}</h3>
              <span className="ct-feed-mode" data-mode={camera.realtime || camera.stream ? "stream" : camera.src ? "recording" : "waiting"}>
                {observation?.relationship === 'candidate' ? 'Đề xuất AI' : camera.realtime ? 'Luồng AI' : camera.stream ? 'HLS' : camera.pendingRtsp ? 'Chờ kết nối' : camera.analysis ? 'Đã phân tích' : camera.src ? 'Ghi sẵn' : 'Chưa có video'}
              </span>
              {camera.src || camera.realtime ? <button type="button" aria-label={`Toàn màn hình ${camera.name}`} title="Toàn màn hình hoặc thu nhỏ" onClick={() => void toggleFullscreen(tiles.current[camera.id], camera.id)}><Maximize2 size={16} /></button> : null}
            </div>
            {camera.realtime ? <RealtimeCamera key={camera.realtime.url} connection={camera.realtime} name={camera.name} /> : camera.src ? camera.stream ? <HlsStream key={camera.src} src={camera.src} name={camera.name} /> : <CameraVideo key={camera.src} src={camera.src} poster={camera.poster} name={camera.name} analysis={camera.analysis} trackIds={journey?.rows.filter(row => row.camera.camera_id === camera.id).map(row => row.track.local_track_id) ?? []} showTrail={false} onSelectTrack={(id, time) => selectPerson(camera.id, id, time)} cue={selection?.cameraId === camera.id ? selectedCue : linkedCue(camera.id)} /> : <div className="ct-monitor-empty"><Video size={24} /><p>{camera.pendingRtsp ? 'Đang chờ luồng HLS từ bộ kết nối camera' : 'Chưa có video'}</p><Link className="ct-button" href='/workspace/cameras'>Thiết lập camera</Link></div>}
          </article>;
        })}</div>
        {result ? <div className="ct-person-selection" aria-live="polite">
          {reference ? <><strong>{linked.length && reference.track.global_person_id ? reference.track.global_person_id + " · " : ""}{reference.camera.name} / L{reference.track.local_track_id}</strong>
            <span>{linked.length ? linked.map(row => `${row.camera.name} / L${row.track.local_track_id}`).join(", ") + (method ? ` · Ghép bằng ${method === "Body Re-ID" ? "ngoại hình" : method.toLowerCase()}` : "") : "Chưa có gợi ý ở camera khác"}</span>
            <button type="button" onClick={() => { app.setSelection(null); setSelectedId(""); }}>Bỏ chọn</button></>
            : <span>Bấm vào khung người để xem ghép giữa các camera.</span>}
        </div> : null}
        <div className="ct-wall-footer"><span>{sampleMode ? "Kết quả thử nghiệm từ video ghi sẵn" : result ? 'Phát lại video của phiên đã lưu' : configured.some(camera => camera.connection?.realtime_url) ? 'Phân tích tự động qua bộ kết nối · độ trễ hiển thị tại từng camera' : hasStreams ? 'Luồng HLS chỉ phát video · cần kết nối máy chủ AI để phân tích' : 'Nguồn camera đã cấu hình'}</span></div>
        {result && app.replay ? <details className="ct-source-credit"><summary>Nguồn video và giấy phép</summary><p>{result.source.name}{result.source.url ? <> · <a href={result.source.url} target="_blank" rel="noreferrer">Nguồn dữ liệu</a></> : null}{result.source.url.includes("multi-view-pedestrian-tracking") ? <> · <a href="https://creativecommons.org/licenses/by-nc/3.0/">CC BY-NC 3.0</a> · Có thêm khung phát hiện</> : null}</p>{result.source.name.includes("PersonPath22") ? <p><a href="https://amazon-science.github.io/tracking-dataset/personpath22.html">PersonPath22 (ECCV 2022)</a> · <a href="https://creativecommons.org/licenses/by-nc/4.0/">CC BY-NC 4.0</a></p> : null}{result.source.name.includes("P-DESTRE") || result.source.url.includes("p-destre") ? <p>P-DESTRE (IEEE TIFS 2020) · <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a></p> : null}</details> : null}
        {!result && app.job && app.job.status !== 'completed' ? <p className="ct-caption" role="status">{app.job.stage}</p> : null}
      </section>
    </div>}
  </>;
}
