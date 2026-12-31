"use client";
import { useEffect, useId, useMemo, useRef, useState } from 'react';
import type { DemoCamera } from '@/lib/public-demo';
import { replayFrame, trackTrail } from '@/lib/track-trail';
import { visibleFaceBoxes } from '@/lib/person-overlay';

export type EvidenceCue = { seconds: number; until: number; revision: number; pause?: boolean };
export function CameraVideo({ src, poster, name, analysis, trackIds, showTrail, cue, onSelectTrack }: {
  src: string; poster?: string; name: string; analysis?: DemoCamera; trackIds: number[]; showTrail: boolean; cue?: EvidenceCue; onSelectTrack?: (id: number, time: number) => void;
}) {
  const video = useRef<HTMLVideoElement>(null);
  const [time, setTime] = useState(0);
  const [seeking, setSeeking] = useState(false);
  const [dimensions, setDimensions] = useState({ width: 640, height: 384 });
  const marker = useId().replaceAll(':', '');
  const frame = useMemo(() => !seeking && analysis ? replayFrame(analysis, time) : undefined, [analysis, seeking, time]);
  const trails = useMemo(() => showTrail && analysis ? trackIds.flatMap(id => trackTrail(analysis, id, time).map(points => ({ id, points }))) : [], [analysis, trackIds, time, showTrail]);
  const seekSeconds = cue?.seconds;
  const seekRevision = cue?.revision;
  const pauseOnSeek = cue?.pause;
  useEffect(() => {
    const player = video.current;
    if (seekSeconds === undefined || !player) return;
    const seek = () => { player.currentTime = Math.min(seekSeconds, Math.max(0, player.duration - .01)); if (pauseOnSeek) player.pause(); else void player.play().catch(() => {}); };
    if (player.readyState >= 1) seek(); else player.addEventListener('loadedmetadata', seek, { once: true });
    return () => player.removeEventListener('loadedmetadata', seek);
  }, [seekSeconds, seekRevision, pauseOnSeek]);
  return <div className="ct-trail-video"><video ref={video} className="ct-monitor-player" src={src} poster={poster} controls controlsList={analysis?.raw_media_path ? "nofullscreen" : undefined} disablePictureInPicture={!!analysis?.raw_media_path} autoPlay muted loop={!cue} playsInline preload="metadata" aria-label={`Video ${name}`}
    onLoadedMetadata={event => setDimensions({ width: event.currentTarget.videoWidth, height: event.currentTarget.videoHeight })}
    onTimeUpdate={event => { setTime(event.currentTarget.currentTime); if (cue && event.currentTarget.currentTime >= cue.until) event.currentTarget.pause(); }} onSeeking={() => setSeeking(true)} onSeeked={event => { setTime(event.currentTarget.currentTime); setSeeking(false); }} />
    {analysis ? <svg className="ct-trail-overlay" viewBox={`0 0 ${analysis.width || dimensions.width} ${analysis.height || dimensions.height}`} preserveAspectRatio="xMidYMid meet" aria-hidden={onSelectTrack ? undefined : true}>
      <defs><marker id={marker} markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0 0 L7 3.5 L0 7 Z" fill="#39d8ff" /></marker></defs>
      {!seeking && trails.map((trail, i) => <polyline key={`${trail.id}-${i}`} data-track-id={trail.id} points={trail.points.map(point => point.join(',')).join(' ')} fill="none" stroke="#39d8ff" strokeWidth="3" strokeLinejoin="round" strokeLinecap="round" markerEnd={`url(#${marker})`} />)}
      {analysis.raw_media_path ? frame?.detections.filter(detection => detection.xyxy.length === 4 && detection.xyxy.every(Number.isFinite)).map((detection, index) => {
        const [x1,y1,x2,y2] = detection.xyxy;
        if (x2 <= x1 || y2 <= y1) return null;
        const selected = detection.local_track_id !== null && trackIds.includes(detection.local_track_id);
        const color = selected ? '#39d8ff' : '#90f284';
        const id = detection.local_track_id;
        const select = onSelectTrack && id !== null ? () => onSelectTrack(id, time) : undefined;
        return <g key={index} data-person-id={id ?? 'untracked'} className={select ? "ct-track-target" : undefined}
          role={select ? "button" : undefined} tabIndex={select ? 0 : undefined} aria-label={select ? `Chọn người L${id}` : undefined}
          onClick={select} onKeyDown={select ? event => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); select(); } } : undefined}><rect x={x1} y={y1} width={x2-x1} height={y2-y1} fill="none" stroke={color} strokeWidth={selected ? 3 : 2} />
          <text x={x1+3} y={Math.max(16,y1-5)} fontSize={16} fill={color} stroke="#111" strokeWidth={3} paintOrder="stroke">{detection.local_track_id === null ? 'Người' : `L${detection.local_track_id}`} · {Math.round(detection.score*100)}%</text></g>;
      }) : null}
      {analysis.raw_media_path ? visibleFaceBoxes(frame).map(([x1, y1, x2, y2], index) => (
        <rect key={index} x={x1} y={y1} width={x2-x1} height={y2-y1} fill="none" stroke="#ffc857" strokeWidth={2} />
      )) : null}
    </svg> : null}
  </div>;
}
