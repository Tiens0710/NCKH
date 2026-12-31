import type { DemoCamera, DemoDetection } from "./public-demo";

export function visibleFaceBoxes(frame?: DemoCamera["frames"][number]) {
  if (!frame) return [];
  return (frame.face_boxes ?? []).filter(([x1, y1, x2, y2]) => {
    if (![x1, y1, x2, y2].every(Number.isFinite) || x2 <= x1 || y2 <= y1) return false;
    // Older jobs may contain whole-person predictions in face_boxes. Require
    // a head-sized proposal in the upper region of exactly one detected person.
    const owners = frame.detections.filter(({ xyxy: [left, top, right, bottom] }) => {
      const height = bottom - top;
      return x1 >= left && x2 <= right && y1 >= top - .08 * height && y2 <= top + .45 * height
        && y2 - y1 <= .35 * height;
    });
    return owners.length === 1;
  });
}

export function overlayFrame(camera: DemoCamera, seconds: number) {
  let frame: DemoCamera["frames"][number] | undefined;
  let previous: DemoCamera["frames"][number] | undefined;
  for (const item of camera.frames) {
    if (item.time_seconds > seconds + 1e-6) break;
    previous = frame; frame = item;
  }
  if (!frame) return;
  const interval = previous ? frame.time_seconds - previous.time_seconds
    : camera.frames.length > 1 ? camera.frames[1].time_seconds - camera.frames[0].time_seconds : 1 / camera.fps;
  if (seconds - frame.time_seconds > Math.max(1 / camera.fps, interval) * 1.5) return;
  return frame;
}

export function visibleDetections(camera: DemoCamera, seconds: number, focusedId: number | null, hideAll = false): DemoDetection[] {
  if (hideAll) return [];
  const frame = overlayFrame(camera, seconds);
  if (!frame) return [];
  return frame.detections.filter(detection => focusedId === null || detection.local_track_id === focusedId);
}
