"""Authenticated, bounded GPU queue worker. No Supabase credentials on Kaggle."""
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from uuid import UUID

import httpx

LOG = logging.getLogger(__name__)
MAX_BYTES = 48 * 1024 * 1024
MAX_VIDEO_EDGE = 1280
MAX_VIDEO_FPS = 10
MAX_VIDEO_SECONDS = 30
STAGES = {"preparing": "Chuẩn bị video", "loading_models": "Đang nạp RF-DETR", "loading_faces": "Đang nạp RetinaFace + AdaFace", "loading_clothing": "Đang nạp mô hình màu",
          "tracking": "Phát hiện người và tracking", "completed": "Đang lưu kết quả nhận diện"}


class RemoteAPIError(RuntimeError):
    def __init__(self, status_code=None):
        self.status_code = status_code
        message = ("Worker token bị từ chối; kiểm tra MULTICAM_WORKER_TOKEN" if status_code in (401, 403)
                   else f"API demo chưa sẵn sàng (HTTP {status_code})" if status_code
                   else "Không kết nối được API demo; kiểm tra Internet và máy chủ")
        super().__init__(message)


def apply_capture_metadata(result: dict, job: dict) -> None:
    """Keep unknown recording times unknown and never infer chronology from file order."""
    known = []
    for index, item in enumerate(job["inputs"]):
        camera = next(camera for camera in result["cameras"] if camera["camera_id"] == f"CAM-{index + 1}")
        camera["timeline_known"] = item.get("timeline_known", bool(item.get("source_path")))
        known.append(camera["timeline_known"])
        if item.get("location"):
            camera["location"] = item["location"]
        if item.get("source_kind"):
            camera["source_kind"] = item["source_kind"]
    if not all(known):
        result["links"] = []
        for track in result["tracks"]:
            track["global_person_id"] = None
            track["association_status"] = "unsynchronized"
        for camera in result["cameras"]:
            for frame in camera["frames"]:
                for detection in frame["detections"]:
                    detection["global_person_id"] = None
                    detection["association_status"] = "unsynchronized"


def normalize_video(source: Path, target: Path, *, max_seconds: int = MAX_VIDEO_SECONDS,
                    start_seconds: float = 0, max_edge: int = MAX_VIDEO_EDGE) -> None:
    """Decode a bounded time window and cap resolution, fps and output frames."""
    import cv2
    from .video_io import H264Writer
    capture = cv2.VideoCapture(str(source))
    writer = None
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not capture.isOpened() or not 1 <= fps <= 240 or min(width, height) < 16 or max(width, height) > 4096:
            raise ValueError("Video không hợp lệ hoặc độ phân giải vượt 4096px")
        scale = min(1, max_edge / max(width, height))
        size = tuple(max(2, int(value * scale) // 2 * 2) for value in (width, height))
        output_fps = min(MAX_VIDEO_FPS, fps)
        writer = H264Writer(target, output_fps, *size)
        if start_seconds and not capture.set(cv2.CAP_PROP_POS_MSEC, start_seconds * 1000):
            raise ValueError(f"Cannot seek to {start_seconds} seconds in {source.name}")
        written, next_time = 0, 0.0
        for index in range(min(int(fps * max_seconds), 7200)):
            ok, image = capture.read()
            if not ok: break
            timestamp = index / fps
            if timestamp + 1e-6 < next_time: continue
            writer.write(cv2.resize(image, size)); written += 1
            next_time += 1 / output_fps
            if written >= MAX_VIDEO_FPS * MAX_VIDEO_SECONDS: break
        if written < 3: raise ValueError("Video quá ngắn; cần ít nhất 3 ảnh giải mã được")
    finally:
        capture.release()
        if writer is not None: writer.close()


class RemoteWorker:
    def __init__(self, base_url: str, token: str, root: Path):
        if not base_url.startswith("https://"):
            raise ValueError("Worker requires HTTPS")
        self.endpoint = base_url.rstrip("/") + "/api/demo/worker"
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        # Never enable httpx DEBUG logging: signed upload/download URLs are capabilities.
        self.client = httpx.Client(timeout=30, follow_redirects=False)
        self.headers = {"Authorization": f"Bearer {token}"}
        self.child = None

    def stop_pipeline(self):
        if self.child is not None:
            if self.child.poll() is None:
                self.child.kill()
            self.child.wait()
            self.child.stdin.close()
            self.child = None

    def run_pipeline(self, manifest, output, context, deadline):
        if self.child is None or self.child.poll() is not None:
            self.stop_pipeline()
            log = self.root / "pipeline.log"
            with log.open("a", encoding="utf-8") as stream:
                self.child = subprocess.Popen(
                    [sys.executable, "-u", "-m", "backend.multicam.run", "--serve"],
                    stdin=subprocess.PIPE, stdout=stream, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8",
                )
        self.child.stdin.write(json.dumps({"manifest": str(manifest), "run_id": context["id"]}) + "\n")
        self.child.stdin.flush()
        marker = output / "exit.json"
        status = output / "status.json"
        next_report = 0
        while not marker.is_file():
            now = time.monotonic()
            if now >= deadline:
                raise TimeoutError("Quá 10 phút xử lý; đã dừng để tránh treo")
            if self.child.poll() is not None:
                raise RuntimeError("Tiến trình AI đã ngừng; xem pipeline.log trên Kaggle")
            if now >= next_report:
                state = json.loads(status.read_text(encoding="utf-8")) if status.is_file() else {}
                stage = state.get("stage", "starting")
                progress = state.get("progress", 0)
                self.api("progress", **context, stage=STAGES.get(stage, "Đang xử lý video"),
                         progress=0.05 + 0.8 * progress)
                LOG.info("%s | %s | %.0f%%", context["id"][:8], stage, 100 * progress)
                next_report = now + 5
            time.sleep(0.2)
        if json.loads(marker.read_text(encoding="utf-8"))["code"]:
            raise RuntimeError("Pipeline AI thất bại; xem pipeline.log trên Kaggle")
        return json.loads(status.read_text(encoding="utf-8"))

    def api(self, action, **fields):
        status = None
        for attempt in range(3):
            try:
                response = self.client.post(self.endpoint, headers=self.headers, json={"action": action, **fields})
                response.raise_for_status()
                return response.json()
            except httpx.HTTPError as error:
                status = error.response.status_code if isinstance(error, httpx.HTTPStatusError) else None
                if status in (401, 403) or attempt == 2:
                    raise RemoteAPIError(status) from None
                time.sleep(2)

    def download(self, url, path):
        count = 0
        with self.client.stream("GET", url) as response:
            if not response.is_success: raise RuntimeError("Không tải được video đầu vào")
            with path.open("wb") as stream:
                for chunk in response.iter_bytes():
                    count += len(chunk)
                    if count > MAX_BYTES: raise ValueError("Video vượt 48 MB")
                    stream.write(chunk)

    def upload_file(self, path: Path, url: str, content_type: str):
        """Stream one already-rendered asset directly; avoid ZIP copies and full-file RAM reads."""
        with path.open("rb") as stream:
            response = self.client.put(url, content=stream, headers={"Content-Type": content_type},
                                       timeout=httpx.Timeout(120, connect=10))
        if not response.is_success:
            raise RuntimeError("Không lưu được tệp kết quả")

    def process(self, job):
        from .report import render_overview, render_videos
        from .public_demo import build_public_demo_result
        identifier = str(UUID(job["id"]))
        # Each claim gets a private working directory; an interrupted claim may leave files.
        import tempfile
        workspace = Path(tempfile.mkdtemp(prefix=f"{identifier}-", dir=self.root))
        context = {"id": identifier, "claim": job["claim"]}
        started = time.monotonic()
        pipeline_started = False
        pipeline_finished = False
        job_completed = False
        ready_at = None
        render_upload_seconds = 0.0
        try:
            regions = json.loads(os.environ.get("MULTICAM_FAR_ROIS", "{}"))
            cameras = []
            for index, item in enumerate(job["inputs"]):
                camera_id = f"CAM-{index + 1}"
                raw, normalized = workspace / f"input-{index}.bin", workspace / f"{camera_id}.mp4"
                self.api("progress", **context, stage=f"Chuẩn bị camera {index + 1}", progress=0.02)
                self.download(item["url"], raw)
                legacy_roi = item.get("far_roi")
                far_rois = regions.get(item.get("name", ""), []) if legacy_roi is None else []
                # Preserve more detail for cameras with configured distant crops.
                normalize_video(raw, normalized, max_edge=1920 if legacy_roi is not None or far_rois else MAX_VIDEO_EDGE)
                cameras.append({"camera_id": camera_id, "name": item.get("name", f"Camera {index + 1}"), "video_path": str(normalized),
                                "timeline_start_seconds": item.get("timeline_start_seconds", 0),
                                "far_roi": legacy_roi, "far_rois": far_rois})
            manifest = workspace / "manifest.json"
            face_enabled = os.environ.get("MULTICAM_FACE_ENABLED", "0") == "1"
            face_checkpoint = os.environ.get("ADAFACE_CHECKPOINT") if face_enabled else None
            if face_enabled and (not face_checkpoint or not Path(face_checkpoint).is_file()):
                raise RuntimeError("AdaFace enabled but checkpoint missing; run face model setup before starting worker")
            detector_checkpoint = os.environ.get("MULTICAM_RFDETR_CHECKPOINT")
            if detector_checkpoint and not Path(detector_checkpoint).is_file():
                raise FileNotFoundError("Configured RF-DETR checkpoint is unavailable")
            manifest.write_text(json.dumps({"cameras": cameras, "device": "cuda", "frame_stride": 1,
                                           "attribute_interval_seconds": float(os.environ.get("MULTICAM_ATTRIBUTE_INTERVAL", "0")),
                                           "clothing_pose": os.environ.get("MULTICAM_CLOTHING_POSE") == "1",
                                           "clothing_method": os.environ.get("MULTICAM_CLOTHING_METHOD", "lab"),
                                           "clothing_opencv_upper": os.environ.get("MULTICAM_OPENCV_UPPER"),
                                           "clothing_opencv_lower": os.environ.get("MULTICAM_OPENCV_LOWER"),
                                           "clothing_schp_checkpoint": os.environ.get("MULTICAM_SCHP_CHECKPOINT"),
                                           "clothing_cnn_checkpoint": os.environ.get("MULTICAM_COLOR_CNN_CHECKPOINT"),
                                           "clothing_schp_source": os.environ.get("MULTICAM_SCHP_SOURCE"),
                                           "body_reid": os.environ.get("MULTICAM_BODY_REID") == "1",
                                           "checkpoint": detector_checkpoint,
                                           "person_checkpoint": os.environ.get("MULTICAM_PEOPLE_CHECKPOINT"),
                                           "tracker": os.environ.get("MULTICAM_TRACKER", "strongsort"),
                                           "person_from_coco": os.environ.get("MULTICAM_PERSON_FROM_COCO") == "1",
                                           "inference_resolution": 576 if detector_checkpoint else 768,
                                           "detection_threshold": float(os.environ.get("MULTICAM_DETECTION_THRESHOLD", "0.4")),
                                           "simulation": job.get("simulation", True),
                                           "face_enabled": face_enabled, "face_checkpoint": face_checkpoint,
                                           "provenance": job.get("provenance", "Guest-provided camera simulation; first 30 seconds")}),
                                encoding="utf-8")
            output_root = workspace / "runs"
            output_root.mkdir()
            output = output_root / identifier
            prepared = time.monotonic()
            pipeline_started = True
            state = self.run_pipeline(manifest, output, context, started + 600)
            pipeline_finished = True
            self.api("progress", **context, stage="Dựng video có khung bao và ID", progress=0.9)
            result = json.loads((output / "result.json").read_text())
            apply_capture_metadata(result, job)
            payload = build_public_demo_result(
                result, job.get("source", {"name": "Video khách tải lên", "url": ""}))
            outputs = {item["name"]: item["url"] for item in job["outputs"]}
            for camera in result["cameras"]:
                self.upload_file(output / camera["media_path"], outputs[f"{camera['camera_id']}-raw.mp4"], "video/mp4")
            # Publish searchable JSON and raw clips first. The web draws boxes from
            # this JSON over the raw video, so inference is useful before MP4 rendering.
            results = self.root / "results"
            results.mkdir(exist_ok=True)
            retained = results / f"{identifier}.json"
            pending = retained.with_suffix(".tmp")
            pending.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            pending.replace(retained)
            LOG.info("%s | search index ready: %s tracks | %s", identifier[:8], len(payload["tracks"]), retained)
            self.upload_file(retained, outputs["result.json"], "application/json")
            self.api("complete", **context, result_uploaded=True)
            job_completed = True
            ready_at = time.monotonic()
            LOG.info("%s results ready on web: %s tracks", identifier[:8], len(result["tracks"]))

            # Keep downloadable annotated MP4s, but render and upload them after the
            # browser result is available. These files are already compressed, so no ZIP.
            render_started = time.monotonic()
            try:
                render_videos(result, output)
                render_overview({**result, "tracks": result["tracks"][:12]}, output)
                for camera in result["cameras"]:
                    self.upload_file(output / camera["annotated_media_path"], outputs[f"{camera['camera_id']}.mp4"], "video/mp4")
                self.upload_file(output / "previews" / "clothing-overview.jpg", outputs["overview.jpg"], "image/jpeg")
                self.api("assets_ready", **context)
            except Exception:
                render_upload_seconds = time.monotonic() - render_started
                LOG.exception("%s | annotated files failed after web results were ready", identifier[:8])
                try:
                    self.api("assets_failed", **context)
                except Exception:
                    LOG.warning("%s | could not update optional asset status", identifier[:8])
            else:
                render_upload_seconds = time.monotonic() - render_started
                LOG.info("%s | annotated MP4s and overview ready", identifier[:8])
            LOG.info("%s completed: %s tracks", identifier[:8], len(result["tracks"]))
            LOG.info(
                "%s timing | prepare=%.2fs | models=%.3fs reused=%s | pipeline=%.2fs | "
                "result_ready=%.2fs | annotated_render_upload=%.2fs | total=%.2fs",
                identifier[:8], prepared - started, state["model_loading_seconds"], state["models_reused"],
                state["pipeline_seconds"], (ready_at or time.monotonic()) - started,
                render_upload_seconds, time.monotonic() - started,
            )
        except KeyboardInterrupt:
            if job_completed:
                try: self.api("assets_failed", **context)
                except Exception: LOG.warning("%s | could not update optional asset status", identifier[:8])
            else:
                try: self.api("fail", **context, message="Worker đã được dừng")
                except Exception: LOG.warning("%s | could not publish the stopped state", identifier[:8])
            raise
        except Exception as error:
            LOG.error("%s failed: %s", identifier[:8], type(error).__name__)
            if job_completed:
                try:
                    self.api("assets_failed", **context)
                except Exception:
                    LOG.warning("%s | could not update optional asset status", identifier[:8])
                LOG.warning("%s | web result remains available", identifier[:8])
                LOG.info("%s timing | result_ready=%.2fs | annotated_render_upload=%.2fs | total=%.2fs",
                         identifier[:8], (ready_at or time.monotonic()) - started,
                         render_upload_seconds, time.monotonic() - started)
            else:
                try:
                    self.api("fail", **context, message=str(error)[:250] if not isinstance(error, httpx.HTTPError) else "Lỗi truyền dữ liệu")
                except Exception:
                    LOG.warning("%s | could not publish the failed state", identifier[:8])
        finally:
            if pipeline_started and not pipeline_finished:
                self.stop_pipeline()
            # Exact per-job temporary directory, never the shared workspace/root.
            if workspace.parent == self.root and workspace.name.startswith(identifier + "-"):
                shutil.rmtree(workspace)

    def run(self):
        LOG.info("Public demo worker ready; polling every 5 seconds. Interrupt cell to stop.")
        last_idle = 0
        try:
            while True:
                try:
                    job = self.api("claim")["job"]
                except RemoteAPIError as error:
                    if error.status_code in (401, 403):
                        raise
                    LOG.warning("%s | retry in 30 seconds; no video claimed", error)
                    time.sleep(30)
                    continue
                if job: self.process(job)
                else:
                    if time.monotonic() - last_idle >= 60:
                        LOG.info("Worker alive | waiting for a video | no pending job")
                        last_idle = time.monotonic()
                    time.sleep(5)
        finally:
            self.stop_pipeline()
            self.client.close()
