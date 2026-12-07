"""Local experiment API. CPU/GPU inference is isolated in a worker process."""
import json
import os
import shutil
import subprocess
import sys
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from filelock import Timeout

from backend.multicam.storage import ROOT, read_json, write_json
from backend.multicam.jobs import guard, reconcile_lock, reconcile_run

router = APIRouter(prefix="/api/multicam", tags=["multi-camera experiments"])
PROJECT_ROOT = Path(__file__).resolve().parents[3]
LIMIT = 48 * 1024 * 1024


def run_dir(run_id: UUID) -> Path:
    path = ROOT / str(run_id)
    if not (path / "status.json").is_file():
        raise HTTPException(404, "Experiment not found")
    return path


def launch(output: Path, *, demo: bool = False, manifest: Path | None = None) -> dict:
    try:
        with guard(ROOT):
            reconcile_lock(ROOT)
            return _launch_locked(output, demo=demo, manifest=manifest)
    except (Timeout, RuntimeError, ValueError, OSError) as error:
        raise HTTPException(503, str(error)) from error


def _launch_locked(output: Path, *, demo: bool, manifest: Path | None) -> dict:
    ROOT.mkdir(parents=True, exist_ok=True)
    lock = ROOT / "active.lock"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise HTTPException(409, "Đã có một phiên đang xử lý. Hãy đợi phiên đó hoàn thành.")
    with os.fdopen(descriptor, "w") as file:
        file.write(output.name)
    state = {"run_id": output.name, "status": "queued", "stage": "queued", "progress": 0,
             "updated_at": datetime.now(timezone.utc).isoformat()}
    command = [sys.executable, "-u", "-m", "backend.multicam.run", "--run-id", output.name, "--reserved"]
    command += ["--demo"] if demo else ["--manifest", str(manifest)]
    process = None
    try:
        write_json(output / "status.json", state)
        with (output / "worker.log").open("ab") as log:
            process = subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT,
                             creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        write_json(output / "owner.json", {"pid": process.pid, "run_id": output.name})
    except Exception as error:
        if process is not None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        lock.unlink(missing_ok=True)
        with suppress(OSError):
            write_json(output / "status.json", {**state, "status": "failed", "message": str(error)})
        raise HTTPException(503, "Cannot launch inference worker") from error
    return state


@router.get("/runs")
def list_runs() -> list[dict]:
    rows = []
    try:
        with guard(ROOT):
            reconcile_lock(ROOT)
            for path in ROOT.glob("*/status.json"):
                try:
                    UUID(path.parent.name)
                    rows.append(reconcile_run(path.parent))
                except (ValueError, OSError):
                    continue
    except (Timeout, RuntimeError, ValueError, OSError) as error:
        raise HTTPException(503, str(error)) from error
    return sorted(rows, key=lambda item: item.get("updated_at", ""), reverse=True)[:30]


@router.post("/demo", status_code=202)
def start_demo() -> dict:
    return launch(ROOT / str(uuid4()), demo=True)


@router.post("/upload", status_code=202)
async def upload_experiment(files: list[UploadFile] = File(...), offsets: str = Form("[]")) -> dict:
    if not 2 <= len(files) <= 8:
        raise HTTPException(400, "Chọn từ 2 đến 8 video cho các camera")
    try:
        times = json.loads(offsets)
        if times == []:
            # No automatic chronology for actual uploaded videos: require capture offsets.
            raise ValueError("Missing offsets")
        if not isinstance(times, list) or len(times) != len(files) or any(
            isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 86400 for value in times
        ):
            raise ValueError("Invalid offsets")
    except (ValueError, TypeError):
        raise HTTPException(400, "Nhập mốc bắt đầu (giây) cho từng video")
    suffixes = [Path(upload.filename or "").suffix.lower() for upload in files]
    if any(suffix not in {".mp4", ".avi", ".mov", ".mkv", ".webm"} for suffix in suffixes):
        raise HTTPException(400, "Định dạng video không được hỗ trợ")
    output = ROOT / str(uuid4())
    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    try:
        cameras = []
        for index, upload in enumerate(files):
            path = inputs / f"CAM-{index + 1:02d}{suffixes[index]}"
            size = 0
            with path.open("wb") as target:
                while chunk := await upload.read(1024 * 1024):
                    size += len(chunk)
                    if size > LIMIT:
                        raise HTTPException(413, "Mỗi video tối đa 48 MB")
                    target.write(chunk)
            if size == 0:
                raise HTTPException(400, "Video rỗng")
            cameras.append({"camera_id": f"CAM-{index + 1:02d}", "name": f"Camera {index + 1}",
                            "video_path": path.name, "timeline_start_seconds": times[index]})
        manifest = inputs / "manifest.json"
        write_json(manifest, {"cameras": cameras})
        return launch(output, manifest=manifest)
    except BaseException:
        # Only this newly-created UUID staging directory; failed worker logs are preserved.
        if output.parent == ROOT and not (output / "status.json").exists():
            shutil.rmtree(output)
        raise
    finally:
        for upload in files:
            await upload.close()


@router.get("/runs/{run_id}")
def get_run(run_id: UUID) -> dict:
    output = run_dir(run_id)
    try:
        with guard(ROOT):
            state = reconcile_run(output)
            reconcile_lock(ROOT)
    except (Timeout, RuntimeError, ValueError, OSError) as error:
        raise HTTPException(503, str(error)) from error
    log = output / "worker.log"
    if log.exists():
        with log.open("rb") as file:
            file.seek(max(0, log.stat().st_size - 6000))
            state["log_tail"] = file.read().decode("utf-8", errors="replace")
    return state


@router.get("/runs/{run_id}/result")
def get_result(run_id: UUID) -> dict:
    output = run_dir(run_id)
    if read_json(output / "status.json")["status"] != "completed":
        raise HTTPException(409, "Experiment has not completed")
    if not (output / "result.json").is_file():
        raise HTTPException(409, "Result file is missing. Please run this experiment again.")
    result = read_json(output / "result.json")
    from backend.multicam.face import public_face_summary
    for track in result.get("tracks", []):
        if "face" in track:
            track["face"] = public_face_summary(track["face"])
    return result


@router.get("/runs/{run_id}/assets/{asset_path:path}")
def get_asset(run_id: UUID, asset_path: str) -> FileResponse:
    output = run_dir(run_id)
    path = (output / asset_path).resolve()
    if not path.is_relative_to(output.resolve()) or not asset_path.startswith(("media/", "crops/")) or not path.is_file():
        raise HTTPException(404, "Asset not found")
    return FileResponse(path)
