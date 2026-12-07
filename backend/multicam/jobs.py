"""Recover interrupted workers without killing or unlocking a live process."""
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

from filelock import FileLock

from .storage import read_json, write_json


def guard(root: Path) -> FileLock:
    root.mkdir(parents=True, exist_ok=True)
    return FileLock(str(root / ".jobs.guard"), timeout=5)


def process_alive(pid: int) -> bool | None:
    if pid <= 0:
        return None
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        api = ctypes.WinDLL("kernel32", use_last_error=True)
        api.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        api.OpenProcess.restype = wintypes.HANDLE
        api.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        api.GetExitCodeProcess.restype = wintypes.BOOL
        api.CloseHandle.argtypes = [wintypes.HANDLE]
        api.CloseHandle.restype = wintypes.BOOL
        handle = api.OpenProcess(0x1000, False, pid)
        if not handle:
            # Access denied is not evidence that a worker is dead.
            return False if ctypes.get_last_error() == 87 else None
        try:
            code = wintypes.DWORD()
            if not api.GetExitCodeProcess(handle, ctypes.byref(code)):
                return None
            return code.value == 259
        finally:
            api.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return None


def reconcile_run(output: Path) -> dict:
    state = read_json(output / "status.json")
    if state.get("status") not in {"queued", "running"}:
        return state
    owner = output / "owner.json"
    pid = read_json(owner).get("pid") if owner.is_file() else state.get("pid")
    alive = process_alive(pid) if isinstance(pid, int) else None
    if pid is None:
        try:
            updated = datetime.fromisoformat(state["updated_at"])
            if updated.tzinfo is not None and (datetime.now(timezone.utc) - updated).total_seconds() > 120:
                alive = False
        except (ValueError, KeyError, TypeError):
            pass
    if alive is False:
        state.update(status="failed", stage="failed", updated_at=datetime.now(timezone.utc).isoformat(),
                     message="Worker đã thoát trước khi hoàn thành. Bạn có thể chạy lại phiên xử lý.")
        write_json(output / "status.json", state)
    return state


def reconcile_lock(root: Path) -> None:
    """Caller holds guard(root), serializing recovery with new API launches."""
    lock = root / "active.lock"
    if not lock.is_file():
        return
    run_id = lock.read_text(encoding="utf-8").strip()
    try:
        UUID(run_id)
    except ValueError:
        raise RuntimeError("Worker lock is malformed; inspect active.lock before retrying")
    output = root / run_id
    if not (output / "status.json").exists():
        return
    state = reconcile_run(output)
    if state.get("status") in {"completed", "failed"} and lock.read_text(encoding="utf-8").strip() == run_id:
        lock.unlink()
