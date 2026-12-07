"""CLI worker: python -m backend.multicam.run --demo [--run-id UUID]."""
import argparse
import logging
import os
import signal
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

from .config import PipelineConfig
from .storage import ROOT, read_json, write_json


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def execute(run_id: str, manifest: Path | None = None, demo: bool = False, reserved: bool = False) -> int:
    output = ROOT / str(UUID(run_id))
    output.mkdir(parents=True, exist_ok=True)
    if (output / "result.json").exists():
        raise FileExistsError("This run already has a result; use a new run ID")
    lock = ROOT / "active.lock"
    if reserved:
        if not lock.is_file() or lock.read_text().strip() != run_id:
            raise RuntimeError("Invalid worker reservation")
    else:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(descriptor, "w") as file:
            file.write(run_id)
    state = {"run_id": run_id, "status": "running", "stage": "preparing", "progress": 0,
             "started_at": now(), "pid": os.getpid()}
    state_lock = threading.RLock()
    stop_heartbeat = threading.Event()
    started_at = time.perf_counter()

    def update(fields: dict) -> None:
        with state_lock:
            state.update(fields, updated_at=now(), elapsed_seconds=round(time.perf_counter() - started_at, 2))
            write_json(output / "status.json", state)

    def heartbeat() -> None:
        while not stop_heartbeat.wait(5):
            update({})
            logging.info("Heartbeat: %s | %.0f%% | %.1fs", state["stage"], state["progress"] * 100, state["elapsed_seconds"])

    heartbeat_thread = threading.Thread(target=heartbeat, daemon=True)
    heartbeat_thread.start()

    try:
        write_json(output / "owner.json", {"pid": os.getpid(), "run_id": run_id})
        update({})
        if demo:
            from .demo import create_demo
            manifest = create_demo(output / "inputs")
        if manifest is None:
            raise ValueError("Specify --manifest or --demo")
        config = PipelineConfig.from_manifest(manifest)
        write_json(output / "manifest.json", config.model_dump(mode="json"))
        update({"stage": "loading_models", "message": "Loading RF-DETR weights; first launch may download model files."})
        from .adapters import RFDETRDetector, StrongSORTTracker
        from .pipeline import process_experiment

        started = time.perf_counter()
        detector = RFDETRDetector(config.device, config.checkpoint, config.inference_resolution)
        face_analyzer = None
        if config.face_enabled:
            update({"stage": "loading_faces", "message": "Loading RetinaFace + AdaFace"})
            from .face_models import RetinaFaceAdaFace
            face_analyzer = RetinaFaceAdaFace(config)
        loading = time.perf_counter() - started
        update({"model_loading_seconds": round(loading, 3), "stage": "tracking", "message": None})
        result = process_experiment(config, output, detector, StrongSORTTracker, update, face_analyzer=face_analyzer)
        update({"status": "completed", "stage": "completed", "progress": 1,
                "completed_at": now(), "track_count": len(result["tracks"]), "link_count": len(result["links"])})
        return 0
    except BaseException as error:
        logging.exception("Multi-camera experiment failed")
        update({"status": "failed", "stage": "failed", "message": str(error) or type(error).__name__})
        return 1
    finally:
        stop_heartbeat.set()
        heartbeat_thread.join(timeout=1)
        if lock.is_file() and lock.read_text().strip() == run_id:
            lock.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description="RF-DETR / StrongSORT multi-camera simulation")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true")
    source.add_argument("--manifest", type=Path)
    parser.add_argument("--run-id", default=str(uuid4()))
    parser.add_argument("--reserved", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt("Worker stopped")))
    logging.info("Run %s → %s", args.run_id, ROOT / args.run_id)
    sys.exit(execute(args.run_id, args.manifest, args.demo, args.reserved))


if __name__ == "__main__":
    main()
