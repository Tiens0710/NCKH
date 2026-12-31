"""CLI worker: python -m backend.multicam.run --demo [--run-id UUID]."""
import argparse
import json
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


def checkpoint_identity(path):
    if path is None:
        return None
    stat = Path(path).stat()
    return (str(Path(path).resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)


class ModelCache:
    """One model bundle per process. Trackers are constructed by the pipeline."""

    def __init__(self) -> None:
        self.key = None
        self.models = None
        self.clothing_key = None
        self.clothing_analyzer = None

    def load_clothing(self, config, update):
        if config.clothing_method == "lab":
            self.clothing_key = None
            self.clothing_analyzer = None
            return None
        if config.clothing_method == "opencv_grabcut_hsv":
            from backend.ai.clothing.opencv_color import GrabCutColorAnalyzer
            if self.clothing_key != ("opencv_grabcut_hsv",):
                self.clothing_analyzer = GrabCutColorAnalyzer()
                self.clothing_key = ("opencv_grabcut_hsv",)
            return self.clothing_analyzer
        if config.clothing_method == "opencv_knn":
            from backend.ai.clothing.opencv_color import OpenCVColorAnalyzer
            key = ("opencv_knn", checkpoint_identity(config.clothing_opencv_upper),
                   checkpoint_identity(config.clothing_opencv_lower))
            if self.clothing_key != key or self.clothing_analyzer is None:
                update({"stage": "loading_clothing", "message": "Loading OpenCV color checkpoints"})
                self.clothing_analyzer = OpenCVColorAnalyzer(config.clothing_opencv_upper, config.clothing_opencv_lower)
                self.clothing_key = key
            return self.clothing_analyzer
        key = (config.device, checkpoint_identity(config.clothing_schp_checkpoint),
               checkpoint_identity(config.clothing_cnn_checkpoint), config.clothing_schp_source)
        if self.clothing_key != key or self.clothing_analyzer is None:
            from backend.ai.clothing.schp_cnn import SCHPColorAnalyzer
            update({"stage": "loading_clothing", "message": "Loading SCHP and color CNN"})
            self.clothing_analyzer = None
            self.clothing_key = None
            self.clothing_analyzer = SCHPColorAnalyzer(config.clothing_schp_checkpoint, config.clothing_cnn_checkpoint, config.device, config.clothing_schp_source)
            self.clothing_key = key
        return self.clothing_analyzer

    def load(self, config: PipelineConfig, update):
        precision = "fp16" if config.device == "cuda" and os.environ.get("MULTICAM_FAST_INFERENCE") == "1" else "fp32"
        detector_settings = (config.device, config.checkpoint, config.inference_resolution,
                             config.person_from_coco, config.person_checkpoint, precision)
        face_settings = tuple(
            (name, value) for name, value in config.model_dump().items() if name.startswith("face_")
        )
        key = (detector_settings, face_settings, checkpoint_identity(config.checkpoint),
               checkpoint_identity(config.person_checkpoint), checkpoint_identity(config.face_checkpoint),
               checkpoint_identity(config.face_gallery))
        if self.key == key and self.models is not None:
            return (*self.models, True)

        from .adapters import RFDETRDetector

        self.models = None
        self.key = None
        detector = RFDETRDetector(*detector_settings)
        if config.face_require_rfdetr and "face" not in detector.model.class_names:
            raise ValueError("The RF-DETR checkpoint must include the face class")
        face_analyzer = None
        if config.face_enabled:
            from .face_models import RetinaFaceAdaFace, RetinaFaceArcFace
            update({"stage": "loading_faces", "message": f"Loading RetinaFace + {config.face_recognizer}"})
            face_analyzer = (RetinaFaceArcFace(config, config.face_checkpoint)
                             if config.face_recognizer == "arcface" else RetinaFaceAdaFace(config))
        self.models = (detector, face_analyzer)
        self.key = key
        return detector, face_analyzer, False


def execute(run_id: str, manifest: Path | None = None, demo: bool = False, reserved: bool = False,
            *, output_root: Path = ROOT, models: ModelCache | None = None,
            copy_input_media: bool = False) -> int:
    output = output_root / str(UUID(run_id))
    output.mkdir(parents=True, exist_ok=True)
    if (output / "result.json").exists():
        raise FileExistsError("This run already has a result; use a new run ID")
    lock = output_root / "active.lock"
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
        from functools import partial
        from .adapters import ByteTrackTracker, StrongSORTTracker
        from .pipeline import process_experiment

        started = time.perf_counter()
        model_cache = models or ModelCache()
        detector, face_analyzer, reused = model_cache.load(config, update)
        clothing_analyzer = model_cache.load_clothing(config, update)
        loading = time.perf_counter() - started
        update({"model_loading_seconds": round(loading, 3), "models_reused": reused,
                "stage": "tracking", "message": None})
        started = time.perf_counter()
        tracker_factory = StrongSORTTracker
        if config.tracker == "bytetrack":
            tracker_factory = partial(ByteTrackTracker, high_threshold=config.detection_threshold,
                                      low_threshold=config.track_low_threshold)
        options = {"face_analyzer": face_analyzer, "copy_input_media": copy_input_media}
        if clothing_analyzer is not None:
            options["clothing_analyzer"] = clothing_analyzer
        result = process_experiment(config, output, detector, tracker_factory, update, **options)
        update({"status": "completed", "stage": "completed", "progress": 1,
                "pipeline_seconds": round(time.perf_counter() - started, 3),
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


def serve() -> None:
    models = ModelCache()
    for line in sys.stdin:
        request = json.loads(line)
        manifest = Path(request["manifest"])
        run_id = str(UUID(request.get("run_id", manifest.parent.name)))
        root = manifest.parent / "runs"
        # Remote uploads already normalize every clip to browser-ready H.264.
        # Copy those bytes instead of encoding the same video again frame by frame.
        code = execute(run_id, manifest, output_root=root, models=models, copy_input_media=True)
        # This marker is written only after the pipeline has released its lock.
        write_json(root / run_id / "exit.json", {"code": code})
        if code:
            break


def main() -> None:
    parser = argparse.ArgumentParser(description="RF-DETR / StrongSORT multi-camera simulation")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true")
    source.add_argument("--manifest", type=Path)
    source.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--run-id", default=str(uuid4()))
    parser.add_argument("--reserved", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt("Worker stopped")))
    if args.serve:
        serve()
        return
    logging.info("Run %s → %s", args.run_id, ROOT / args.run_id)
    sys.exit(execute(args.run_id, args.manifest, args.demo, args.reserved))


if __name__ == "__main__":
    main()
