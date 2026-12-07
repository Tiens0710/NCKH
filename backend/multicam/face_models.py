"""RetinaFace (facexlib) + official AdaFace checkpoint. Loaded only in the GPU worker."""
import argparse
import hashlib
import json
import logging
import os
from pathlib import Path

import numpy as np

from .face import select_faces

LOG = logging.getLogger(__name__)
MODEL_URL = "https://drive.google.com/uc?id=1BmDRrhPsHSbXcWZoYFPJg2KJn1sd3QpN"
DOWNLOAD_URL = "https://drive.usercontent.google.com/download?id=1BmDRrhPsHSbXcWZoYFPJg2KJn1sd3QpN&export=download&confirm=t"
MODEL_NAME = "adaface_ir50_webface4m.ckpt"


def file_hash(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_backbone(path: Path, architecture: str):
    import torch
    from .adaface_net import AdaFaceIR

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("state_dict", checkpoint)
    if any(key.startswith("model.") for key in state):
        state = {key[6:]: value for key, value in state.items() if key.startswith("model.")}
    model = AdaFaceIR(architecture)
    model.load_state_dict(state, strict=True)
    return model.eval()


def prepare_models(root: Path) -> Path:
    """Download data weights only; architecture is vendored, never remote Python code."""
    root.mkdir(parents=True, exist_ok=True)
    checkpoint = root / MODEL_NAME
    manifest_path = root / "adaface-model.json"
    if not checkpoint.is_file():
        import httpx
        temporary = checkpoint.with_suffix(".download")
        LOG.info("Downloading official AdaFace IR50 WebFace4M checkpoint")
        with httpx.stream("GET", DOWNLOAD_URL, follow_redirects=True, timeout=60) as response:
            response.raise_for_status()
            if "text/" in response.headers.get("content-type", ""):
                raise RuntimeError("Google Drive returned a page instead of AdaFace weights; retry later or set ADAFACE_CHECKPOINT.")
            size = 0
            with temporary.open("wb") as file:
                for chunk in response.iter_bytes(1024 * 1024):
                    size += len(chunk)
                    if size > 1_000_000_000:
                        raise RuntimeError("AdaFace checkpoint exceeds the download size limit")
                    file.write(chunk)
                    if size // (50 * 1024 * 1024) != (size - len(chunk)) // (50 * 1024 * 1024):
                        print(f"AdaFace download: {size // (1024 * 1024)} MiB", flush=True)
        if not temporary.is_file() or temporary.stat().st_size < 10_000_000:
            raise RuntimeError("AdaFace download failed. Supply a local checkpoint via ADAFACE_CHECKPOINT.")
        load_backbone(temporary, "ir_50")
        temporary.replace(checkpoint)
    digest = file_hash(checkpoint)
    if manifest_path.exists() and json.loads(manifest_path.read_text())["sha256"] != digest:
        raise RuntimeError("AdaFace checkpoint changed; verify the model cache before restarting.")
    manifest_path.write_text(json.dumps({"source": MODEL_URL, "architecture": "ir_50", "sha256": digest}), encoding="utf-8")
    from facexlib.detection import init_detection_model
    init_detection_model("retinaface_resnet50", device="cpu", model_rootpath=str(root))
    return checkpoint.resolve()


class RetinaFaceAdaFace:
    def __init__(self, config):
        import torch
        from facexlib.detection import init_detection_model

        self.config = config
        device = config.device
        self.device = "cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Face analysis requires the requested CUDA device")
        root = Path(os.environ.get("RF_HOME", ".cache/models")) / "faces"
        root.mkdir(parents=True, exist_ok=True)
        checkpoint = config.face_checkpoint
        if checkpoint is None:
            raise ValueError("face_enabled requires face_checkpoint; prepare models before starting the worker")
        self.recognizer = load_backbone(checkpoint, config.face_architecture).to(self.device)
        self.detector = init_detection_model("retinaface_resnet50", device=self.device, model_rootpath=str(root))
        self.metadata = {"enabled": True, "detector": "RetinaFace ResNet50", "recognizer": "AdaFace",
                         "architecture": config.face_architecture, "device": self.device,
                         "checkpoint_sha256": file_hash(checkpoint), "min_face_size": config.face_min_size,
                         "match_threshold": config.face_match_threshold, "threshold_calibrated": False}

    def analyze(self, image, people, eligible_keys):
        import torch

        with torch.inference_mode():
            rows = self.detector.detect_faces(image, conf_threshold=self.config.face_detection_threshold,
                                               use_origin_size=True)
            selected = select_faces(image, rows, people, self.config)
            selected = {key: item for key, item in selected.items() if key in eligible_keys}
            if not selected:
                return {}
            # Official AdaFace inference.py uses BGR, (pixel/255 - .5)/.5, CHW.
            keys = list(selected)
            batch = np.stack([selected[key].pop("aligned").transpose(2, 0, 1) for key in keys]).astype(np.float32)
            tensor = torch.from_numpy(np.ascontiguousarray(batch / 127.5 - 1.)).to(self.device)
            vectors, _ = self.recognizer(tensor)
            vectors = vectors.cpu().numpy()
        return {key: {**selected[key], "embedding": vector} for key, vector in zip(keys, vectors)}


def main():
    parser = argparse.ArgumentParser(description="Prepare official RetinaFace/AdaFace weights once")
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    print(prepare_models(args.root))


if __name__ == "__main__":
    main()
