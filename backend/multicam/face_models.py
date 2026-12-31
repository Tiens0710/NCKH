"""RetinaFace (facexlib) + official AdaFace checkpoint. Loaded only in the GPU worker."""
import argparse
import hashlib
import json
import logging
import os
from pathlib import Path

import numpy as np
import cv2

from .face import select_faces, unit_face_embedding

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
        self.display_boxes = None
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
            self.display_boxes = [row[:4] for row in rows]
            selected = select_faces(image, rows, people, self.config)
            selected = {key: item for key, item in selected.items() if key in eligible_keys}
            # Recover missed landmarks on a bounded set of head regions. Map
            # every proposal back before applying the original-pixel gates.
            for _, person, bounds in head_regions(image.shape, people, eligible_keys - selected.keys(), self.config.face_min_size):
                left, top, right, bottom = bounds
                crop = image[top:bottom, left:right]
                scale = max(1., min(3., 480 / max(crop.shape[:2])))
                resized = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR) if scale > 1 else crop
                scale_x, scale_y = resized.shape[1] / crop.shape[1], resized.shape[0] / crop.shape[0]
                proposals = np.asarray(self.detector.detect_faces(
                    resized, conf_threshold=self.config.face_detection_threshold, use_origin_size=True,
                ), dtype=np.float32).reshape(-1, 15).copy()
                proposals[:, :4] /= [scale_x, scale_y] * 2
                proposals[:, 5:] /= [scale_x, scale_y] * 5
                proposals[:, :4] += [left, top, left, top]
                proposals[:, 5:] += [left, top] * 5
                if len(proposals) == 1 and not any(
                    np.all(proposals[0, :2] < old[2:]) and np.all(old[:2] < proposals[0, 2:4])
                    for old in self.display_boxes
                ):
                    self.display_boxes.append(proposals[0, :4])
                recovered = select_faces(image, proposals, people, self.config)
                if person["track_key"] in recovered:
                    selected[person["track_key"]] = recovered[person["track_key"]]
            if not selected:
                return {}
            # Official AdaFace inference.py uses BGR, (pixel/255 - .5)/.5, CHW.
            keys = list(selected)
            batch = np.stack([selected[key]["aligned"].transpose(2, 0, 1) for key in keys]).astype(np.float32)
            tensor = torch.from_numpy(np.ascontiguousarray(batch / 127.5 - 1.)).to(self.device)
            vectors, _ = self.recognizer(tensor)
            vectors = vectors.cpu().numpy()
        return {key: {**selected[key], "embedding": vector} for key, vector in zip(keys, vectors)}


def head_regions(shape, people, missing_keys, minimum_size):
    height, width = shape[:2]
    candidates = []
    for person in people:
        if person["track_key"] not in missing_keys:
            continue
        x1, y1, x2, y2 = person["xyxy"]
        w, h = x2 - x1, y2 - y1
        left, top = max(0, int(x1 - .08 * w)), max(0, int(y1 - .08 * h))
        right, bottom = min(width, int(x2 + .08 * w)), min(height, int(y1 + .42 * h))
        edge = min(right - left, bottom - top)
        if edge >= minimum_size:
            candidates.append((edge, person, (left, top, right, bottom)))
    return sorted(candidates, key=lambda item: item[0], reverse=True)[:4]


class RetinaFaceArcFace:
    """Opt-in adapter for a local InsightFace ArcFace ONNX export with RGB 112px input."""

    def __init__(self, config, checkpoint: Path):
        from facexlib.detection import init_detection_model
        import onnxruntime as ort

        self.config = config
        gallery = json.loads(config.face_gallery.read_text(encoding="utf-8")) if config.face_gallery else {}
        self.gallery = {}
        for label, embedding in gallery.items():
            vector = unit_face_embedding(embedding)
            if label == "Unknown" or vector is None:
                raise ValueError("ArcFace gallery requires unique IDs and finite, nonzero 512D vectors")
            self.gallery[label] = vector
        self.session = ort.InferenceSession(str(checkpoint), providers=["CPUExecutionProvider"])
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if (len(inputs) != 1 or inputs[0].shape[1:] != [3, 112, 112]
                or inputs[0].type != "tensor(float)"
                or len(outputs) != 1 or outputs[0].shape[-1] != 512):
            raise ValueError("Expected an ArcFace ONNX export with float NCHW RGB 112x112 input and 512 outputs")
        self.input_name = inputs[0].name
        root = Path(os.environ.get("RF_HOME", ".cache/models")) / "faces"
        root.mkdir(parents=True, exist_ok=True)
        self.detector = init_detection_model("retinaface_resnet50", device="cpu", model_rootpath=str(root))
        self.face_boxes = None
        self.metadata = {"enabled": True, "detector": "RetinaFace ResNet50", "recognizer": "ArcFace",
                         "device": "cpu", "checkpoint_sha256": file_hash(checkpoint),
                         "match_threshold": config.face_match_threshold, "threshold_calibrated": False}

    def set_face_boxes(self, boxes):
        self.face_boxes = boxes

    def match(self, unit_embedding):
        unit_embedding = unit_face_embedding(unit_embedding)
        if unit_embedding is None:
            return "Unknown"
        scores = sorted(((float(unit_embedding @ vector), label)
                         for label, vector in self.gallery.items()), reverse=True)
        if not scores or scores[0][0] < self.config.face_match_threshold:
            return "Unknown"
        if len(scores) > 1 and scores[0][0] - scores[1][0] < self.config.face_ambiguity_margin:
            return "Unknown"
        return scores[0][1]

    def analyze(self, image, people, eligible_keys):
        import torch

        if self.config.face_require_rfdetr and self.face_boxes is None:
            return {}
        if self.face_boxes is not None and len(self.face_boxes) == 0:
            return {}
        with torch.inference_mode():
            rows = self.detector.detect_faces(image, conf_threshold=self.config.face_detection_threshold,
                                               use_origin_size=True)
        # RF-DETR proposes the face. RetinaFace supplies five alignment landmarks.
        if self.face_boxes is not None:
            rows = [row for row in rows if any(
                min(row[2], x2) > max(row[0], x1) and min(row[3], y2) > max(row[1], y1)
                and (min(row[2], x2) - max(row[0], x1)) * (min(row[3], y2) - max(row[1], y1))
                >= .5 * (row[2] - row[0]) * (row[3] - row[1])
                for x1, y1, x2, y2 in self.face_boxes
            )]
        selected = select_faces(image, rows, people, self.config)
        observations = {}
        for key in selected.keys() & eligible_keys:
            item = selected[key]
            rgb = item["aligned"][:, :, ::-1].astype(np.float32)
            blob = np.ascontiguousarray(((rgb - 127.5) / 127.5).transpose(2, 0, 1)[None])
            vector = self.session.run(None, {self.input_name: blob})[0].reshape(-1)
            observations[key] = {**item, "embedding": vector}
        return observations


def main():
    parser = argparse.ArgumentParser(description="Prepare official RetinaFace/AdaFace weights once")
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    print(prepare_models(args.root))


if __name__ == "__main__":
    main()
