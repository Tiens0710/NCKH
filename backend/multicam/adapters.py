"""Pinned vendor APIs; neither model imports nor downloads run in the web process."""
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np

from .pipeline import sha256


class RFDETRDetector:
    def __init__(self, device: str = "auto", checkpoint: Path | None = None, resolution: int = 576):
        import torch
        from rfdetr import RFDETRMedium

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested, but no CUDA device is available")
        if device == "cpu":
            torch.set_num_threads(min(torch.get_num_threads(), 4))
        kwargs = {"device": device, "resolution": resolution}
        if checkpoint is not None:
            kwargs["pretrain_weights"] = str(checkpoint)
        self.model = RFDETRMedium(**kwargs)
        self.model.inference(compile=False)
        weights = Path(self.model.model_config.pretrain_weights)
        self.metadata = {"name": "RF-DETR Medium", "device": device, "resolution": resolution,
                         "rfdetr_version": version("rfdetr"), "boxmot_version": version("boxmot"),
                         "torch_version": torch.__version__, "weights_sha256": sha256(weights),
                         "weights": weights.name, "fine_tuned": checkpoint is not None}

    def predict(self, image: np.ndarray, threshold: float) -> np.ndarray:
        prediction = self.model.predict(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), threshold=threshold)
        names = prediction.data.get("class_name")
        if names is None:
            raise RuntimeError("RF-DETR result lacks class_name; cannot safely map person class")
        selected = np.asarray(names) == "person"
        boxes = np.asarray(prediction.xyxy[selected], dtype=np.float32).reshape(-1, 4)
        scores = np.asarray(prediction.confidence[selected], dtype=np.float32).reshape(-1, 1)
        return np.concatenate((boxes, scores, np.zeros_like(scores)), axis=1)


class StrongSORTTracker:
    def __init__(self, sample_fps: float):
        from boxmot import StrongSort

        self.tracker = StrongSort(n_init=2, max_age=max(2, round(2 * sample_fps)),
                                  min_conf=0.1, max_cos_dist=0.25)
        self.step = 0

    def update(self, detections: np.ndarray, image: np.ndarray, features: np.ndarray,
               timestamp: float) -> np.ndarray:
        import torch
        from boxmot.structures import Boxes, Detections

        self.step += 1
        values = Detections(
            geometry=Boxes(torch.from_numpy(np.ascontiguousarray(detections[:, :4]))),
            scores=torch.from_numpy(np.ascontiguousarray(detections[:, 4])),
            class_ids=torch.zeros(len(detections), dtype=torch.int64),
            sample_id=f"frame-{self.step}",
            embeddings=torch.from_numpy(np.ascontiguousarray(features)),
        )
        # All batches carry external descriptors, including empty batches.
        # StrongSORT therefore never loads its default neural Re-ID encoder.
        tracks = self.tracker.update(values, image, timestamp_s=timestamp)
        return tracks.to_aabb_rows().numpy()
