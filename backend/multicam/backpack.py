"""Optional COCO backpack segmentation for clothing color sampling."""
import cv2
import numpy as np


class BackpackMasker:
    def __init__(self, device="auto", threshold=.50):
        import torch
        from rfdetr import RFDETRSegSmall

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = RFDETRSegSmall(device=device)
        self.threshold = threshold

    def __call__(self, image):
        prediction = self.model.predict(cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                                        threshold=self.threshold)
        if not len(prediction):
            return np.zeros(image.shape[:2], dtype=bool)
        labels = prediction.data.get("class_name")
        if labels is None or prediction.mask is None:
            raise RuntimeError("RF-DETR Seg must return class names and instance masks")
        masks = prediction.mask[np.asarray(labels) == "backpack"]
        return np.any(masks, axis=0) if len(masks) else np.zeros(image.shape[:2], dtype=bool)
