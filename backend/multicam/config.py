from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class CameraSource(BaseModel):
    model_config = ConfigDict(extra="forbid")
    camera_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,40}$")
    name: str
    video_path: Path
    timeline_start_seconds: float = Field(default=0, ge=0)
    far_roi: tuple[float, float, float, float] | None = None
    far_rois: list[tuple[float, float, float, float]] = Field(default_factory=list, max_length=2)

    @model_validator(mode="after")
    def valid_roi(self):
        if self.far_roi is not None and self.far_rois:
            raise ValueError("Configure far_roi or far_rois, not both")
        for left, top, right, bottom in self.distant_regions:
            if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
                raise ValueError("far_roi must be normalized xyxy with positive area")
        return self

    @property
    def distant_regions(self):
        return [self.far_roi] if self.far_roi is not None else self.far_rois


class PipelineConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cameras: list[CameraSource] = Field(min_length=2, max_length=8)
    device: Literal["auto", "cpu", "cuda"] = "auto"
    frame_stride: int = Field(default=2, ge=1, le=30)
    attribute_interval_seconds: float = Field(default=0, ge=0, le=5)
    clothing_pose: bool = False
    clothing_method: Literal["lab", "schp_cnn", "opencv_knn", "opencv_grabcut_hsv"] = "lab"
    clothing_opencv_upper: Path | None = None
    clothing_opencv_lower: Path | None = None
    clothing_schp_checkpoint: Path | None = None
    clothing_cnn_checkpoint: Path | None = None
    clothing_schp_source: Path | None = None
    body_reid: bool = False
    body_match_threshold: float = Field(default=0.75, gt=0, le=1)
    detection_threshold: float = Field(default=0.4, gt=0, lt=1)
    tracker: Literal["strongsort", "bytetrack"] = "strongsort"
    track_low_threshold: float = Field(default=0.1, gt=0, lt=1)
    inference_resolution: int = Field(default=576, ge=384, le=1280, multiple_of=32)
    match_threshold: float = Field(default=0.9, gt=0, le=1)
    ambiguity_margin: float = Field(default=0.04, ge=0, lt=1)
    max_transition_seconds: float = Field(default=120, gt=0)
    min_track_samples: int = Field(default=3, ge=1)
    checkpoint: Path | None = None
    person_checkpoint: Path | None = None
    person_from_coco: bool = False
    face_enabled: bool = False
    face_save_crops: bool = False
    face_recognizer: Literal["adaface", "arcface"] = "adaface"
    face_checkpoint: Path | None = None
    face_gallery: Path | None = None
    face_require_rfdetr: bool = False
    face_architecture: Literal["ir_50", "ir_101"] = "ir_50"
    face_min_size: int = Field(default=48, ge=24, le=256)
    face_min_sharpness: float = Field(default=40, ge=0)
    face_detection_threshold: float = Field(default=0.9, gt=0, lt=1)
    face_sample_interval_seconds: float = Field(default=1, ge=0.25)
    face_max_samples: int = Field(default=5, ge=2, le=10)
    face_max_attempts: int = Field(default=8, ge=2, le=20)
    face_min_samples: int = Field(default=2, ge=2, le=10)
    face_consistency_threshold: float = Field(default=0.5, gt=0, lt=1)
    face_match_threshold: float = Field(default=0.55, gt=0, lt=1)
    face_ambiguity_margin: float = Field(default=0.08, ge=0, lt=1)
    simulation: bool = False
    provenance: str = "User-provided camera videos"

    @model_validator(mode="after")
    def distinct_cameras(self):
        ids = [camera.camera_id for camera in self.cameras]
        if len(ids) != len(set(ids)):
            raise ValueError("Camera IDs must be unique")
        if self.tracker == "bytetrack" and self.track_low_threshold >= self.detection_threshold:
            raise ValueError("ByteTrack low threshold must be below the detection threshold")
        if self.face_min_samples > min(self.face_max_samples, self.face_max_attempts):
            raise ValueError("Face sample budgets must allow the required minimum samples")
        if self.face_enabled and self.face_checkpoint is None:
            raise ValueError("face_checkpoint is required when face_enabled is true")
        if self.face_gallery is not None and (not self.face_enabled or self.face_recognizer != "arcface"):
            raise ValueError("face_gallery requires ArcFace face analysis")
        if self.face_require_rfdetr and not (self.face_enabled and self.face_recognizer == "arcface" and self.checkpoint):
            raise ValueError("face_require_rfdetr requires ArcFace and an RF-DETR checkpoint")
        if self.clothing_method == "opencv_knn" and not (self.clothing_opencv_upper and self.clothing_opencv_lower):
            raise ValueError("opencv_knn requires both OpenCV checkpoints")
        if self.clothing_method in {"opencv_knn", "opencv_grabcut_hsv"} and self.clothing_pose:
            raise ValueError("OpenCV color uses its own fixed garment regions")
        if self.clothing_method == "schp_cnn" and not (self.clothing_schp_checkpoint and self.clothing_cnn_checkpoint):
            raise ValueError("schp_cnn requires both SCHP and CNN checkpoints")
        if self.clothing_method == "schp_cnn" and self.clothing_pose:
            raise ValueError("clothing_pose applies to the LAB method")
        return self

    @classmethod
    def from_manifest(cls, path: Path):
        config = cls.model_validate_json(path.read_text(encoding="utf-8"))
        for camera in config.cameras:
            camera.video_path = (path.parent / camera.video_path).resolve()
            if not camera.video_path.is_file():
                raise FileNotFoundError(camera.video_path)
        if config.checkpoint is not None:
            config.checkpoint = (path.parent / config.checkpoint).resolve()
            if not config.checkpoint.is_file():
                raise FileNotFoundError(config.checkpoint)
        if config.person_checkpoint is not None:
            config.person_checkpoint = (path.parent / config.person_checkpoint).resolve(strict=True)
            if not config.person_checkpoint.is_file():
                raise FileNotFoundError(config.person_checkpoint)
        if config.face_checkpoint is not None:
            config.face_checkpoint = (path.parent / config.face_checkpoint).resolve()
            if not config.face_checkpoint.is_file():
                raise FileNotFoundError(config.face_checkpoint)
        if config.face_gallery is not None:
            config.face_gallery = (path.parent / config.face_gallery).resolve()
            if not config.face_gallery.is_file():
                raise FileNotFoundError(config.face_gallery)
        for field in ("clothing_schp_checkpoint", "clothing_cnn_checkpoint", "clothing_schp_source", "clothing_opencv_upper", "clothing_opencv_lower"):
            value = getattr(config, field)
            if value is not None:
                resolved = (path.parent / value).resolve()
                if field != "clothing_schp_source" and not resolved.is_file():
                    raise FileNotFoundError(resolved)
                setattr(config, field, resolved)
        return config
