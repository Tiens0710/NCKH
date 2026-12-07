from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class CameraSource(BaseModel):
    model_config = ConfigDict(extra="forbid")
    camera_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,40}$")
    name: str
    video_path: Path
    timeline_start_seconds: float = Field(default=0, ge=0)


class PipelineConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cameras: list[CameraSource] = Field(min_length=2, max_length=8)
    device: Literal["auto", "cpu", "cuda"] = "auto"
    frame_stride: int = Field(default=2, ge=1, le=30)
    detection_threshold: float = Field(default=0.4, gt=0, lt=1)
    inference_resolution: int = Field(default=576, ge=384, le=1280, multiple_of=32)
    match_threshold: float = Field(default=0.9, gt=0, le=1)
    ambiguity_margin: float = Field(default=0.04, ge=0, lt=1)
    max_transition_seconds: float = Field(default=120, gt=0)
    min_track_samples: int = Field(default=3, ge=1)
    checkpoint: Path | None = None
    face_enabled: bool = False
    face_checkpoint: Path | None = None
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
        if self.face_min_samples > min(self.face_max_samples, self.face_max_attempts):
            raise ValueError("Face sample budgets must allow the required minimum samples")
        if self.face_enabled and self.face_checkpoint is None:
            raise ValueError("face_checkpoint is required when face_enabled is true")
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
        if config.face_checkpoint is not None:
            config.face_checkpoint = (path.parent / config.face_checkpoint).resolve()
            if not config.face_checkpoint.is_file():
                raise FileNotFoundError(config.face_checkpoint)
        return config
