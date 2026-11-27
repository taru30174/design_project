"""
src/config.py  –  Classroom-only configuration
================================================
Central dataclass for every runtime parameter.
Load from YAML with Config.from_yaml(path), or let
environment variables override individual fields:
    EIA_<FIELD_UPPER>=value
"""
from __future__ import annotations

import os
import yaml
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


# ─────────────────────────────────────────────────────────────────────────────
# Seat descriptor
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SeatConfig:
    """One exam desk in the room (pixel coords of seat centre)."""
    seat_id: str
    cx: int           # centre-x in original (pre-resize) frame
    cy: int           # centre-y
    w: int  = 120     # half-width of the seat ROI
    h: int  = 160     # half-height of the seat ROI
    row: int = 0      # logical row  (used for neighbour detection)
    col: int = 0      # logical col
    permitted: bool = False   # teacher toggled "absence permitted"


# ─────────────────────────────────────────────────────────────────────────────
# Main config
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Config:
    # ── source ────────────────────────────────────────────────────────
    source: str  = "0"             # file path or webcam index string
    target_width: int  = 640       # resize width; height auto
    segment_seconds: float = 1.0   # reader segment length (seconds)
    dry_run: bool = False

    # ── seats ─────────────────────────────────────────────────────────
    seats_file: Optional[str] = None   # path to seats.json
    seats: List[SeatConfig] = field(default_factory=list)

    # ── motion gate ───────────────────────────────────────────────────
    gate_motion_threshold: float = 0.02   # fraction of changed pixels
    gate_flow_threshold:   float = 1.5    # mean optical-flow magnitude px/frame
    gate_max_skip_seconds: float = 2.0    # force heavy path at least every N s

    # ── calibration (first 90 s learns normal yaw/pitch) ──────────────
    calibration_seconds:          float = 90.0
    calibration_default_yaw_deg:  float = 35.0
    calibration_default_pitch_deg: float = 30.0

    # ── perception ────────────────────────────────────────────────────
    yolo_model:        str = "yolov8n.pt"
    yolo_pose_model:   str = "yolov8n-pose.pt"
    yolo_custom_model: Optional[str] = None   # fine-tuned weights for slip/earphone
    yolo_conf_threshold:   float = 0.40
    phone_conf_threshold:  float = 0.50
    phone_confirm_frames:  int   = 3
    phone_window_frames:   int   = 5

    # items that do NOT trigger R5 (lower-cased)
    allowed_items: List[str] = field(
        default_factory=lambda: ["water bottle", "ruler", "pencil case"]
    )

    # ── storage ───────────────────────────────────────────────────────
    db_path:      str = "exam_invig.db"
    snapshot_dir: str = "snapshots"
    clip_dir:     str = "clips"
    retention_days: int = 30

    # ── logging ───────────────────────────────────────────────────────
    log_level: str = "INFO"

    # ── benchmark ─────────────────────────────────────────────────────
    ground_truth_csv: Optional[str] = None

    # ──────────────────────────────────────────────────────────────────
    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        """Load from YAML; missing keys keep dataclass defaults."""
        with open(path) as fh:
            data = yaml.safe_load(fh) or {}
        raw_seats = data.pop("seats", [])
        valid = {f: data[f] for f in data if hasattr(cls, f)}
        cfg = cls(**valid)
        cfg.seats = [SeatConfig(**s) for s in raw_seats]
        return cfg

    @classmethod
    def from_env(cls) -> "Config":
        """Override fields via EIA_<FIELD_UPPER> env vars."""
        cfg = cls()
        for fname in cfg.__dataclass_fields__:  # type: ignore[attr-defined]
            env_key = f"EIA_{fname.upper()}"
            if env_key in os.environ:
                raw = os.environ[env_key]
                default = getattr(cfg, fname)
                if isinstance(default, bool):
                    raw = raw.lower() in ("1", "true", "yes")  # type: ignore
                elif isinstance(default, int):
                    raw = int(raw)                              # type: ignore
                elif isinstance(default, float):
                    raw = float(raw)                           # type: ignore
                setattr(cfg, fname, raw)
        return cfg
