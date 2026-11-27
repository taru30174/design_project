"""
src/perception_base.py  –  Abstract base class for perception modules
=====================================================================
Defines the contract that PerceptionClassroom must implement.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Output dataclass – one per seat per segment
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class PerceptionResult:
    """
    All computed features for one student seat in one segment.
    None = feature not available (e.g. person not detected).
    """
    seat_id: str
    t_start: float
    t_end:   float

    # ── head pose (degrees) ───────────────────────────────────────────
    yaw:   Optional[float] = None   # + = right turn
    pitch: Optional[float] = None   # + = look down

    # ── gaze / attention ──────────────────────────────────────────────
    head_visible:     bool  = True
    face_count:       int   = 0    # people detected in this seat ROI

    # ── body / hands ──────────────────────────────────────────────────
    wrist_left:  Optional[tuple] = None   # (x, y) in frame coords
    wrist_right: Optional[tuple] = None
    hands_below_desk: bool = False

    # ── mouth ─────────────────────────────────────────────────────────
    mouth_open_ratio: Optional[float] = None   # 0–1; >0.3 ≈ open

    # ── objects detected in seat ROI ──────────────────────────────────
    # Each entry: {"label": str, "confidence": float, "bbox": (x1,y1,x2,y2)}
    detected_objects: List[Dict] = field(default_factory=list)

    # ── neighbour proximity ───────────────────────────────────────────
    # Wrist-to-wrist distance to nearest neighbour seat (pixels), filled
    # by RuleEngine after combining all seat results.
    neighbour_wrist_dist: Optional[float] = None

    # ── raw keypoints (17-kp COCO format from YOLOv8-pose) ───────────
    keypoints: Optional[np.ndarray] = None   # shape (17, 3) → x,y,conf


# ─────────────────────────────────────────────────────────────────────────────
# Abstract base
# ─────────────────────────────────────────────────────────────────────────────

class BasePerception(ABC):
    """
    Abstract perception processor.
    Subclasses implement `process_seat` for one student region.
    """

    @abstractmethod
    def process_seat(
        self,
        frames: List[np.ndarray],
        seat_id: str,
        t_start: float,
        t_end:   float,
    ) -> PerceptionResult:
        """
        Analyse a list of BGR frames cropped (or full frame with seat hint)
        for a single seat. Return a PerceptionResult.
        """

    @abstractmethod
    def warmup(self) -> None:
        """Load / initialise models. Called once at startup."""
