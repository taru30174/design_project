"""
tests/test_phase1.py  –  Unit tests for Phase 1 components
==========================================================
"""
import numpy as np
import pytest

from src.config import Config, SeatConfig
from src.gate import MotionGate
from src.perception_class import compute_head_yaw_class, PerceptionClassroom
from src.reader import VideoReader


def test_config_defaults():
    cfg = Config()
    assert cfg.target_width == 640
    assert cfg.segment_seconds == 1.0
    assert cfg.gate_max_skip_seconds == 2.0


def test_video_reader_dry_run():
    cfg = Config(dry_run=True, target_width=640, segment_seconds=1.0)
    reader = VideoReader(cfg, max_segments=3)
    segs = list(reader.segments())
    assert len(segs) == 3
    assert segs[0].width == 640
    assert len(segs[0].frames) == 25
    assert segs[0].t_start == pytest.approx(0.0)
    assert segs[1].t_start == pytest.approx(1.0)


def test_motion_gate_logic():
    cfg = Config(gate_motion_threshold=0.01)
    seats = [
        SeatConfig(seat_id="S1", cx=100, cy=100, w=50, h=50),
        SeatConfig(seat_id="S2", cx=300, cy=100, w=50, h=50),
    ]
    gate = MotionGate(cfg, seats)

    # First segment: both should be active because no history exists
    h, w = 480, 640
    frames = [np.zeros((h, w, 3), dtype=np.uint8) for _ in range(5)]
    from src.reader import Segment
    seg1 = Segment(frames, 0.0, 5.0, w, h, 0)
    decisions1 = gate.evaluate(seg1)
    assert decisions1["S1"] is True
    assert decisions1["S2"] is True

    # Identical frames in next segment: should not detect motion unless forced by timeout
    seg2 = Segment(frames, 1.0, 5.0, w, h, 1)
    decisions2 = gate.evaluate(seg2)
    assert decisions2["S1"] is False
    assert decisions2["S2"] is False


def test_head_yaw_calculation():
    # 17 keypoints (x, y, conf)
    kpts = np.zeros((17, 3), dtype=np.float32)
    # nose at x=100, left_ear at x=80, right_ear at x=120 (mid=100 -> centered yaw ~ 0 deg)
    kpts[0] = [100.0, 50.0, 0.9]  # nose
    kpts[3] = [80.0, 50.0, 0.9]   # left ear
    kpts[4] = [120.0, 50.0, 0.9]  # right ear

    yaw = compute_head_yaw_class(kpts)
    assert yaw is not None
    assert abs(yaw) < 1.0

    # Turn right: nose shifts towards right ear (x=115)
    kpts[0] = [115.0, 50.0, 0.9]
    yaw_right = compute_head_yaw_class(kpts)
    assert yaw_right is not None
    assert yaw_right > 30.0


def test_perception_dry_run():
    cfg = Config(dry_run=True)
    perc = PerceptionClassroom(cfg)
    perc.warmup()

    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    res = perc.process_seat([frame], "S1", 0.0, 1.0)
    assert res.seat_id == "S1"
    assert res.head_visible is True
    assert res.face_count == 1
