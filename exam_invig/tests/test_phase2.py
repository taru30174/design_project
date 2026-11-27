"""
tests/test_phase2.py  –  Unit tests for Phase 2: Calibration, Rules (R1-R8) & Scorer
===================================================================================
"""
import pytest
from src.config import Config, SeatConfig
from src.perception_base import PerceptionResult
from src.rules import (
    StudentCalibration,
    R1HeadTurned,
    R2NeighbourGlance,
    R3HiddenHands,
    R4Phone,
    R5UnauthorisedItem,
    R6ItemPassing,
    R7Talking,
    R8OutOfSeat,
    RuleEngine,
)
from src.scorer import Scorer, SuspiciousEvent, ThreatLevel


# ─────────────────────────────────────────────────────────────────────────────
# 1. Calibration Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_student_calibration_defaults():
    calib = StudentCalibration(duration_s=10.0, default_yaw=35.0, default_pitch=30.0)
    assert calib.get_thresholds("S1") == (35.0, 30.0)

    # Add samples under duration
    for t in range(5):
        calib.add_sample("S1", float(t), yaw=10.0, pitch=5.0)
    assert not calib.is_calibrated("S1", 5.0)

    # Reaching duration with consistent low yaw
    for t in range(5, 12):
        calib.add_sample("S1", float(t), yaw=10.0, pitch=5.0)

    # Threshold = max(default, mean + 3*std) -> max(35.0, 10.0) = 35.0
    thresh_yaw, thresh_pitch = calib.get_thresholds("S1")
    assert thresh_yaw == 35.0
    assert thresh_pitch == 30.0


def test_student_calibration_high_variance():
    calib = StudentCalibration(duration_s=5.0, default_yaw=30.0, default_pitch=25.0)
    # Add high-yaw samples
    for t in range(15):
        calib.add_sample("S1", float(t), yaw=40.0 + (t % 5), pitch=10.0)

    calib.add_sample("S1", 6.0, 42.0, 10.0)
    thresh_yaw, _ = calib.get_thresholds("S1")
    assert thresh_yaw > 35.0  # mean + 3*std exceeds default 30.0


# ─────────────────────────────────────────────────────────────────────────────
# 2. Rule Unit Tests (R1 – R8)
# ─────────────────────────────────────────────────────────────────────────────

def test_r1_head_turned():
    r1 = R1HeadTurned(duration_s=3.0, weight=1)
    calib = StudentCalibration()
    seat = SeatConfig(seat_id="S1", cx=100, cy=100)

    # Yaw 20 deg (below 35 threshold)
    res1 = PerceptionResult("S1", t_start=0.0, t_end=1.0, yaw=20.0)
    assert r1.evaluate("S1", res1, seat, {"S1": res1}, {"S1": seat}, calib) is None

    # Yaw 40 deg for 2 seconds (not yet >= 3s)
    res2 = PerceptionResult("S1", t_start=1.0, t_end=2.0, yaw=40.0)
    assert r1.evaluate("S1", res2, seat, {"S1": res2}, {"S1": seat}, calib) is None
    res3 = PerceptionResult("S1", t_start=2.0, t_end=3.0, yaw=40.0)
    assert r1.evaluate("S1", res3, seat, {"S1": res3}, {"S1": seat}, calib) is None

    # Yaw 40 deg reached 3s
    res4 = PerceptionResult("S1", t_start=3.0, t_end=4.0, yaw=40.0)
    ev = r1.evaluate("S1", res4, seat, {"S1": res4}, {"S1": seat}, calib)
    assert ev is not None
    assert ev.rule_id == "R1"
    assert ev.weight == 1


def test_r2_neighbour_glance():
    r2 = R2NeighbourGlance(glance_s=2.0, window_s=60.0, count_thresh=2, weight=3)
    calib = StudentCalibration()
    s1 = SeatConfig(seat_id="S1", cx=100, cy=100, row=0, col=0)
    s2 = SeatConfig(seat_id="S2", cx=200, cy=100, row=0, col=1)  # Neighbour on right
    seats = {"S1": s1, "S2": s2}

    # Glance 1: yaw +30 (towards S2) for 2s
    res1 = PerceptionResult("S1", 0.0, 1.0, yaw=30.0)
    res2 = PerceptionResult("S1", 1.0, 2.0, yaw=30.0)
    assert r2.evaluate("S1", res1, s1, {"S1": res1}, seats, calib) is None
    assert r2.evaluate("S1", res2, s1, {"S1": res2}, seats, calib) is None

    # Look back straight
    res_center = PerceptionResult("S1", 2.0, 3.0, yaw=0.0)
    r2.evaluate("S1", res_center, s1, {"S1": res_center}, seats, calib)

    # Glance 2: yaw +30 for 2s -> should trigger count=2 threshold
    res3 = PerceptionResult("S1", 3.0, 4.0, yaw=30.0)
    res4 = PerceptionResult("S1", 4.0, 5.0, yaw=30.0)
    r2.evaluate("S1", res3, s1, {"S1": res3}, seats, calib)
    ev = r2.evaluate("S1", res4, s1, {"S1": res4}, seats, calib)
    assert ev is not None
    assert ev.rule_id == "R2"
    assert ev.weight == 3


def test_r3_hidden_hands():
    r3 = R3HiddenHands(duration_s=2.0, pitch_down_thresh=15.0, weight=2)
    calib = StudentCalibration()
    seat = SeatConfig("S1", 100, 100)

    # Hands below desk + head tilted down (pitch 20 deg)
    res1 = PerceptionResult("S1", 0.0, 1.0, pitch=20.0, hands_below_desk=True)
    res2 = PerceptionResult("S1", 1.0, 2.0, pitch=20.0, hands_below_desk=True)
    assert r3.evaluate("S1", res1, seat, {"S1": res1}, {"S1": seat}, calib) is None
    ev = r3.evaluate("S1", res2, seat, {"S1": res2}, {"S1": seat}, calib)
    assert ev is not None
    assert ev.rule_id == "R3"


def test_r4_phone_detection():
    r4 = R4Phone(conf_thresh=0.50, confirm_count=3, window_size=5, weight=5)
    calib = StudentCalibration()
    seat = SeatConfig("S1", 100, 100)

    phone_obj = [{"label": "cell phone", "confidence": 0.85, "bbox": (0, 0, 10, 10)}]
    no_obj = []

    res_p1 = PerceptionResult("S1", 0.0, 1.0, detected_objects=phone_obj)
    res_p2 = PerceptionResult("S1", 1.0, 2.0, detected_objects=phone_obj)
    res_no = PerceptionResult("S1", 2.0, 3.0, detected_objects=no_obj)
    res_p3 = PerceptionResult("S1", 3.0, 4.0, detected_objects=phone_obj)

    assert r4.evaluate("S1", res_p1, seat, {"S1": res_p1}, {"S1": seat}, calib) is None
    assert r4.evaluate("S1", res_p2, seat, {"S1": res_p2}, {"S1": seat}, calib) is None
    assert r4.evaluate("S1", res_no, seat, {"S1": res_no}, {"S1": seat}, calib) is None
    # 3rd detection in 4 frames
    ev = r4.evaluate("S1", res_p3, seat, {"S1": res_p3}, {"S1": seat}, calib)
    assert ev is not None
    assert ev.rule_id == "R4"
    assert ev.weight == 5


def test_r5_unauthorised_item():
    r5 = R5UnauthorisedItem(allowed_items=["water bottle"], conf_thresh=0.40, weight=3)
    calib = StudentCalibration()
    seat = SeatConfig("S1", 100, 100)

    # Allowed item
    res_water = PerceptionResult("S1", 0.0, 1.0, detected_objects=[{"label": "water bottle", "confidence": 0.9}])
    assert r5.evaluate("S1", res_water, seat, {"S1": res_water}, {"S1": seat}, calib) is None

    # Unauthorised item (e.g. book)
    res_book = PerceptionResult("S1", 1.0, 2.0, detected_objects=[{"label": "book", "confidence": 0.75}])
    ev = r5.evaluate("S1", res_book, seat, {"S1": res_book}, {"S1": seat}, calib)
    assert ev is not None
    assert ev.rule_id == "R5"
    assert "book" in ev.details


def test_r6_item_passing():
    r6 = R6ItemPassing(dist_px=50.0, duration_s=1.0, weight=4)
    calib = StudentCalibration()
    s1 = SeatConfig("S1", 100, 100, row=0, col=0)
    s2 = SeatConfig("S2", 200, 100, row=0, col=1)
    seats = {"S1": s1, "S2": s2}

    # Wrists close together (< 50 px)
    res1 = PerceptionResult("S1", 0.0, 1.0, wrist_right=(150, 100))
    res2 = PerceptionResult("S2", 0.0, 1.0, wrist_left=(160, 100))
    all_res = {"S1": res1, "S2": res2}

    ev = r6.evaluate("S1", res1, s1, all_res, seats, calib)
    assert ev is not None
    assert ev.rule_id == "R6"
    assert ev.weight == 4


def test_r7_talking():
    r7 = R7Talking(duration_s=2.0, oscillation_thresh=2, weight=2)
    calib = StudentCalibration()
    seat = SeatConfig("S1", 100, 100)

    # Alternating mouth opening ratios over 3 seconds
    ratios = [0.1, 0.4, 0.1, 0.4]
    ev = None
    for i, ratio in enumerate(ratios):
        res = PerceptionResult("S1", float(i), float(i + 1), mouth_open_ratio=ratio)
        res_ev = r7.evaluate("S1", res, seat, {"S1": res}, {"S1": seat}, calib)
        if res_ev:
            ev = res_ev
    assert ev is not None
    assert ev.rule_id == "R7"


def test_r8_out_of_seat_and_permitted():
    r8 = R8OutOfSeat(duration_s=2.0, weight=2)
    calib = StudentCalibration()
    seat_normal = SeatConfig("S1", 100, 100, permitted=False)
    seat_permitted = SeatConfig("S2", 200, 100, permitted=True)

    # Student missing for 2 seconds (face_count=0)
    res1 = PerceptionResult("S1", 0.0, 1.0, face_count=0, head_visible=False)
    res2 = PerceptionResult("S1", 1.0, 2.0, face_count=0, head_visible=False)
    assert r8.evaluate("S1", res1, seat_normal, {"S1": res1}, {"S1": seat_normal}, calib) is None
    ev = r8.evaluate("S1", res2, seat_normal, {"S1": res2}, {"S1": seat_normal}, calib)
    assert ev is not None
    assert ev.rule_id == "R8"

    # Permitted seat should never trigger R8
    res_perm1 = PerceptionResult("S2", 0.0, 1.0, face_count=0, head_visible=False)
    res_perm2 = PerceptionResult("S2", 1.0, 2.0, face_count=0, head_visible=False)
    assert r8.evaluate("S2", res_perm1, seat_permitted, {"S2": res_perm1}, {"S2": seat_permitted}, calib) is None
    assert r8.evaluate("S2", res_perm2, seat_permitted, {"S2": res_perm2}, {"S2": seat_permitted}, calib) is None


# ─────────────────────────────────────────────────────────────────────────────
# 3. Scorer Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_scorer_decay_and_cooldown():
    scorer = Scorer(decay_half_life=120.0, cooldown_seconds=10.0, watch_threshold=5.0, alert_threshold=8.0)

    # Initial state
    assert scorer.get_score("S1", 0.0) == 0.0
    assert scorer.get_level("S1", 0.0) == ThreatLevel.INFO

    # 1. Fire R1 (weight 1)
    ev1 = SuspiciousEvent("S1", "R1", "Head turned", weight=1, confidence=0.8, t_start=0.0, t_end=1.0)
    level1 = scorer.record_event(ev1)
    assert pytest.approx(scorer.get_score("S1", 1.0)) == 1.0
    assert level1 == ThreatLevel.INFO

    # Cooldown prevents firing R1 again within 10s
    assert not scorer.can_trigger("S1", "R1", 5.0)
    assert scorer.can_trigger("S1", "R1", 12.0)
    # Different rule R4 is not blocked by R1 cooldown
    assert scorer.can_trigger("S1", "R4", 5.0)

    # 2. Fire R4 (weight 5) at t=10.0 -> score = decayed(1.0) + 5 >= 5.0 -> WATCH
    ev2 = SuspiciousEvent("S1", "R4", "Phone", weight=5, confidence=0.9, t_start=9.0, t_end=10.0)
    level2 = scorer.record_event(ev2)
    assert level2 == ThreatLevel.WATCH
    assert scorer.get_score("S1", 10.0) > 5.5

    # 3. Fire R5 (weight 3) at t=15.0 -> score > 8.0 with 3 distinct events (R1, R4, R5) -> ALERT
    ev3 = SuspiciousEvent("S1", "R5", "Book", weight=3, confidence=0.85, t_start=14.0, t_end=15.0)
    level3 = scorer.record_event(ev3)
    assert level3 == ThreatLevel.ALERT

    # 4. Decay over 120s (half-life): score should halve
    score_at_15 = scorer.get_score("S1", 15.0)
    score_at_135 = scorer.get_score("S1", 135.0)
    assert pytest.approx(score_at_135, rel=1e-2) == (score_at_15 * 0.5)
