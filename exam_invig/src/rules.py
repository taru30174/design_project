"""
src/rules.py  –  RuleEngine & Calibration for Classroom Invigilation
=====================================================================
Contains:
1. StudentCalibration: 90 s warmup calculating per-student mean + 3*std
   for head yaw and pitch. Threshold = max(default, mean + 3*std).
2. BaseRule & implementations for R1 to R8:
   - R1: Head turned away (|yaw| > threshold for >= 3 s, w=1)
   - R2: Neighbour glance (turned towards neighbour seat >= 2 s, 3 times in 5 min, w=3)
   - R3: Hidden hands (wrists below desk + head down >= 5 s, w=2)
   - R4: Phone detected (conf >= 0.5 in 3 of 5 consecutive frames/windows, w=5)
   - R5: Unauthorised item (book/notes/slip, excluding allowed items, w=3)
   - R6: Item passing (neighbouring wrists within distance >= 1 s, w=4)
   - R7: Talking (mouth oscillation open/close >= 3 s, w=2)
   - R8: Out of seat / face missing >= 10 s (unless seat permitted, w=2)
"""
from __future__ import annotations

import collections
import logging
import math
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import Config, SeatConfig
from .perception_base import PerceptionResult
from .scorer import SuspiciousEvent

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Calibration
# ─────────────────────────────────────────────────────────────────────────────

class StudentCalibration:
    """
    Accumulates yaw and pitch samples during the initial calibration period
    (default 90 s). Calculates threshold = max(default, mean + 3*std).
    """

    def __init__(
        self,
        duration_s: float = 90.0,
        default_yaw: float = 35.0,
        default_pitch: float = 30.0,
        std_multiplier: float = 3.0,
    ) -> None:
        self.duration_s = duration_s
        self.default_yaw = default_yaw
        self.default_pitch = default_pitch
        self.std_multiplier = std_multiplier

        # seat_id -> list of sampled (yaw, pitch)
        self._samples: Dict[str, List[Tuple[float, float]]] = collections.defaultdict(list)
        # seat_id -> computed (yaw_thresh, pitch_thresh)
        self._thresholds: Dict[str, Tuple[float, float]] = {}

    def is_calibrated(self, seat_id: str, current_t: float) -> bool:
        if current_t < self.duration_s:
            return False
        return seat_id in self._thresholds

    def add_sample(self, seat_id: str, current_t: float, yaw: Optional[float], pitch: Optional[float]) -> None:
        if yaw is not None and pitch is not None:
            self._samples[seat_id].append((abs(yaw), abs(pitch)))

        if current_t >= self.duration_s:
            self._finalize_seat(seat_id)

    def _finalize_seat(self, seat_id: str) -> None:
        samples = self._samples.get(seat_id, [])
        if len(samples) < 10:
            self._thresholds[seat_id] = (self.default_yaw, self.default_pitch)
            log.info("Seat %s calibrated using default thresholds: yaw=%.1f°, pitch=%.1f°",
                     seat_id, self.default_yaw, self.default_pitch)
            return

        yaws = [s[0] for s in samples]
        pitches = [s[1] for s in samples]

        mean_yaw, std_yaw = float(np.mean(yaws)), float(np.std(yaws))
        mean_pitch, std_pitch = float(np.mean(pitches)), float(np.std(pitches))

        final_yaw = max(self.default_yaw, mean_yaw + self.std_multiplier * std_yaw)
        final_pitch = max(self.default_pitch, mean_pitch + self.std_multiplier * std_pitch)

        self._thresholds[seat_id] = (final_yaw, final_pitch)
        log.info("Seat %s calibration finalized: yaw_thresh=%.1f°, pitch_thresh=%.1f° (N=%d)",
                 seat_id, final_yaw, final_pitch, len(samples))

    def get_thresholds(self, seat_id: str) -> Tuple[float, float]:
        return self._thresholds.get(seat_id, (self.default_yaw, self.default_pitch))


# ─────────────────────────────────────────────────────────────────────────────
# 2. Base Rule
# ─────────────────────────────────────────────────────────────────────────────

class BaseRule(ABC):
    """Abstract base rule."""

    def __init__(self, rule_id: str, rule_name: str, weight: int, enabled: bool = True) -> None:
        self.rule_id = rule_id
        self.rule_name = rule_name
        self.weight = weight
        self.enabled = enabled

    @abstractmethod
    def evaluate(
        self,
        seat_id: str,
        res: PerceptionResult,
        seat_cfg: Optional[SeatConfig],
        all_results: Dict[str, PerceptionResult],
        all_seats: Dict[str, SeatConfig],
        calibration: StudentCalibration,
    ) -> Optional[SuspiciousEvent]:
        """Evaluate perception features and return SuspiciousEvent if triggered."""


# ─────────────────────────────────────────────────────────────────────────────
# 3. Rule Implementations (R1 – R8)
# ─────────────────────────────────────────────────────────────────────────────

class R1HeadTurned(BaseRule):
    """R1: Head turned away: |yaw| > threshold for >= 3 s, weight 1"""

    def __init__(self, duration_s: float = 3.0, weight: int = 1, enabled: bool = True):
        super().__init__("R1", "Head turned away", weight, enabled)
        self.duration_s = duration_s
        self._turn_start: Dict[str, float] = {}

    def evaluate(self, seat_id, res, seat_cfg, all_results, all_seats, calibration):
        if not self.enabled or res.yaw is None:
            self._turn_start.pop(seat_id, None)
            return None

        yaw_thresh, _ = calibration.get_thresholds(seat_id)
        if abs(res.yaw) > yaw_thresh:
            if seat_id not in self._turn_start:
                self._turn_start[seat_id] = res.t_start
            duration = res.t_end - self._turn_start[seat_id]
            if duration >= self.duration_s:
                t0 = self._turn_start[seat_id]
                self._turn_start.pop(seat_id, None)
                return SuspiciousEvent(
                    seat_id=seat_id,
                    rule_id=self.rule_id,
                    rule_name=self.rule_name,
                    weight=self.weight,
                    confidence=min(1.0, abs(res.yaw) / (yaw_thresh + 15.0)),
                    t_start=t0,
                    t_end=res.t_end,
                    details=f"Head turned |yaw|={abs(res.yaw):.1f}° (thresh {yaw_thresh:.1f}°) for {duration:.1f}s",
                )
        else:
            self._turn_start.pop(seat_id, None)
        return None


class R2NeighbourGlance(BaseRule):
    """R2: Neighbour glance: toward adjacent seat >= 2 s, 3 times in 5 min, w=3"""

    def __init__(self, glance_s: float = 2.0, window_s: float = 300.0, count_thresh: int = 3, weight: int = 3, enabled: bool = True):
        super().__init__("R2", "Neighbour glance", weight, enabled)
        self.glance_s = glance_s
        self.window_s = window_s
        self.count_thresh = count_thresh
        self._current_glance_start: Dict[str, float] = {}
        # seat_id -> list of glance timestamps (float)
        self._glance_history: Dict[str, List[float]] = collections.defaultdict(list)

    def evaluate(self, seat_id, res, seat_cfg, all_results, all_seats, calibration):
        if not self.enabled or res.yaw is None or seat_cfg is None:
            self._current_glance_start.pop(seat_id, None)
            return None

        # Determine if yaw points toward a known neighbour
        is_glancing = False
        yaw_thresh, _ = calibration.get_thresholds(seat_id)

        if abs(res.yaw) > (yaw_thresh * 0.8):
            # Check neighbours on left or right
            for other_id, other_cfg in all_seats.items():
                if other_id == seat_id or other_cfg.row != seat_cfg.row:
                    continue
                # Neighbour to the right: col > seat_cfg.col -> yaw should be positive
                if other_cfg.col > seat_cfg.col and res.yaw > 20.0:
                    is_glancing = True
                    break
                # Neighbour to the left: col < seat_cfg.col -> yaw should be negative
                if other_cfg.col < seat_cfg.col and res.yaw < -20.0:
                    is_glancing = True
                    break

        if is_glancing:
            if seat_id not in self._current_glance_start:
                self._current_glance_start[seat_id] = res.t_start
            glance_dur = res.t_end - self._current_glance_start[seat_id]
            if glance_dur >= self.glance_s:
                # Confirmed one glance episode
                self._glance_history[seat_id].append(res.t_end)
                self._current_glance_start.pop(seat_id, None)

                # Filter history within window_s
                recent = [t for t in self._glance_history[seat_id] if (res.t_end - t) <= self.window_s]
                self._glance_history[seat_id] = recent

                if len(recent) >= self.count_thresh:
                    return SuspiciousEvent(
                        seat_id=seat_id,
                        rule_id=self.rule_id,
                        rule_name=self.rule_name,
                        weight=self.weight,
                        confidence=0.85,
                        t_start=recent[0],
                        t_end=res.t_end,
                        details=f"Glanced towards adjacent seat {len(recent)} times in 5 mins (>= {self.glance_s}s each)",
                    )
        else:
            self._current_glance_start.pop(seat_id, None)

        return None


class R3HiddenHands(BaseRule):
    """R3: Hidden hands: wrists below desk line + head down >= 5 s, w=2"""

    def __init__(self, duration_s: float = 5.0, pitch_down_thresh: float = 15.0, weight: int = 2, enabled: bool = True):
        super().__init__("R3", "Hidden hands & head down", weight, enabled)
        self.duration_s = duration_s
        self.pitch_down_thresh = pitch_down_thresh
        self._start_time: Dict[str, float] = {}

    def evaluate(self, seat_id, res, seat_cfg, all_results, all_seats, calibration):
        if not self.enabled:
            return None

        head_down = res.pitch is not None and res.pitch > self.pitch_down_thresh
        is_hidden = res.hands_below_desk and head_down

        if is_hidden:
            if seat_id not in self._start_time:
                self._start_time[seat_id] = res.t_start
            dur = res.t_end - self._start_time[seat_id]
            if dur >= self.duration_s:
                t0 = self._start_time[seat_id]
                self._start_time.pop(seat_id, None)
                return SuspiciousEvent(
                    seat_id=seat_id,
                    rule_id=self.rule_id,
                    rule_name=self.rule_name,
                    weight=self.weight,
                    confidence=0.80,
                    t_start=t0,
                    t_end=res.t_end,
                    details=f"Wrists concealed below desk line with head tilted down for {dur:.1f}s",
                )
        else:
            self._start_time.pop(seat_id, None)

        return None


class R4Phone(BaseRule):
    """R4: Phone detected: confidence >= 0.5 in 3 of 5 consecutive segments, w=5"""

    def __init__(self, conf_thresh: float = 0.50, confirm_count: int = 3, window_size: int = 5, weight: int = 5, enabled: bool = True):
        super().__init__("R4", "Cell phone detected", weight, enabled)
        self.conf_thresh = conf_thresh
        self.confirm_count = confirm_count
        self.window_size = window_size
        self._history: Dict[str, collections.deque] = collections.defaultdict(lambda: collections.deque(maxlen=window_size))

    def evaluate(self, seat_id, res, seat_cfg, all_results, all_seats, calibration):
        if not self.enabled:
            return None

        # Check phone presence in detected objects
        phone_conf = 0.0
        for obj in res.detected_objects:
            if obj["label"] == "cell phone" and obj["confidence"] >= self.conf_thresh:
                phone_conf = max(phone_conf, obj["confidence"])

        self._history[seat_id].append(phone_conf > 0.0)

        if sum(self._history[seat_id]) >= self.confirm_count:
            self._history[seat_id].clear()
            return SuspiciousEvent(
                seat_id=seat_id,
                rule_id=self.rule_id,
                rule_name=self.rule_name,
                weight=self.weight,
                confidence=max(0.70, phone_conf),
                t_start=res.t_start,
                t_end=res.t_end,
                details=f"Cell phone detected in {self.confirm_count} of {self.window_size} segments (conf={phone_conf:.2f})",
            )
        return None


class R5UnauthorisedItem(BaseRule):
    """R5: Unauthorised book/notes/slip (allowed-items list in config), w=3"""

    def __init__(self, allowed_items: Optional[List[str]] = None, conf_thresh: float = 0.40, weight: int = 3, enabled: bool = True):
        super().__init__("R5", "Unauthorised item/material", weight, enabled)
        self.allowed_items = set([x.lower() for x in (allowed_items or ["water bottle", "ruler", "pencil case"])])
        self.conf_thresh = conf_thresh

    def evaluate(self, seat_id, res, seat_cfg, all_results, all_seats, calibration):
        if not self.enabled:
            return None

        for obj in res.detected_objects:
            lbl = obj["label"].lower()
            if lbl == "cell phone":
                continue  # Handled separately by R4
            if lbl not in self.allowed_items and obj["confidence"] >= self.conf_thresh:
                return SuspiciousEvent(
                    seat_id=seat_id,
                    rule_id=self.rule_id,
                    rule_name=self.rule_name,
                    weight=self.weight,
                    confidence=obj["confidence"],
                    t_start=res.t_start,
                    t_end=res.t_end,
                    details=f"Unauthorised item detected: '{lbl}' (conf={obj['confidence']:.2f})",
                )
        return None


class R6ItemPassing(BaseRule):
    """R6: Item passing: neighbouring wrists within threshold distance >= 1 s, w=4"""

    def __init__(self, dist_px: float = 50.0, duration_s: float = 1.0, weight: int = 4, enabled: bool = True):
        super().__init__("R6", "Item passing between desks", weight, enabled)
        self.dist_px = dist_px
        self.duration_s = duration_s
        self._contact_start: Dict[Tuple[str, str], float] = {}

    def evaluate(self, seat_id, res, seat_cfg, all_results, all_seats, calibration):
        if not self.enabled or seat_cfg is None:
            return None

        wrists_cur = [w for w in (res.wrist_left, res.wrist_right) if w is not None and not (w[0] == 0.0 and w[1] == 0.0)]
        if not wrists_cur:
            return None

        # Compare with neighbouring seats in the same row
        for other_id, other_res in all_results.items():
            if other_id <= seat_id:
                continue  # Avoid duplicate pair evaluations
            other_cfg = all_seats.get(other_id)
            if other_cfg is None or other_cfg.row != seat_cfg.row or abs(other_cfg.col - seat_cfg.col) > 1:
                continue

            other_wrists = [w for w in (other_res.wrist_left, other_res.wrist_right) if w is not None and not (w[0] == 0.0 and w[1] == 0.0)]
            if not other_wrists:
                continue

            # Minimum Euclidean distance between any wrist pair
            min_d = float("inf")
            for w1 in wrists_cur:
                for w2 in other_wrists:
                    d = math.hypot(w1[0] - w2[0], w1[1] - w2[1])
                    if d < min_d:
                        min_d = d

            pair_key = (seat_id, other_id)
            if 5.0 <= min_d <= self.dist_px:
                if pair_key not in self._contact_start:
                    self._contact_start[pair_key] = res.t_start
                dur = res.t_end - self._contact_start[pair_key]
                if dur >= self.duration_s:
                    t0 = self._contact_start[pair_key]
                    self._contact_start.pop(pair_key, None)
                    return SuspiciousEvent(
                        seat_id=seat_id,
                        rule_id=self.rule_id,
                        rule_name=self.rule_name,
                        weight=self.weight,
                        confidence=0.85,
                        t_start=t0,
                        t_end=res.t_end,
                        details=f"Wrists in close contact with neighbour {other_id} ({min_d:.1f}px) for {dur:.1f}s",
                    )
            else:
                self._contact_start.pop(pair_key, None)

        return None


class R7Talking(BaseRule):
    """R7: Talking: mouth open/close oscillation >= 3 s, w=2"""

    def __init__(self, duration_s: float = 3.0, oscillation_thresh: int = 2, weight: int = 2, enabled: bool = True):
        super().__init__("R7", "Talking / whispering", weight, enabled)
        self.duration_s = duration_s
        self.oscillation_thresh = oscillation_thresh
        self._history: Dict[str, List[Tuple[float, float]]] = collections.defaultdict(list)

    def evaluate(self, seat_id, res, seat_cfg, all_results, all_seats, calibration):
        if not self.enabled or res.mouth_open_ratio is None:
            return None

        history = self._history[seat_id]
        history.append((res.t_end, res.mouth_open_ratio))
        # Keep 5s window
        self._history[seat_id] = [h for h in history if (res.t_end - h[0]) <= 5.0]
        history = self._history[seat_id]

        if len(history) >= 3:
            # Count threshold crossings (e.g. crossing 0.25)
            ratios = [h[1] for h in history]
            crossings = 0
            for i in range(1, len(ratios)):
                if (ratios[i - 1] < 0.25 <= ratios[i]) or (ratios[i - 1] >= 0.25 > ratios[i]):
                    crossings += 1

            t_span = history[-1][0] - history[0][0]
            if crossings >= self.oscillation_thresh and t_span >= self.duration_s:
                t_start_val = history[0][0]
                self._history[seat_id].clear()
                return SuspiciousEvent(
                    seat_id=seat_id,
                    rule_id=self.rule_id,
                    rule_name=self.rule_name,
                    weight=self.weight,
                    confidence=0.75,
                    t_start=t_start_val,
                    t_end=res.t_end,
                    details=f"Mouth opening/closing oscillation ({crossings} crossings over {t_span:.1f}s)",
                )
        return None


class R8OutOfSeat(BaseRule):
    """R8: Out of seat / face missing >= 10 s (unless seat permitted), w=2"""

    def __init__(self, duration_s: float = 10.0, weight: int = 2, enabled: bool = True):
        super().__init__("R8", "Student out of seat / absent", weight, enabled)
        self.duration_s = duration_s
        self._missing_start: Dict[str, float] = {}

    def evaluate(self, seat_id, res, seat_cfg, all_results, all_seats, calibration):
        if not self.enabled:
            return None

        if seat_cfg and seat_cfg.permitted:
            self._missing_start.pop(seat_id, None)
            return None

        # Missing if face_count == 0 or head_visible == False
        missing = (res.face_count == 0) or (not res.head_visible)
        if missing:
            if seat_id not in self._missing_start:
                self._missing_start[seat_id] = res.t_start
            dur = res.t_end - self._missing_start[seat_id]
            if dur >= self.duration_s:
                t0 = self._missing_start[seat_id]
                self._missing_start.pop(seat_id, None)
                return SuspiciousEvent(
                    seat_id=seat_id,
                    rule_id=self.rule_id,
                    rule_name=self.rule_name,
                    weight=self.weight,
                    confidence=0.90,
                    t_start=t0,
                    t_end=res.t_end,
                    details=f"Student absent/unseated for {dur:.1f}s (seat unpermitted)",
                )
        else:
            self._missing_start.pop(seat_id, None)

        return None


# ─────────────────────────────────────────────────────────────────────────────
# 4. RuleEngine
# ─────────────────────────────────────────────────────────────────────────────

class RuleEngine:
    """
    Coordinates Calibration and all rules R1 - R8.
    """

    def __init__(self, cfg: Config, rules_yaml_path: Optional[str] = "rules.yaml") -> None:
        self.cfg = cfg
        self.calibration = StudentCalibration(
            duration_s=cfg.calibration_seconds,
            default_yaw=cfg.calibration_default_yaw_deg,
            default_pitch=cfg.calibration_default_pitch_deg,
        )
        self.rules: List[BaseRule] = [
            R1HeadTurned(duration_s=3.0, weight=1),
            R2NeighbourGlance(glance_s=2.0, window_s=300.0, count_thresh=3, weight=3),
            R3HiddenHands(duration_s=5.0, pitch_down_thresh=15.0, weight=2),
            R4Phone(conf_thresh=cfg.phone_conf_threshold, confirm_count=cfg.phone_confirm_frames, window_size=cfg.phone_window_frames, weight=5),
            R5UnauthorisedItem(allowed_items=cfg.allowed_items, conf_thresh=0.40, weight=3),
            R6ItemPassing(dist_px=50.0, duration_s=1.0, weight=4),
            R7Talking(duration_s=3.0, oscillation_thresh=2, weight=2),
            R8OutOfSeat(duration_s=10.0, weight=2),
        ]

    def evaluate_all(
        self,
        results: Dict[str, PerceptionResult],
        seats: List[SeatConfig],
        current_t: float,
    ) -> List[SuspiciousEvent]:
        """
        Evaluate perception results across all classroom seats.
        """
        all_seats_map = {s.seat_id: s for s in seats}
        events: List[SuspiciousEvent] = []

        # 1. Feed calibration data
        for seat_id, res in results.items():
            self.calibration.add_sample(seat_id, current_t, res.yaw, res.pitch)

        # 2. Evaluate rules per seat
        for seat_id, res in results.items():
            seat_cfg = all_seats_map.get(seat_id)
            for rule in self.rules:
                ev = rule.evaluate(
                    seat_id=seat_id,
                    res=res,
                    seat_cfg=seat_cfg,
                    all_results=results,
                    all_seats=all_seats_map,
                    calibration=self.calibration,
                )
                if ev:
                    events.append(ev)

        return events
