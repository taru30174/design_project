"""
src/gate.py  –  MotionGate (classroom, per-seat)
=================================================
Cheap motion pre-filter that decides whether to run the heavy perception
path for each seat in the current segment.

Strategy
--------
1. For every seat, compare the seat ROI in the last frame of this segment
   vs. the last frame of the PREVIOUS segment (frame-diff + pixel-change %).
2. Optionally compute mean optical-flow magnitude in the ROI (slower but
   more accurate; enabled by cfg.gate_flow_threshold > 0).
3. A seat is "active" if EITHER metric exceeds its threshold.
4. Safety net: if a seat has been skipped for >= cfg.gate_max_skip_seconds
   it is forced active so subtle behaviour is never missed.

Returns a dict[seat_id → bool] (True = run heavy path).
"""
from __future__ import annotations

import logging
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import Config, SeatConfig
from .reader import Segment

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# ROI helper
# ─────────────────────────────────────────────────────────────────────────────

def _seat_roi(frame: np.ndarray, seat: SeatConfig,
              scale: float) -> Optional[np.ndarray]:
    """
    Crop the seat region from a (possibly resized) frame.
    `scale` = current_width / original_width so seat coords map correctly.
    Returns None when the ROI falls entirely outside the frame.
    """
    h, w = frame.shape[:2]
    cx = int(seat.cx * scale)
    cy = int(seat.cy * scale)
    sw = int(seat.w  * scale)
    sh = int(seat.h  * scale)
    x1, y1 = max(0, cx - sw), max(0, cy - sh)
    x2, y2 = min(w, cx + sw), min(h, cy + sh)
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]


# ─────────────────────────────────────────────────────────────────────────────
# Per-seat state
# ─────────────────────────────────────────────────────────────────────────────

class _SeatState:
    __slots__ = ("last_frame", "last_active_t", "skip_count")

    def __init__(self) -> None:
        self.last_frame:    Optional[np.ndarray] = None
        self.last_active_t: float = 0.0   # wall-clock time when last analysed
        self.skip_count:    int   = 0


# ─────────────────────────────────────────────────────────────────────────────
# MotionGate
# ─────────────────────────────────────────────────────────────────────────────

class MotionGate:
    """
    Decides per-seat whether the heavy perception path should run.

    Parameters
    ----------
    cfg   : Config
    seats : list of SeatConfig (already scaled to original image coords)
    """

    def __init__(self, cfg: Config, seats: List[SeatConfig]) -> None:
        self.cfg   = cfg
        self.seats = seats
        self._state: Dict[str, _SeatState] = {
            s.seat_id: _SeatState() for s in seats
        }

    # ── public ────────────────────────────────────────────────────────

    def evaluate(self, segment: Segment) -> Dict[str, bool]:
        """
        Return {seat_id: should_run_heavy_path} for every seat.

        Uses the LAST frame of the segment for diff / flow comparisons.
        """
        if not self.seats:
            return {}

        cur_frame  = segment.frames[-1]   # last frame of this segment
        orig_width = self.seats[0].cx * 2  # rough; good enough for scale
        scale = segment.width / max(orig_width, segment.width)
        # Better: just use ratio of target width to itself (scale=1 when
        # seats.json was already expressed in resized coords)
        scale = 1.0   # seats.json should be in resized-frame coords

        now     = time.monotonic()
        result: Dict[str, bool] = {}

        for seat in self.seats:
            state = self._state[seat.seat_id]
            roi_cur = _seat_roi(cur_frame, seat, scale)

            if roi_cur is None:
                # Seat is outside frame – mark active so downstream can log it
                result[seat.seat_id] = True
                continue

            # ── force-active timeout ──────────────────────────────────
            elapsed_skip = now - state.last_active_t
            if elapsed_skip >= self.cfg.gate_max_skip_seconds:
                active = True
                log.debug("Gate: seat %s force-active (%.1fs since last)",
                          seat.seat_id, elapsed_skip)
            elif state.last_frame is None:
                active = True   # first frame ever
            else:
                active = self._motion_detected(state.last_frame, roi_cur, seat)

            if active:
                state.last_active_t = now
                state.skip_count    = 0
            else:
                state.skip_count += 1
                log.debug("Gate: seat %s skipped (streak=%d)",
                          seat.seat_id, state.skip_count)

            state.last_frame = roi_cur.copy()
            result[seat.seat_id] = active

        return result

    # ── motion metrics ────────────────────────────────────────────────

    def _motion_detected(self, prev: np.ndarray, cur: np.ndarray,
                         seat: SeatConfig) -> bool:
        # Resize to same shape if needed
        if prev.shape != cur.shape:
            cur = cv2.resize(cur, (prev.shape[1], prev.shape[0]))

        prev_g = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
        cur_g  = cv2.cvtColor(cur,  cv2.COLOR_BGR2GRAY)

        # --- frame diff pixel-change fraction ---
        diff       = cv2.absdiff(prev_g, cur_g)
        _, thresh  = cv2.threshold(diff, 25, 1, cv2.THRESH_BINARY)
        pct_changed = thresh.mean()   # fraction [0,1]

        if pct_changed >= self.cfg.gate_motion_threshold:
            log.debug("Gate: seat %s active – pixel-change %.3f",
                      seat.seat_id, pct_changed)
            return True

        # --- optical flow (only if threshold >0 in config) ──────────
        if self.cfg.gate_flow_threshold > 0:
            flow = cv2.calcOpticalFlowFarneback(
                prev_g, cur_g, None,
                pyr_scale=0.5, levels=2, winsize=11,
                iterations=2, poly_n=5, poly_sigma=1.1,
                flags=0,
            )
            mag = float(np.linalg.norm(flow, axis=2).mean())
            if mag >= self.cfg.gate_flow_threshold:
                log.debug("Gate: seat %s active – flow mag %.2f",
                          seat.seat_id, mag)
                return True

        return False

    # ── stats ─────────────────────────────────────────────────────────

    def skip_stats(self) -> Dict[str, int]:
        """Return cumulative skip counts per seat (useful for benchmarks)."""
        return {sid: s.skip_count for sid, s in self._state.items()}
