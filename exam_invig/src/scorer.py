"""
src/scorer.py  –  Event-based Scorer with half-life decay & cooldown
=====================================================================
Scores each student based on confirmed rule events.
- Cooldown: Once a rule fires for a seat, it cannot fire again for 10 s.
- Decay: Continuous exponential decay with half-life 120 s:
    score(t) = score(t0) * 0.5 ** ((t - t0) / 120)
- Threat Levels:
    - Info: Score < 5
    - Watch: Score >= 5
    - Alert: Score >= 8 AND (at least 2 distinct events OR one event with weight >= 4)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set


class ThreatLevel(str, Enum):
    INFO = "Info"
    WATCH = "Watch"
    ALERT = "Alert"


@dataclass
class SuspiciousEvent:
    """Represents a suspicious event flagged by the RuleEngine."""
    seat_id: str
    rule_id: str
    rule_name: str
    weight: int
    confidence: float
    t_start: float
    t_end: float
    details: str = ""
    snapshot_path: Optional[str] = None
    clip_path: Optional[str] = None


@dataclass
class SeatScoreState:
    seat_id: str
    current_score: float = 0.0
    last_update_t: float = 0.0
    # Map of rule_id -> timestamp when cooldown ends
    cooldowns: Dict[str, float] = field(default_factory=dict)
    # Distinct rules fired in the recent window
    distinct_rules_fired: Set[str] = field(default_factory=set)
    # Max single event weight fired
    max_event_weight: int = 0
    # Complete event history for this seat
    history: List[SuspiciousEvent] = field(default_factory=list)


class Scorer:
    """
    Tracks and updates suspicion scores per student seat.
    """

    def __init__(
        self,
        decay_half_life: float = 120.0,
        cooldown_seconds: float = 10.0,
        watch_threshold: float = 5.0,
        alert_threshold: float = 8.0,
        alert_on_any_event: bool = False,
    ) -> None:
        self.decay_half_life = decay_half_life
        self.cooldown_seconds = cooldown_seconds
        self.watch_threshold = watch_threshold
        self.alert_threshold = alert_threshold
        self.alert_on_any_event = alert_on_any_event
        self.seats: Dict[str, SeatScoreState] = {}

    def get_or_create_seat(self, seat_id: str, t: float = 0.0) -> SeatScoreState:
        if seat_id not in self.seats:
            self.seats[seat_id] = SeatScoreState(seat_id=seat_id, last_update_t=t)
        return self.seats[seat_id]

    def can_trigger(self, seat_id: str, rule_id: str, current_t: float) -> bool:
        """Check if rule is currently in cooldown for this seat."""
        state = self.get_or_create_seat(seat_id, current_t)
        cooldown_end = state.cooldowns.get(rule_id, 0.0)
        return current_t >= cooldown_end

    def decay_score(self, current_score: float, elapsed: float) -> float:
        if elapsed <= 0 or current_score <= 0:
            return current_score
        return current_score * math.pow(0.5, elapsed / self.decay_half_life)

    def record_event(self, event: SuspiciousEvent) -> ThreatLevel:
        """
        Record a verified suspicious event, update score and cooldowns.
        Returns the new ThreatLevel for the seat.
        """
        state = self.get_or_create_seat(event.seat_id, event.t_end)

        # 1. Decay score from last event / update
        elapsed = max(0.0, event.t_end - state.last_update_t)
        decayed = self.decay_score(state.current_score, elapsed)

        # 2. Add rule weight
        new_score = decayed + event.weight
        state.current_score = new_score
        state.last_update_t = event.t_end

        # 3. Set cooldown
        state.cooldowns[event.rule_id] = event.t_end + self.cooldown_seconds

        # 4. Update event metadata
        state.distinct_rules_fired.add(event.rule_id)
        if event.weight > state.max_event_weight:
            state.max_event_weight = event.weight
        state.history.append(event)

        return self.get_level(event.seat_id, event.t_end)

    def get_score(self, seat_id: str, current_t: float) -> float:
        """Returns the decayed current score at time current_t."""
        if seat_id not in self.seats:
            return 0.0
        state = self.seats[seat_id]
        elapsed = max(0.0, current_t - state.last_update_t)
        return self.decay_score(state.current_score, elapsed)

    def get_level(self, seat_id: str, current_t: float) -> ThreatLevel:
        """
        Compute current ThreatLevel:
        - If alert_on_any_event=True: any active/decaying event immediately triggers Alert
        - Info: Score < 5
        - Watch: Score >= 5
        - Alert: Score >= 8 AND (at least 2 distinct events OR one event with weight >= 4)
        """
        if self.alert_on_any_event and seat_id in self.seats:
            state = self.seats[seat_id]
            if state.history and self.get_score(seat_id, current_t) > 0.05:
                return ThreatLevel.ALERT

        score = self.get_score(seat_id, current_t)
        if seat_id not in self.seats:
            return ThreatLevel.INFO

        state = self.seats[seat_id]
        if score >= self.alert_threshold:
            if len(state.distinct_rules_fired) >= 2 or state.max_event_weight >= 4:
                return ThreatLevel.ALERT
            return ThreatLevel.WATCH

        if score >= self.watch_threshold:
            return ThreatLevel.WATCH

        return ThreatLevel.INFO

    def reset_seat(self, seat_id: str, current_t: float = 0.0) -> None:
        """Reset score and state for a seat (e.g. after human invigilator clears it)."""
        if seat_id in self.seats:
            self.seats[seat_id] = SeatScoreState(seat_id=seat_id, last_update_t=current_t)
