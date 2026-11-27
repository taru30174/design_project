"""
src/agent.py  –  QueryAgent with Structured Tools & Natural Language Parser
=============================================================================
Allows invigilators to question the system in real time or post-exam.
Never declares "cheating" – only flags observed suspicious events and evidence.

Tools:
  1. list_alerts(level, since)
  2. student_timeline(seat, t0, t1)
  3. count_events(rule, t0, t1)
  4. top_students(n, rule)
  5. get_evidence(event_id)
  6. summarize_room(t0, t1)
  7. reinspect(seat, t0, t1) (re-runs heavy perception at full FPS on stored clip)

Parser:
  - Default: Robust rule-based / regex intent matching
  - Optional: Local LLM via Ollama if installed and running
"""
from __future__ import annotations

import collections
import json
import logging
import os
import re
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import Config
from .memory import EventMemory
from .perception_base import PerceptionResult
from .perception_class import PerceptionClassroom
from .scorer import Scorer, ThreatLevel

log = logging.getLogger(__name__)


class QueryAgent:
    """
    Assistant for invigilators to query exam telemetry and evidence.
    """

    def __init__(
        self,
        memory: EventMemory,
        scorer: Scorer,
        cfg: Config,
        perception: Optional[PerceptionClassroom] = None,
        ollama_url: str = "http://localhost:11434/api/generate",
        ollama_model: str = "llama3:latest",
    ) -> None:
        self.memory = memory
        self.scorer = scorer
        self.cfg = cfg
        self.perception = perception or PerceptionClassroom(cfg)
        self.ollama_url = ollama_url
        self.ollama_model = ollama_model
        self._ollama_available: Optional[bool] = None

        # Footage & Live Session Telemetry Context
        self.video_name: str = "Classroom Video"
        self.active_seats: List[Any] = []
        self.sim_time: float = 0.0
        self.perception_results: Dict[str, Any] = {}

    def update_context(
        self,
        video_name: str = "Classroom Video",
        seats: Optional[List[Any]] = None,
        sim_time: float = 0.0,
        perception_results: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Update live examination telemetry and current footage context."""
        self.video_name = video_name
        if seats is not None:
            self.active_seats = seats
        self.sim_time = sim_time
        if perception_results is not None:
            self.perception_results = perception_results

    # ─────────────────────────────────────────────────────────────────────────
    # Query Tools (Structured Callable API)
    # ─────────────────────────────────────────────────────────────────────────

    def list_alerts(self, level: Optional[str] = None, since: Optional[float] = None) -> List[Dict[str, Any]]:
        """
        List seats currently at or above the given level (Watch, Alert, Info) since time `since`.
        """
        target_level = level.capitalize() if level else "Watch"
        results = []

        now_t = since if since is not None else 999999.0
        # Check current score state in scorer
        for seat_id in list(self.scorer.seats.keys()):
            cur_level = self.scorer.get_level(seat_id, now_t)
            score = self.scorer.get_score(seat_id, now_t)

            include = False
            if target_level == "Info":
                include = True
            elif target_level == "Watch" and cur_level in (ThreatLevel.WATCH, ThreatLevel.ALERT):
                include = True
            elif target_level == "Alert" and cur_level == ThreatLevel.ALERT:
                include = True

            if include:
                events = self.memory.list_events(seat=seat_id, t0=since)
                results.append({
                    "seat": seat_id,
                    "level": cur_level.value,
                    "score": round(score, 2),
                    "event_count": len(events),
                    "recent_events": [e["rule"] for e in events[-3:]],
                })
        return results

    def student_timeline(self, seat: str, t0: Optional[float] = None, t1: Optional[float] = None) -> List[Dict[str, Any]]:
        """
        Return the chronological timeline of flagged events for a specific seat.
        """
        events = self.memory.list_events(seat=seat, t0=t0, t1=t1)
        timeline = []
        for e in events:
            timeline.append({
                "event_id": e["id"],
                "seat": e["seat"],
                "rule": e["rule"],
                "weight": e["weight"],
                "confidence": round(e["confidence"], 2),
                "timestamps": (e["t_start"], e["t_end"]),
                "details": e["details"],
                "evidence_path": e["snapshot_path"] or e["clip_path"] or "None",
            })
        return timeline

    def count_events(self, rule: Optional[str] = None, t0: Optional[float] = None, t1: Optional[float] = None) -> int:
        """
        Count occurrences of a rule (or all events) in the time window [t0, t1].
        """
        events = self.memory.list_events(rule=rule, t0=t0, t1=t1)
        return len(events)

    def top_students(self, n: int = 3, rule: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Return top N seats with the highest number of suspicious events or score.
        """
        events = self.memory.list_events(rule=rule)
        counter: Dict[str, int] = collections.defaultdict(int)
        for e in events:
            counter[e["seat"]] += 1

        ranked = sorted(counter.items(), key=lambda x: x[1], reverse=True)[:n]
        out = []
        for seat_id, count in ranked:
            out.append({
                "seat": seat_id,
                "event_count": count,
                "current_score": round(self.scorer.get_score(seat_id, 999999.0), 2),
                "level": self.scorer.get_level(seat_id, 999999.0).value,
            })
        return out

    def get_evidence(self, event_id: int) -> Dict[str, Any]:
        """
        Retrieve visual evidence paths and confidence for an event.
        Returns 'insufficient evidence' if confidence is low or snapshot is missing.
        """
        ev = self.memory.get_event(event_id)
        if not ev:
            return {"status": "error", "message": f"Event #{event_id} not found"}

        if ev["confidence"] < 0.3 or (not ev["snapshot_path"] and not ev["clip_path"]):
            return {
                "event_id": event_id,
                "seat": ev["seat"],
                "rule": ev["rule"],
                "status": "insufficient evidence",
                "confidence": ev["confidence"],
            }

        return {
            "event_id": event_id,
            "seat": ev["seat"],
            "rule": ev["rule"],
            "timestamps": (ev["t_start"], ev["t_end"]),
            "confidence": ev["confidence"],
            "snapshot_path": ev["snapshot_path"],
            "clip_path": ev["clip_path"],
            "details": ev["details"],
        }

    def summarize_room(self, t0: Optional[float] = None, t1: Optional[float] = None) -> Dict[str, Any]:
        """
        Overall room summary: total events, active alert seats, and rule breakdowns.
        """
        events = self.memory.list_events(t0=t0, t1=t1)
        by_rule: Dict[str, int] = collections.defaultdict(int)
        by_seat: Dict[str, int] = collections.defaultdict(int)

        for e in events:
            by_rule[e["rule"]] += 1
            by_seat[e["seat"]] += 1

        alert_seats = [
            sid for sid in self.scorer.seats
            if self.scorer.get_level(sid, 999999.0) in (ThreatLevel.WATCH, ThreatLevel.ALERT)
        ]

        return {
            "total_events": len(events),
            "flagged_seats_count": len(by_seat),
            "seats_in_watch_or_alert": alert_seats,
            "rule_breakdown": dict(by_rule),
        }

    def reinspect(self, seat: str, t0: float, t1: float) -> Dict[str, Any]:
        """
        Re-run the heavy perception path at full frame rate on the stored clip.
        """
        events = self.memory.list_events(seat=seat, t0=t0, t1=t1)
        clip_path = None
        target_event = None
        for e in events:
            if e["clip_path"] and os.path.exists(e["clip_path"]):
                clip_path = e["clip_path"]
                target_event = e
                break

        if not clip_path:
            return {
                "seat": seat,
                "status": "insufficient evidence",
                "message": f"No video clip stored for seat {seat} between {t0}s and {t1}s",
            }

        cap = cv2.VideoCapture(clip_path)
        frames = []
        while cap.isOpened():
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        cap.release()

        if not frames:
            return {"seat": seat, "status": "insufficient evidence", "message": "Clip file empty or corrupted"}

        # Re-run perception
        res = self.perception.process_seat(frames, seat, t0, t1)
        return {
            "seat": seat,
            "status": "reinspected",
            "frame_count": len(frames),
            "re_evaluated_yaw": res.yaw,
            "re_evaluated_objects": [o["label"] for o in res.detected_objects],
            "original_event": target_event["rule"] if target_event else "None",
            "confidence": 0.90 if res.detected_objects or (res.yaw and abs(res.yaw) > 30) else 0.40,
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Human-Language Helpers
    # ─────────────────────────────────────────────────────────────────────────

    # Maps internal rule codes → plain English behavior descriptions.
    # Keys cover both short codes ("R4") and full names ("R4Phone").
    _RULE_DESCRIPTIONS: Dict[str, str] = {
        "R1": "turned their head to the side",
        "R2": "repeatedly glanced at a neighbour's paper",
        "R3": "kept their hands hidden below the desk",
        "R4": "appeared to use a mobile phone",
        "R5": "had an unauthorised item visible on their desk",
        "R6": "made a hand movement towards a neighbouring seat (possible item passing)",
        "R7": "appeared to be talking",
        "R8": "was out of their seat for an extended period",
        # Long-name aliases (for forward compatibility if rule_id changes)
        "R1HeadTurned":       "turned their head to the side",
        "R2NeighbourGlance":  "repeatedly glanced at a neighbour's paper",
        "R3HiddenHands":      "kept their hands hidden below the desk",
        "R4Phone":            "appeared to use a mobile phone",
        "R5UnauthorisedItem": "had an unauthorised item visible on their desk",
        "R6ItemPassing":      "made a hand movement towards a neighbouring seat (possible item passing)",
        "R7Talking":          "appeared to be talking",
        "R8OutOfSeat":        "was out of their seat for an extended period",
    }

    _LEVEL_PHRASES: Dict[str, str] = {
        "Info":  "no concerns flagged — all appears normal",
        "Watch": "is being monitored — some unusual behaviour was observed",
        "Alert": "has triggered an alert — multiple suspicious behaviours detected",
    }

    def _rule_to_english(self, rule: str) -> str:
        """Return a plain-English phrase for any rule code variant (R4, R4Phone, etc.)."""
        if not rule:
            return "showed suspicious behaviour"
        # Exact match first
        if rule in self._RULE_DESCRIPTIONS:
            return self._RULE_DESCRIPTIONS[rule]
        # Prefix match: "R4" matches "R4Phone", "R4" etc.
        rule_upper = rule.upper()
        for key, desc in self._RULE_DESCRIPTIONS.items():
            if rule_upper.startswith(key.upper()) or key.upper().startswith(rule_upper):
                return desc
        return f"showed suspicious behaviour ({rule})"

    def _fmt_time(self, t: float) -> str:
        """Format seconds as human-readable e.g. '1m 23s' or '9s'."""
        t = max(0, int(t))
        return f"{t // 60}m {t % 60}s" if t >= 60 else f"{t}s"

    def _narrate_event(self, ev: Dict[str, Any]) -> str:
        """Turn a single event dict (DB row or in-memory SuspiciousEvent) into a natural English sentence."""
        seat = ev.get("seat") or ev.get("seat_id") or "?"
        rule = ev.get("rule") or ev.get("rule_id") or ""
        # Support both DB rows (t_start/t_end) and tuple-wrapped (timestamps key)
        if "timestamps" in ev:
            t0, t1 = ev["timestamps"]
        else:
            t0 = float(ev.get("t_start", 0))
            t1 = float(ev.get("t_end", t0))
        conf = float(ev.get("confidence", 0))
        details = ev.get("details", "")
        behaviour = self._rule_to_english(rule)
        conf_word = "high" if conf >= 0.7 else "moderate" if conf >= 0.4 else "low"
        detail_note = f" — *{details}*" if details else ""
        return (
            f"🕐 At **{self._fmt_time(t0)}** into the exam, the student at **Seat {seat}** "
            f"{behaviour} (seen until {self._fmt_time(t1)}, {conf_word} confidence{detail_note})."
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Natural Language Query Parser
    # ─────────────────────────────────────────────────────────────────────────

    def query(self, question: str) -> str:
        """
        Accepts free-form invigilator questions and returns plain human-language answers
        describing what was observed in the video.
        Uses rule-based parsing with fallback to local Ollama LLM if available.
        """
        # Try local Ollama if installed
        llm_reply = self._try_ollama(question)
        if llm_reply:
            return llm_reply

        return self._rule_based_query(question)

    # ─────────────────────────────────────────────────────────────────────────
    # Comprehensive Video Analysis Report Generator
    # ─────────────────────────────────────────────────────────────────────────

    def generate_exam_report(self) -> str:
        """
        Generate a complete, professional, human-understandable invigilation
        analysis report grounded in the actual video or live footage analyzed.
        """
        events = self.memory.list_events()
        seat_ids = [s.seat_id for s in self.active_seats] if self.active_seats else list(self.scorer.seats.keys())
        if not seat_ids and events:
            seat_ids = sorted(list(set(e["seat"] for e in events)))
        if not seat_ids:
            seat_ids = ["S1"]

        duration_str = self._fmt_time(self.sim_time) if self.sim_time > 0 else "0s"
        lines = [
            "📋 **Exam Invigilation Video Analysis Report**",
            f"• **Footage Source:** `{self.video_name}`",
            f"• **Duration Monitored:** `{duration_str}` ({self.sim_time:.1f}s)",
            f"• **Monitored Desks:** **{len(seat_ids)} candidate seat(s)** ({', '.join(f'Seat {s}' for s in seat_ids)})\n",
        ]

        # Group events by seat
        seats_map: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for ev in events:
            seats_map[ev["seat"]].append(ev)

        # Candidate Status Breakdown
        lines.append("### 👤 Candidate Telemetry & Behavioral Status:")
        for seat_id in seat_ids:
            cur_score = self.scorer.get_score(seat_id, self.sim_time) if self.scorer else 0.0
            cur_lvl = self.scorer.get_level(seat_id, self.sim_time) if self.scorer else ThreatLevel.INFO
            seat_events = seats_map.get(seat_id, [])

            # Real perception telemetry
            percep = self.perception_results.get(seat_id)
            pose_details = []
            if percep:
                if getattr(percep, "head_visible", True):
                    yaw = getattr(percep, "yaw", None)
                    if yaw is not None:
                        dir_str = "facing forward" if abs(yaw) <= 15 else ("turned right" if yaw > 0 else "turned left")
                        pose_details.append(f"head {dir_str} ({yaw:+.1f}°)")
                    else:
                        pose_details.append("present in seat")
                else:
                    pose_details.append("candidate not detected at desk")

                if getattr(percep, "hands_below_desk", False):
                    pose_details.append("wrists concealed below desk line")
                else:
                    pose_details.append("hands visible on desk")

                det_objs = getattr(percep, "detected_objects", [])
                if det_objs:
                    obj_names = [o.get("label", "item") for o in det_objs]
                    pose_details.append(f"items on desk: {', '.join(obj_names)}")

            telemetry_str = "; ".join(pose_details) if pose_details else "standard examination posture"

            # Threat badge
            if cur_lvl == ThreatLevel.ALERT:
                badge = f"🚨 **ALERT** (Score: {cur_score:.1f})"
            elif cur_lvl == ThreatLevel.WATCH:
                badge = f"⚠️ **WATCH** (Score: {cur_score:.1f})"
            else:
                badge = f"✅ **NORMAL** (Score: {cur_score:.1f})"

            lines.append(f"\n- **Seat {seat_id}:** {badge}")
            lines.append(f"  • Live Telemetry: *{telemetry_str}*")
            if seat_events:
                rule_counts = collections.Counter(e["rule"] for e in seat_events)
                rule_str = ", ".join(f"{self._rule_to_english(r)} ({c}x)" for r, c in rule_counts.items())
                lines.append(f"  • Flagged Events ({len(seat_events)} total): {rule_str}")
            else:
                lines.append(f"  • Flagged Events: None (No suspicious rule violations detected)")

        # Incident Highlights
        lines.append("\n### 🔍 Recorded Incident Log:")
        if not events:
            lines.append(
                "✅ **No suspicious rule infractions were confirmed during this monitoring interval.** "
                "Candidate(s) adhered to examination regulations."
            )
        else:
            lines.append(f"A total of **{len(events)} incident(s)** were flagged across the session:")
            for i, ev in enumerate(events, 1):
                t0 = float(ev.get("t_start", 0))
                t1 = float(ev.get("t_end", t0))
                behaviour = self._rule_to_english(ev.get("rule", ""))
                lines.append(
                    f"{i}. **Seat {ev.get('seat')}** — {behaviour} at `{self._fmt_time(t0)} – {self._fmt_time(t1)}` "
                    f"(Rule: `[{ev.get('rule')}]`, Weight: {ev.get('weight', 1)}, Confidence: {float(ev.get('confidence', 0)):.0%})"
                )

        # Dynamic Recommendations based on ACTUAL events
        lines.append("\n### 💡 Invigilator Recommendations:")
        alert_seats = [sid for sid in seat_ids if self.scorer and self.scorer.get_level(sid, self.sim_time) == ThreatLevel.ALERT]
        watch_seats = [sid for sid in seat_ids if self.scorer and self.scorer.get_level(sid, self.sim_time) == ThreatLevel.WATCH]

        if alert_seats:
            lines.append(f"- 🚨 **Immediate Priority:** Visually inspect candidate at **{', '.join(f'Seat {s}' for s in alert_seats)}** due to active ALERT status.")
        if watch_seats:
            lines.append(f"- ⚠️ **Advisory:** Maintain observation of candidate at **{', '.join(f'Seat {s}' for s in watch_seats)}**.")
        if not alert_seats and not watch_seats:
            lines.append("- ✅ **All Normal:** No action required. Room status remains within normal thresholds.")

        return "\n".join(lines)

    # ─────────────────────────────────────────────────────────────────────────
    # Natural Language Query Parser
    # ─────────────────────────────────────────────────────────────────────────

    def query(self, question: str) -> str:
        """
        Accepts free-form invigilator questions and returns plain human-language answers
        describing what was observed in the video.
        Uses rule-based parsing with fallback to local Ollama LLM if available.
        """
        # Try local Ollama if installed
        llm_reply = self._try_ollama(question)
        if llm_reply:
            return llm_reply

        return self._rule_based_query(question)

    def _rule_based_query(self, q: str) -> str:
        q_lower = q.lower()

        # ── Seat / Candidate Count ────────────────────────────────────────────
        if any(w in q_lower for w in ["how many", "count", "number of", "seats in", "students in", "candidates in"]) and any(w in q_lower for w in ["seat", "student", "candidate", "people", "person", "desk"]):
            seat_names = [s.seat_id for s in self.active_seats] if self.active_seats else list(self.scorer.seats.keys())
            if not seat_names:
                seat_names = ["S1"]
            return (
                f"Currently, there are **{len(seat_names)} candidate seat(s)** ({', '.join(f'Seat {s}' for s in seat_names)}) "
                f"identified and monitored in the **{self.video_name}** footage."
            )

        # ── Live Footage / What is happening ──────────────────────────────────
        if any(w in q_lower for w in ["what is happening", "what do you see", "live footage", "current status", "current situation", "what are you seeing", "live status"]):
            seat_names = [s.seat_id for s in self.active_seats] if self.active_seats else list(self.scorer.seats.keys())
            if not seat_names:
                seat_names = ["S1"]
            lines = [
                "📹 **Live Footage Analysis Summary:**",
                f"• **Footage Source:** `{self.video_name}` • **Monitored Time:** `{self._fmt_time(self.sim_time)}` ({self.sim_time:.1f}s)",
                f"• **Active Candidate Desks:** {len(seat_names)} ({', '.join(f'Seat {s}' for s in seat_names)})\n",
            ]
            for sid in seat_names:
                lvl = self.scorer.get_level(sid, self.sim_time) if self.scorer else ThreatLevel.INFO
                sc = self.scorer.get_score(sid, self.sim_time) if self.scorer else 0.0
                p = self.perception_results.get(sid)
                telemetry = []
                if p:
                    if getattr(p, "head_visible", True):
                        yaw = getattr(p, "yaw", None)
                        if yaw is not None:
                            dir_str = "facing forward" if abs(yaw) <= 15 else ("turned right" if yaw > 0 else "turned left")
                            telemetry.append(f"head {dir_str} ({yaw:+.1f}°)")
                        else:
                            telemetry.append("present in seat")
                    else:
                        telemetry.append("not detected in seat")
                    if getattr(p, "hands_below_desk", False):
                        telemetry.append("wrists below desk")
                    else:
                        telemetry.append("hands on desk")
                pose_str = "; ".join(telemetry) if telemetry else "standard posture"
                lines.append(f"- **Seat {sid}:** Status `{lvl.value}` (Score: {sc:.1f}) — *{pose_str}*")
            return "\n".join(lines)

        # ── Cheating inquiry ──────────────────────────────────────────────────
        if "cheat" in q_lower:
            alert_seats = [sid for sid in self.scorer.seats.keys() if self.scorer.get_level(sid, self.sim_time) == ThreatLevel.ALERT]
            watch_seats = [sid for sid in self.scorer.seats.keys() if self.scorer.get_level(sid, self.sim_time) == ThreatLevel.WATCH]
            if alert_seats:
                return (
                    f"⚠️ Under our ethical invigilation framework, the system **never declares cheating** directly; "
                    f"it flags objective physical rule violations for human review.\n\n"
                    f"Currently, candidate(s) at **{', '.join(f'Seat {s}' for s in alert_seats)}** are under **ALERT** status "
                    f"due to confirmed rule violations (e.g. mobile device detection or repeated glances). "
                    f"Review the recorded video evidence and candidate desk."
                )
            elif watch_seats:
                return (
                    f"No candidates are on ALERT, but candidate(s) at **{', '.join(f'Seat {s}' for s in watch_seats)}** "
                    f"are under **WATCH** status for minor unusual movements."
                )
            else:
                return (
                    f"✅ No suspicious exam rule violations or cheating indicators have been confirmed. "
                    f"All monitored candidate(s) appear to follow standard exam regulations."
                )

        # Detect seat reference: e.g. "s1", "seat 1", "student on s1", "student 1"
        seat_match = (
            re.search(r"\b(s\d+)\b", q_lower)
            or re.search(r"seat\s*(\d+)", q_lower)
            or re.search(r"student\s*(?:on|at|in)?\s*(s?\d+)", q_lower)
        )
        if seat_match:
            grp = seat_match.group(1)
            target_seat = grp.upper() if grp.upper().startswith("S") else f"S{grp}"
        else:
            target_seat = None

        # ── Re-inspect ────────────────────────────────────────────────────────
        if "reinspect" in q_lower and target_seat:
            res = self.reinspect(target_seat, 0.0, 999999.0)
            if res.get("status") == "insufficient evidence":
                return (
                    f"I tried to re-examine the footage for **Seat {target_seat}**, but no stored "
                    f"video clip was found for that period. Please run a video analysis first."
                )
            objs = res.get("re_evaluated_objects") or []
            yaw = res.get("re_evaluated_yaw")
            parts = []
            if objs:
                parts.append(f"detected objects: {', '.join(objs)}")
            if yaw and abs(yaw) > 20:
                parts.append(f"head turned at {yaw:.0f}°")
            detail = "; ".join(parts) if parts else "nothing additional found"
            return (
                f"I re-examined **{res.get('frame_count', 0)}** frames of footage for **Seat {target_seat}**. "
                f"The re-analysis found: {detail}. "
                f"Original flag was **{res.get('original_event', 'none')}** and re-analysis "
                f"confidence is **{res.get('confidence', 0):.0%}**."
            )

        # ── Rule keywords detection ───────────────────────────────────────────
        phone_kw = ["phone", "mobile", "cell", "device", "smartphone"]
        passing_kw = ["pass", "item pass", "hand movement", "reaching", "reach", "wrist", "cheat paper"]
        head_kw = ["head", "turn", "turned", "look", "glance", "neighbour"]
        hidden_kw = ["hidden", "hands hidden", "under desk", "lap"]
        outofst_kw = ["out of seat", "stood", "standing", "absent", "left seat"]

        matched_rule = None
        if any(w in q_lower for w in phone_kw):
            matched_rule = "R4"
        elif any(w in q_lower for w in passing_kw):
            matched_rule = "R6"
        elif any(w in q_lower for w in head_kw):
            matched_rule = "R1"
        elif any(w in q_lower for w in hidden_kw):
            matched_rule = "R3"
        elif any(w in q_lower for w in outofst_kw):
            matched_rule = "R8"

        def _dedup(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            res = []
            seen = set()
            for x in items:
                k = (x.get("seat"), x.get("rule"), int(float(x.get("t_start", 0))))
                if k not in seen:
                    seen.add(k)
                    res.append(x)
            return res

        # ── Seat-specific questions (with or without specific rule) ───────────
        if target_seat:
            events_seat = self.memory.list_events(seat=target_seat)

            # A) Question about a specific rule for that seat (e.g. "is s1 using mobile")
            if matched_rule:
                rule_events = [e for e in events_seat if e["rule"].upper().startswith(matched_rule)]
                rule_events = _dedup(rule_events)
                behaviour = self._rule_to_english(matched_rule)
                if rule_events:
                    lines = [
                        f"Yes — the AI confirmed that the student at **Seat {target_seat}** {behaviour} "
                        f"(flagged at **{len(rule_events)} point(s)** in the video):\n"
                    ]
                    for ev in rule_events:
                        lines.append(f"- {self._narrate_event(ev)}")
                    return "\n".join(lines)
                else:
                    return (
                        f"No — the student at **Seat {target_seat}** was **not** observed {behaviour} "
                        f"during the analyzed video."
                    )

            # B) General question about that seat (e.g. "what is s1 doing", "timeline s1", "analysis of s1")
            if not events_seat:
                percep = self.perception_results.get(target_seat)
                cur_score = self.scorer.get_score(target_seat, self.sim_time) if self.scorer else 0.0
                cur_lvl = self.scorer.get_level(target_seat, self.sim_time) if self.scorer else ThreatLevel.INFO
                status_desc = []
                if percep:
                    if getattr(percep, "head_visible", True):
                        yaw = getattr(percep, "yaw", None)
                        if yaw is not None:
                            dir_str = "facing forward" if abs(yaw) <= 15 else ("turned right" if yaw > 0 else "turned left")
                            status_desc.append(f"head is {dir_str} (yaw: {yaw:+.1f}°)")
                        else:
                            status_desc.append("present in seat")
                    else:
                        status_desc.append("candidate not detected in seat")
                    if getattr(percep, "hands_below_desk", False):
                        status_desc.append("wrists concealed below desk line")
                    else:
                        status_desc.append("hands visible on desk")
                details_text = f" Current telemetry: *{'; '.join(status_desc)}*." if status_desc else ""
                return (
                    f"Candidate at **Seat {target_seat}** is currently at **{cur_lvl.value}** threat status (Score: {cur_score:.1f})."
                    f"{details_text} No suspicious rule infractions or cheating indicators were confirmed for this seat during the analyzed footage."
                )

            deduped_seat = _dedup(events_seat)
            sentences = [f"Here is what was observed for the student at **Seat {target_seat}** during the exam:\n"]
            for i, ev in enumerate(deduped_seat, 1):
                sentences.append(f"{i}. {self._narrate_event(ev)}")
            sentences.append(
                f"\nA total of **{len(deduped_seat)} distinct incident(s)** were flagged for Seat {target_seat}."
            )
            return "\n".join(sentences)

        # ── Whole-room specific rule questions (e.g. "were any phones detected?")
        if matched_rule:
            events = self.memory.list_events(rule=matched_rule)
            behaviour = self._rule_to_english(matched_rule)
            if not events:
                return f"No incidents of '{behaviour}' were detected during the video analysis."
            seats_hit = list(dict.fromkeys(e["seat"] for e in events))
            seat_list = ", ".join(f"**Seat {s}**" for s in seats_hit)
            example_sentences = [self._narrate_event(e) for e in events[:4]]
            return (
                f"Yes — the AI detected **{len(events)} incident(s)** of '{behaviour}' "
                f"involving {seat_list}.\n\n"
                + "\n".join(f"- {s}" for s in example_sentences)
            )

        # ── Who is on alert / watch ───────────────────────────────────────────
        if any(w in q_lower for w in ["alert", "watch", "warn", "threat", "concern"]):
            level = "Alert" if any(w in q_lower for w in ["alert", "critical", "serious"]) else "Watch"
            alerts = self.list_alerts(level=level)
            if not alerts:
                return (
                    f"Good news — no students are currently flagged at **{level}** level. "
                    f"The exam room appears calm at this time."
                )
            lines = [f"The following students are currently under **{level}** status:\n"]
            for a in alerts:
                recent = a["recent_events"]
                recent_txt = ", ".join(self._rule_to_english(r) for r in recent) if recent else "no recent incidents"
                level_phrase = self._LEVEL_PHRASES.get(a["level"], a["level"])
                lines.append(
                    f"- **Seat {a['seat']}** {level_phrase}. "
                    f"They have **{a['event_count']} flagged event(s)** so far. "
                    f"Most recent behaviour: {recent_txt}."
                )
            return "\n".join(lines)

        # ── Top / most flagged students ───────────────────────────────────────
        if any(w in q_lower for w in ["top", "most", "highest", "worst", "rank", "who", "suspicious"]):
            top = self.top_students(n=3)
            if not top:
                return "No suspicious activity has been recorded yet. The exam is proceeding normally."
            lines = ["### Top Flagged Students with the most suspicious incidents so far:\n"]
            for i, s in enumerate(top, 1):
                seat_events = self.memory.list_events(seat=s["seat"])
                rule_counts: Dict[str, int] = collections.defaultdict(int)
                for e in seat_events:
                    rule_counts[e["rule"]] += 1
                behaviours = ", ".join(
                    f"{self._rule_to_english(r)} ({c}x)"
                    for r, c in sorted(rule_counts.items(), key=lambda x: x[1], reverse=True)
                )
                lines.append(
                    f"{i}. **Seat {s['seat']}** — **{s['event_count']} incident(s)** detected. "
                    f"Observed behaviours: {behaviours or 'none recorded'}."
                )
            return "\n".join(lines)

        # ── Evidence retrieval ────────────────────────────────────────────────
        ev_match = re.search(r"event\s*#?\s*(\d+)", q_lower)
        if ev_match or "evidence" in q_lower:
            ev_id = int(ev_match.group(1)) if ev_match else 1
            ev = self.get_evidence(ev_id)
            if ev.get("status") == "insufficient evidence":
                return (
                    f"The evidence for incident #{ev_id} is unfortunately not strong enough to confirm "
                    f"(confidence {ev.get('confidence', 0):.0%}). No snapshot or clip is available."
                )
            if ev.get("status") == "error":
                return f"I couldn't find incident #{ev_id} in the records."
            behaviour = self._rule_to_english(ev["rule"])
            t_range = ev.get("timestamps", (ev.get("t_start", 0), ev.get("t_end", 0)))
            return (
                f"**Incident #{ev_id}** involved the student at **Seat {ev['seat']}**, who "
                f"{behaviour} between **{self._fmt_time(t_range[0])}** and "
                f"**{self._fmt_time(t_range[1])}** into the exam "
                f"(confidence: {ev['confidence']:.0%}).\n\n"
                f"{'A snapshot has been saved at: `' + ev['snapshot_path'] + '`' if ev.get('snapshot_path') else 'No snapshot available.'}\n"
                f"{'A video clip is available at: `' + ev['clip_path'] + '`' if ev.get('clip_path') else 'No video clip stored.'}"
            )

        # ── Default: Comprehensive Exam Invigilation Report ───────────────────
        return self.generate_exam_report()

    def _try_ollama(self, question: str) -> Optional[str]:
        """Optional query parser via local Ollama LLM if available."""
        if self._ollama_available is False:
            return None
        prompt = (
            "You are an offline Exam Invigilation Assistant. Never declare anyone is 'cheating'. "
            "Only describe observed physical behaviors, rule flags, seat numbers, confidence and evidence. "
            f"Invigilator question: {question}\n\nAnswer concisely based on invigilation telemetry:"
        )
        data = json.dumps({"model": self.ollama_model, "prompt": prompt, "stream": False}).encode("utf-8")
        req = urllib.request.Request(self.ollama_url, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=1.0) as resp:
                res = json.loads(resp.read().decode("utf-8"))
                self._ollama_available = True
                return res.get("response")
        except Exception:
            self._ollama_available = False
            return None
