"""
tests/test_phase3.py  –  Unit tests for Phase 3: EventMemory & QueryAgent tools
================================================================================
"""
import os
import tempfile
import numpy as np
import pytest

from src.agent import QueryAgent
from src.config import Config
from src.memory import EventMemory
from src.scorer import Scorer, SuspiciousEvent, ThreatLevel


@pytest.fixture
def temp_memory():
    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = os.path.join(tmp_dir, "test.db")
        snap_dir = os.path.join(tmp_dir, "snaps")
        clip_dir = os.path.join(tmp_dir, "clips")
        mem = EventMemory(
            db_path=db_path,
            snapshot_dir=snap_dir,
            clip_dir=clip_dir,
            session_id="test_sess",
            retention_days=30,
        )
        yield mem


def test_memory_insert_and_evidence(temp_memory):
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    event = SuspiciousEvent(
        seat_id="S1",
        rule_id="R4",
        rule_name="Cell phone detected",
        weight=5,
        confidence=0.88,
        t_start=10.0,
        t_end=12.0,
        details="Cell phone detected on desk",
    )

    ev_id = temp_memory.insert_event(event, representative_frame=frame, clip_frames=[frame, frame])
    assert ev_id == 1

    stored = temp_memory.get_event(ev_id)
    assert stored is not None
    assert stored["seat"] == "S1"
    assert stored["rule"] == "R4"
    assert os.path.exists(stored["snapshot_path"])
    assert os.path.exists(stored["clip_path"])

    # Test summary insert
    temp_memory.insert_summary(minute_idx=1, seat="S1", event_count=1, max_score=5.0, level=ThreatLevel.WATCH)
    events_list = temp_memory.list_events(seat="S1")
    assert len(events_list) == 1


def test_agent_tools(temp_memory):
    cfg = Config(dry_run=True)
    scorer = Scorer()

    # Pre-populate memory and scorer
    frame = np.zeros((50, 50, 3), dtype=np.uint8)
    e1 = SuspiciousEvent("S1", "R4", "Phone", 5, 0.90, 5.0, 7.0, "Phone seen")
    e2 = SuspiciousEvent("S1", "R1", "Head turned", 1, 0.75, 10.0, 13.0, "Turned right")
    e3 = SuspiciousEvent("S2", "R1", "Head turned", 1, 0.80, 12.0, 15.0, "Turned left")

    temp_memory.insert_event(e1, representative_frame=frame)
    temp_memory.insert_event(e2, representative_frame=frame)
    temp_memory.insert_event(e3, representative_frame=frame)

    scorer.record_event(e1)
    scorer.record_event(e2)
    scorer.record_event(e3)

    agent = QueryAgent(memory=temp_memory, scorer=scorer, cfg=cfg)

    # 1. list_alerts
    alerts = agent.list_alerts(level="Watch", since=0.0)
    assert len(alerts) >= 1
    assert alerts[0]["seat"] == "S1"

    # 2. student_timeline
    timeline = agent.student_timeline("S1")
    assert len(timeline) == 2
    assert timeline[0]["rule"] == "R4"

    # 3. count_events
    cnt = agent.count_events(rule="R1")
    assert cnt == 2

    # 4. top_students
    top = agent.top_students(n=2)
    assert len(top) == 2
    assert top[0]["seat"] == "S1"

    # 5. get_evidence
    evidence = agent.get_evidence(1)
    assert evidence["seat"] == "S1"
    assert evidence["confidence"] == 0.90
    assert "snapshot_path" in evidence

    # 6. summarize_room
    summary = agent.summarize_room()
    assert summary["total_events"] == 3
    assert summary["flagged_seats_count"] == 2


def test_agent_insufficient_evidence(temp_memory):
    cfg = Config(dry_run=True)
    scorer = Scorer()
    # Event with very low confidence and no media
    low_conf_ev = SuspiciousEvent("S3", "R1", "Head turned", 1, 0.15, 2.0, 3.0)
    ev_id = temp_memory.insert_event(low_conf_ev)

    agent = QueryAgent(memory=temp_memory, scorer=scorer, cfg=cfg)
    ev_info = agent.get_evidence(ev_id)
    assert ev_info["status"] == "insufficient evidence"


def test_agent_natural_language_queries(temp_memory):
    cfg = Config(dry_run=True)
    scorer = Scorer()
    # Add an event so top query has data
    ev = SuspiciousEvent("S1", "R1", "Head turned", 1, 0.8, 1.0, 2.0)
    temp_memory.insert_event(ev)
    scorer.record_event(ev)

    agent = QueryAgent(memory=temp_memory, scorer=scorer, cfg=cfg)

    # Test timeline query
    resp = agent.query("Show me timeline for S1")
    assert "Seat S1" in resp

    # Test alerts query
    resp_alerts = agent.query("Who is currently on alert?")
    assert "Alert" in resp_alerts

    # Test top students
    resp_top = agent.query("Who are the top students?")
    assert "Top" in resp_top
