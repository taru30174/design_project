"""
src/memory.py  –  EventMemory (SQLite) & Evidence Storage
==========================================================
Stores suspicious events in an SQLite database:
  - events(id, session, seat, t_start, t_end, rule, weight, confidence,
           snapshot_path, clip_path, details, created_at)
  - summaries(id, session, minute_idx, seat, event_count, max_score, level)

Features:
  - Saves JPEG snapshot and 6s video clip ONLY for flagged events
  - Configurable retention cleanup (default 30 days)
  - Strict privacy: No facial recognition embeddings, no student identities
"""
from __future__ import annotations

import datetime
import logging
import os
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .scorer import SuspiciousEvent, ThreatLevel

log = logging.getLogger(__name__)


class EventMemory:
    """
    SQLite persistence for flagged exam invigilation events and video evidence.
    """

    def __init__(
        self,
        db_path: str = "exam_invig.db",
        snapshot_dir: str = "snapshots",
        clip_dir: str = "clips",
        session_id: str = "default_session",
        retention_days: int = 30,
    ) -> None:
        self.db_path = db_path
        self.snapshot_dir = Path(snapshot_dir)
        self.clip_dir = Path(clip_dir)
        self.session_id = session_id
        self.retention_days = retention_days

        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.clip_dir.mkdir(parents=True, exist_ok=True)

        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        conn = self._get_connection()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session TEXT NOT NULL,
                    seat TEXT NOT NULL,
                    t_start REAL NOT NULL,
                    t_end REAL NOT NULL,
                    rule TEXT NOT NULL,
                    weight INTEGER NOT NULL,
                    confidence REAL NOT NULL,
                    snapshot_path TEXT,
                    clip_path TEXT,
                    details TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS summaries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session TEXT NOT NULL,
                    minute_idx INTEGER NOT NULL,
                    seat TEXT NOT NULL,
                    event_count INTEGER NOT NULL,
                    max_score REAL NOT NULL,
                    level TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
            conn.commit()
        finally:
            conn.close()

    def save_evidence(
        self,
        event: SuspiciousEvent,
        representative_frame: Optional[np.ndarray],
        clip_frames: Optional[List[np.ndarray]] = None,
        fps: float = 25.0,
    ) -> Tuple[Optional[str], Optional[str]]:
        """
        Saves a JPEG snapshot and an optional short clip (e.g. 6s) ONLY for flagged events.
        """
        snapshot_path: Optional[str] = None
        clip_path: Optional[str] = None

        timestamp_str = f"t{int(event.t_start)}_{int(event.t_end)}"
        base_name = f"{self.session_id}_{event.seat_id}_{event.rule_id}_{timestamp_str}"

        # 1. Save JPEG Snapshot
        if representative_frame is not None:
            snap_file = self.snapshot_dir / f"{base_name}.jpg"
            cv2.imwrite(str(snap_file), representative_frame)
            snapshot_path = str(snap_file)

        # 2. Save 6s video clip
        if clip_frames and len(clip_frames) > 0:
            clip_file = self.clip_dir / f"{base_name}.mp4"
            h, w = clip_frames[0].shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(str(clip_file), fourcc, fps, (w, h))
            for f in clip_frames:
                out.write(f)
            out.release()
            clip_path = str(clip_file)

        return snapshot_path, clip_path

    def insert_event(
        self,
        event: SuspiciousEvent,
        representative_frame: Optional[np.ndarray] = None,
        clip_frames: Optional[List[np.ndarray]] = None,
        fps: float = 25.0,
    ) -> int:
        """
        Persist a flagged event and its visual evidence to SQLite.
        Returns the new event_id.
        """
        snap_path, clip_path = self.save_evidence(event, representative_frame, clip_frames, fps)
        event.snapshot_path = snap_path
        event.clip_path = clip_path

        conn = self._get_connection()
        try:
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO events (session, seat, t_start, t_end, rule, weight, confidence,
                                    snapshot_path, clip_path, details)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    self.session_id,
                    event.seat_id,
                    event.t_start,
                    event.t_end,
                    event.rule_id,
                    event.weight,
                    event.confidence,
                    snap_path,
                    clip_path,
                    event.details,
                ),
            )
            conn.commit()
            return int(cur.lastrowid)
        finally:
            conn.close()

    def insert_summary(
        self,
        minute_idx: int,
        seat: str,
        event_count: int,
        max_score: float,
        level: ThreatLevel | str,
    ) -> None:
        """Record per-minute room summary row."""
        lvl_str = level.value if isinstance(level, ThreatLevel) else str(level)
        conn = self._get_connection()
        try:
            conn.execute(
                """
                INSERT INTO summaries (session, minute_idx, seat, event_count, max_score, level)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (self.session_id, minute_idx, seat, event_count, max_score, lvl_str),
            )
            conn.commit()
        finally:
            conn.close()

    def get_event(self, event_id: int) -> Optional[Dict]:
        conn = self._get_connection()
        try:
            row = conn.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def list_events(
        self,
        seat: Optional[str] = None,
        rule: Optional[str] = None,
        t0: Optional[float] = None,
        t1: Optional[float] = None,
        min_weight: Optional[int] = None,
    ) -> List[Dict]:
        query = "SELECT * FROM events WHERE session = ?"
        params: List = [self.session_id]

        if seat:
            query += " AND seat = ?"
            params.append(seat)
        if rule:
            # Accept short prefix ("R4") or full name ("R4Phone") — match by prefix
            rule_prefix = rule[:2].upper()  # e.g. "R4" from "R4Phone" or "R4"
            query += " AND UPPER(rule) LIKE ?"
            params.append(f"{rule_prefix}%")
        if t0 is not None:
            query += " AND t_end >= ?"
            params.append(t0)
        if t1 is not None:
            query += " AND t_start <= ?"
            params.append(t1)
        if min_weight is not None:
            query += " AND weight >= ?"
            params.append(min_weight)

        query += " ORDER BY t_start ASC"

        conn = self._get_connection()
        try:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def clear_session(self) -> int:
        """Delete all events for the current session_id (call before a new video analysis)."""
        conn = self._get_connection()
        try:
            cur = conn.cursor()
            rows = cur.execute(
                "SELECT snapshot_path, clip_path FROM events WHERE session = ?",
                (self.session_id,),
            ).fetchall()
            for r in rows:
                for fld in ("snapshot_path", "clip_path"):
                    p = r[fld]
                    if p and os.path.exists(p):
                        try:
                            os.remove(p)
                        except OSError:
                            pass
            cur.execute("DELETE FROM events WHERE session = ?", (self.session_id,))
            cur.execute("DELETE FROM summaries WHERE session = ?", (self.session_id,))
            deleted = cur.rowcount
            conn.commit()
            return deleted
        finally:
            conn.close()

    def cleanup_old_records(self) -> int:
        """Delete records older than retention_days."""
        cutoff_date = (datetime.datetime.now() - datetime.timedelta(days=self.retention_days)).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        conn = self._get_connection()
        try:
            cur = conn.cursor()
            old_rows = cur.execute("SELECT snapshot_path, clip_path FROM events WHERE created_at < ?", (cutoff_date,)).fetchall()
            for r in old_rows:
                if r["snapshot_path"] and os.path.exists(r["snapshot_path"]):
                    try:
                        os.remove(r["snapshot_path"])
                    except OSError:
                        pass
                if r["clip_path"] and os.path.exists(r["clip_path"]):
                    try:
                        os.remove(r["clip_path"])
                    except OSError:
                        pass

            cur.execute("DELETE FROM events WHERE created_at < ?", (cutoff_date,))
            deleted = cur.rowcount
            cur.execute("DELETE FROM summaries WHERE created_at < ?", (cutoff_date,))
            conn.commit()
            return deleted
        finally:
            conn.close()
