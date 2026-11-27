"""
src/benchmark.py  –  Invigilation Pipeline Benchmark & Performance Evaluation
=============================================================================
Computes:
1. Processing time, FPS, and % of seat-frames skipped with MotionGate ON vs. OFF.
2. Event-level Precision, Recall, F1, and False Alarms per student-hour against
   a ground-truth CSV (columns: seat, t_start, t_end, label).
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import time
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .config import Config, SeatConfig
from .gate import MotionGate
from .memory import EventMemory
from .perception_class import PerceptionClassroom
from .reader import VideoReader
from .rules import RuleEngine
from .scorer import Scorer, SuspiciousEvent

log = logging.getLogger(__name__)


def generate_sample_ground_truth(csv_path: str) -> None:
    """Generate a sample ground-truth CSV for testing benchmark evaluation."""
    data = [
        {"seat": "S1", "t_start": 2.0, "t_end": 5.0, "label": "R1"},
        {"seat": "S3", "t_start": 1.0, "t_end": 3.0, "label": "R4"},
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["seat", "t_start", "t_end", "label"])
        writer.writeheader()
        writer.writerows(data)


def run_benchmark_pipeline(
    cfg: Config,
    max_segments: int = 10,
    use_gate: bool = True,
) -> Tuple[float, float, float, List[SuspiciousEvent]]:
    """
    Runs the pipeline over `max_segments` segments.
    Returns: (elapsed_seconds, effective_fps, percent_skipped, list_of_flagged_events)
    """
    reader = VideoReader(cfg, max_segments=max_segments)
    gate = MotionGate(cfg, cfg.seats) if use_gate else None
    perception = PerceptionClassroom(cfg)
    perception.warmup()
    rule_engine = RuleEngine(cfg)
    scorer = Scorer()

    flagged_events: List[SuspiciousEvent] = []
    total_seat_evals = 0
    heavy_runs = 0
    total_frames = 0

    t_start_wall = time.perf_counter()

    for seg in reader.segments():
        total_frames += len(seg.frames)
        if use_gate and gate:
            gate_decisions = gate.evaluate(seg)
        else:
            gate_decisions = {s.seat_id: True for s in cfg.seats}

        seat_results = {}
        for s in cfg.seats:
            total_seat_evals += 1
            if gate_decisions.get(s.seat_id, False):
                heavy_runs += 1
                res = perception.process_seat(seg.frames, s.seat_id, seg.t_start, seg.t_end, s)
                seat_results[s.seat_id] = res

        events = rule_engine.evaluate_all(seat_results, cfg.seats, seg.t_end)
        for ev in events:
            if scorer.can_trigger(ev.seat_id, ev.rule_id, ev.t_end):
                scorer.record_event(ev)
                flagged_events.append(ev)

    elapsed = time.perf_counter() - t_start_wall
    fps = total_frames / max(0.001, elapsed)
    percent_skipped = 100.0 * (1.0 - (heavy_runs / max(1, total_seat_evals)))

    return elapsed, fps, percent_skipped, flagged_events


def evaluate_ground_truth(
    flagged_events: List[SuspiciousEvent],
    gt_csv_path: str,
    total_video_duration_s: float,
    num_students: int,
) -> Dict[str, float]:
    """
    Evaluates detected events against ground truth:
    - Match if seat matches, rule matches, and time overlap > 0.
    - Precision, Recall, F1 score.
    - False alarms per student-hour: (FP / (num_students * (duration_s / 3600))).
    """
    if not os.path.exists(gt_csv_path):
        return {"error": f"Ground-truth file not found: {gt_csv_path}"}

    gt_df = pd.read_csv(gt_csv_path)

    matched_gt = set()
    true_positives = 0
    false_positives = 0

    for ev in flagged_events:
        matched = False
        for idx, row in gt_df.iterrows():
            if ev.seat_id == str(row["seat"]) and ev.rule_id == str(row["label"]):
                # Check interval overlap
                overlap = max(0.0, min(ev.t_end, float(row["t_end"])) - max(ev.t_start, float(row["t_start"])))
                if overlap > 0.0:
                    matched = True
                    matched_gt.add(idx)
                    break
        if matched:
            true_positives += 1
        else:
            false_positives += 1

    false_negatives = len(gt_df) - len(matched_gt)

    precision = true_positives / max(1, true_positives + false_positives)
    recall = true_positives / max(1, true_positives + false_negatives)
    f1 = 2 * (precision * recall) / max(1e-5, precision + recall)

    student_hours = max(0.0001, (num_students * total_video_duration_s) / 3600.0)
    fa_per_student_hour = false_positives / student_hours

    return {
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "false_alarms_per_student_hour": round(fa_per_student_hour, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Exam Invigilation Assistant Benchmark")
    parser.add_argument("--dry-run", action="store_true", default=True, help="Run synthetic pipeline")
    parser.add_argument("--segments", type=int, default=10, help="Segments to benchmark")
    parser.add_argument("--seats-file", type=str, default="seats.json")
    parser.add_argument("--gt-csv", type=str, default="ground_truth.csv")
    args = parser.parse_args()

    cfg = Config(dry_run=args.dry_run)
    if os.path.exists(args.seats_file):
        with open(args.seats_file) as f:
            cfg.seats = [SeatConfig(**s) for s in json.load(f)]

    if not os.path.exists(args.gt_csv):
        generate_sample_ground_truth(args.gt_csv)

    print("================================================================")
    print("        EXAM INVIGILATION ASSISTANT — BENCHMARK SUITE          ")
    print("================================================================")
    if args.dry_run:
        print(" [NOTE] Running in DRY-RUN mode. Synthetic timings reported.")

    # 1. Gate ON
    print("\n[1/2] Benchmarking pipeline with MotionGate = ON...")
    elapsed_on, fps_on, skipped_on, events_on = run_benchmark_pipeline(cfg, args.segments, use_gate=True)
    print(f"  -> Elapsed: {elapsed_on:.2f}s | FPS: {fps_on:.1f} | Seat-Frames Skipped: {skipped_on:.1f}%")

    # 2. Gate OFF
    print("\n[2/2] Benchmarking pipeline with MotionGate = OFF (Heavy on all seats)...")
    elapsed_off, fps_off, skipped_off, events_off = run_benchmark_pipeline(cfg, args.segments, use_gate=False)
    print(f"  -> Elapsed: {elapsed_off:.2f}s | FPS: {fps_off:.1f} | Seat-Frames Skipped: {skipped_off:.1f}%")

    # Metrics comparison
    speedup = elapsed_off / max(0.001, elapsed_on)
    print(f"\n>> MotionGate Speedup Factor: {speedup:.2f}x (Skipped {skipped_on:.1f}% seat-frames)")

    # Ground truth evaluation
    total_duration = args.segments * cfg.segment_seconds
    gt_stats = evaluate_ground_truth(events_on, args.gt_csv, total_duration, len(cfg.seats))
    print("\n--- Detection Quality vs Ground Truth ---")
    for k, v in gt_stats.items():
        print(f"  • {k}: {v}")
    print("================================================================")


if __name__ == "__main__":
    main()
