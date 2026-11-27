"""
run_phase1.py  –  Quick verification entry point for Phase 1
=============================================================
Runs reader, gate, and perception in classroom mode (--dry-run).
"""
import argparse
import json
import logging
import time

from src.config import Config, SeatConfig
from src.gate import MotionGate
from src.perception_class import PerceptionClassroom
from src.reader import VideoReader

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("Phase1Runner")


def main():
    parser = argparse.ArgumentParser(description="Phase 1 Classroom Invigilation Smoke Test")
    parser.add_argument("--dry-run", action="store_true", default=True, help="Run with synthetic data")
    parser.add_argument("--segments", type=int, default=5, help="Number of segments to process")
    parser.add_argument("--seats-file", type=str, default="seats.json", help="Path to seats configuration")
    args = parser.parse_args()

    cfg = Config(dry_run=args.dry_run)
    with open(args.seats_file, "r") as f:
        seats_data = json.load(f)
    cfg.seats = [SeatConfig(**s) for s in seats_data]

    log.info("Initialized configuration for %d seats (Mode: Classroom). Dry-run: %s", len(cfg.seats), cfg.dry_run)

    reader = VideoReader(cfg, max_segments=args.segments)
    gate = MotionGate(cfg, cfg.seats)
    perception = PerceptionClassroom(cfg)
    perception.warmup()

    total_seats_evaluated = 0
    total_heavy_runs = 0
    start_time = time.time()

    for seg in reader.segments():
        gate_decisions = gate.evaluate(seg)
        active_seats = [sid for sid, active in gate_decisions.items() if active]
        log.info(
            "Segment %d (t=%.1fs - %.1fs) | Active seats: %s / %d",
            seg.segment_idx,
            seg.t_start,
            seg.t_end,
            active_seats,
            len(cfg.seats),
        )

        for seat_cfg in cfg.seats:
            total_seats_evaluated += 1
            if gate_decisions.get(seat_cfg.seat_id, False):
                total_heavy_runs += 1
                res = perception.process_seat(seg.frames, seat_cfg.seat_id, seg.t_start, seg.t_end, seat_cfg)
                log.info(
                    "  [Seat %s] Yaw: %s | FaceCount: %d | HandsBelow: %s | Objs: %s",
                    seat_cfg.seat_id,
                    f"{res.yaw:.1f}°" if res.yaw is not None else "None",
                    res.face_count,
                    res.hands_below_desk,
                    [o["label"] for o in res.detected_objects],
                )

    elapsed = time.time() - start_time
    skip_rate = 100.0 * (1.0 - (total_heavy_runs / max(1, total_seats_evaluated)))
    log.info("Finished Phase 1 test in %.2fs.", elapsed)
    log.info("Total seat evaluations: %d | Heavy perception executions: %d (Skipped: %.1f%%)",
             total_seats_evaluated, total_heavy_runs, skip_rate)


if __name__ == "__main__":
    main()
