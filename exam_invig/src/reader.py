"""
src/reader.py  –  VideoReader (classroom, single wide camera)
=============================================================
Yields one-second Segment objects from:
  • a video file  (MP4 / AVI / …)
  • a webcam      (pass source="0", "1", …)
  • dry_run=True  → synthetic frames, no hardware needed

Every frame is resized to cfg.target_width pixels wide (aspect preserved).
"""
from __future__ import annotations

import logging
from typing import Generator, List, Optional, Tuple

import cv2
import numpy as np

from .config import Config

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _resize(frame: np.ndarray, target_width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if w == target_width:
        return frame
    scale = target_width / w
    return cv2.resize(frame, (target_width, max(1, int(h * scale))),
                      interpolation=cv2.INTER_LINEAR)


def _synthetic_frame(width: int, height: int, t: float) -> np.ndarray:
    """
    Deterministic synthetic classroom frame for --dry-run.
    Content varies with time so the motion gate sees realistic diffs.
    """
    rng = np.random.default_rng(seed=int(t * 30) % (2 ** 31))
    frame = rng.integers(60, 190, (height, width, 3), dtype=np.uint8)
    # --- floor / desks ---
    desk_y = int(height * 0.55)
    cv2.rectangle(frame, (0, desk_y), (width, height), (140, 120, 90), -1)
    # --- three fake student blobs ---
    for i, frac in enumerate([0.2, 0.5, 0.8]):
        cx = int(width * frac)
        # head
        head_y = int(desk_y * 0.45 + 15 * np.sin(t * 0.5 + i))
        cv2.ellipse(frame, (cx, head_y), (22, 28), 0, 0, 360, (200, 170, 130), -1)
        # hand (moves slowly)
        hx = cx + int(40 * np.sin(t * 0.9 + i * 2))
        hy = desk_y + 25
        cv2.circle(frame, (hx, hy), 9, (190, 150, 120), -1)
    return frame


# ─────────────────────────────────────────────────────────────────────────────
# Segment
# ─────────────────────────────────────────────────────────────────────────────

class Segment:
    """One-second bundle of BGR frames from the room camera."""
    __slots__ = ("frames", "t_start", "fps", "width", "height", "segment_idx")

    def __init__(self, frames: List[np.ndarray], t_start: float,
                 fps: float, width: int, height: int, segment_idx: int) -> None:
        self.frames      = frames
        self.t_start     = t_start        # video-time at first frame (seconds)
        self.fps         = fps
        self.width       = width
        self.height      = height
        self.segment_idx = segment_idx

    @property
    def t_end(self) -> float:
        return self.t_start + len(self.frames) / max(self.fps, 1.0)

    @property
    def middle_frame(self) -> np.ndarray:
        return self.frames[len(self.frames) // 2]

    def __repr__(self) -> str:   # pragma: no cover
        return (f"<Segment #{self.segment_idx} t={self.t_start:.1f}s "
                f"n={len(self.frames)} {self.width}×{self.height}>")


# ─────────────────────────────────────────────────────────────────────────────
# VideoReader
# ─────────────────────────────────────────────────────────────────────────────

class VideoReader:
    """
    Generator wrapper around OpenCV VideoCapture.

    Usage
    -----
    ::
        reader = VideoReader(cfg, max_segments=60)
        for seg in reader.segments():
            process(seg)

    Parameters
    ----------
    cfg : Config
    max_segments : int | None
        Stop early (useful for benchmarks / unit tests).
    """

    def __init__(self, cfg: Config, max_segments: Optional[int] = None) -> None:
        self.cfg = cfg
        self.max_segments = max_segments
        self._cap: Optional[cv2.VideoCapture] = None

    # ── public ────────────────────────────────────────────────────────

    def segments(self) -> Generator[Segment, None, None]:
        """Yield Segment objects, one per cfg.segment_seconds of video."""
        if self.cfg.dry_run:
            yield from self._dry_run_segments()
        else:
            yield from self._real_segments()

    # ── real video ────────────────────────────────────────────────────

    def _open(self) -> Tuple[cv2.VideoCapture, float]:
        src = self.cfg.source
        try:
            cap = cv2.VideoCapture(int(src))
        except (ValueError, TypeError):
            cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            raise OSError(
                f"VideoReader: cannot open '{src}'. "
                "Check the file path or webcam index."
            )
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        log.info("Opened '%s' — native %dx%d @ %.1f fps", src, w, h, fps)
        return cap, fps

    def _real_segments(self) -> Generator[Segment, None, None]:
        cap, fps = self._open()
        self._cap = cap
        frames_per_seg = max(1, int(round(fps * self.cfg.segment_seconds)))
        buf: List[np.ndarray] = []
        seg_idx = 0
        t_video = 0.0
        seg_t0  = 0.0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    if buf:
                        yield self._pack(buf, seg_t0, fps, seg_idx)
                    log.info("VideoReader: source exhausted (%d segments).", seg_idx)
                    break
                frame = _resize(frame, self.cfg.target_width)
                if not buf:
                    seg_t0 = t_video
                buf.append(frame)
                t_video += 1.0 / fps
                if len(buf) >= frames_per_seg:
                    yield self._pack(buf, seg_t0, fps, seg_idx)
                    buf = []
                    seg_idx += 1
                    if self.max_segments and seg_idx >= self.max_segments:
                        break
        finally:
            cap.release()
            self._cap = None

    # ── dry-run ───────────────────────────────────────────────────────

    def _dry_run_segments(self) -> Generator[Segment, None, None]:
        log.info("VideoReader: DRY-RUN — synthetic classroom frames.")
        fps = 25.0
        tw  = self.cfg.target_width
        th  = int(tw * 9 / 16)
        frames_per_seg = max(1, int(round(fps * self.cfg.segment_seconds)))
        t_video = 0.0
        seg_idx = 0
        while True:
            frames: List[np.ndarray] = []
            seg_t0 = t_video
            for _ in range(frames_per_seg):
                frames.append(_synthetic_frame(tw, th, t_video))
                t_video += 1.0 / fps
            yield self._pack(frames, seg_t0, fps, seg_idx)
            seg_idx += 1
            if self.max_segments and seg_idx >= self.max_segments:
                break

    # ── helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _pack(frames: List[np.ndarray], t_start: float,
              fps: float, seg_idx: int) -> Segment:
        h, w = frames[0].shape[:2]
        return Segment(list(frames), t_start, fps, w, h, seg_idx)

    # ── context manager ───────────────────────────────────────────────

    def __enter__(self)  -> "VideoReader": return self
    def __exit__(self, *_) -> None:
        if self._cap:
            self._cap.release()
            self._cap = None
