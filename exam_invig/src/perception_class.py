"""
src/perception_class.py  –  Perception for classroom mode
==========================================================
Analyses each student seat using:
- YOLOv8n-pose: keypoints (nose, eyes, ears, shoulders, wrists)
  -> yaw proxy via nose-to-ear/eye symmetry, wrist positions vs desk line
- YOLOv8n: object detection for cell phone and book, plus custom classes if supplied
- Fake detector support for --dry-run so zero model downloads are required
"""
from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import Config, SeatConfig
from .perception_base import BasePerception, PerceptionResult

log = logging.getLogger(__name__)

# COCO Keypoint indexes for YOLO-pose:
# 0: nose, 1: left_eye, 2: right_eye, 3: left_ear, 4: right_ear,
# 5: left_shoulder, 6: right_shoulder, 7: left_elbow, 8: right_elbow,
# 9: left_wrist, 10: right_wrist, 11: left_hip, 12: right_hip ...
KP_NOSE = 0
KP_LEFT_EYE = 1
KP_RIGHT_EYE = 2
KP_LEFT_EAR = 3
KP_RIGHT_EAR = 4
KP_LEFT_SHOULDER = 5
KP_RIGHT_SHOULDER = 6
KP_LEFT_WRIST = 9
KP_RIGHT_WRIST = 10


def compute_head_yaw_class(kpts: np.ndarray) -> Optional[float]:
    """
    Estimate head yaw proxy from 2D keypoints (shape (17, 3) or (17, 2)).
    Positive: turned right (viewer's perspective), Negative: turned left.
    Returns estimated angle in degrees (-90 to +90) or None if missing.
    """
    if kpts is None or len(kpts) < 5:
        return None

    # Check confidences if 3-dim (x, y, conf)
    def get_pt(idx: int) -> Optional[Tuple[float, float]]:
        pt = kpts[idx]
        if len(pt) >= 3 and pt[2] < 0.25:
            return None
        return float(pt[0]), float(pt[1])

    nose = get_pt(KP_NOSE)
    l_ear = get_pt(KP_LEFT_EAR)
    r_ear = get_pt(KP_RIGHT_EAR)
    l_eye = get_pt(KP_LEFT_EYE)
    r_eye = get_pt(KP_RIGHT_EYE)

    if nose is None:
        return None

    # Use ears if both visible, else eyes
    if l_ear is not None and r_ear is not None:
        ear_dist = abs(l_ear[0] - r_ear[0])
        if ear_dist > 5.0:
            mid_x = (l_ear[0] + r_ear[0]) / 2.0
            # offset from midline normalized by ear distance
            offset = (nose[0] - mid_x) / (ear_dist / 2.0)
            offset = max(-1.0, min(1.0, offset))
            return float(math.degrees(math.asin(offset)))

    if l_eye is not None and r_eye is not None:
        eye_dist = abs(l_eye[0] - r_eye[0])
        if eye_dist > 4.0:
            mid_x = (l_eye[0] + r_eye[0]) / 2.0
            offset = (nose[0] - mid_x) / (eye_dist / 2.0)
            offset = max(-1.0, min(1.0, offset))
            return float(math.degrees(math.asin(offset)))

    return None


class PerceptionClassroom(BasePerception):
    """
    Classroom perception using YOLOv8 pose and object detection.
    Supports dry-run synthetic mode for CPU testing without model files.
    """

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.pose_model = None
        self.det_model = None
        self.custom_model = None

    def warmup(self) -> None:
        if self.cfg.dry_run:
            log.info("PerceptionClassroom: running in DRY-RUN mode (mock detectors).")
            return

        try:
            from ultralytics import YOLO
            log.info("Loading YOLO models: %s, %s", self.cfg.yolo_pose_model, self.cfg.yolo_model)
            self.pose_model = YOLO(self.cfg.yolo_pose_model)
            self.det_model = YOLO(self.cfg.yolo_model)
            if self.cfg.yolo_custom_model:
                self.custom_model = YOLO(self.cfg.yolo_custom_model)
        except Exception as e:
            log.warning("Could not load real YOLO models (%s). Falling back to mock perception.", e)
            self.pose_model = None
            self.det_model = None

    def process_seat(
        self,
        frames: List[np.ndarray],
        seat_id: str,
        t_start: float,
        t_end: float,
        seat_cfg: Optional[SeatConfig] = None,
    ) -> PerceptionResult:
        if not frames:
            return PerceptionResult(seat_id=seat_id, t_start=t_start, t_end=t_end, head_visible=False)

        if self.cfg.dry_run or self.pose_model is None:
            return self._mock_process(frames, seat_id, t_start, t_end, seat_cfg)

        return self._real_process(frames, seat_id, t_start, t_end, seat_cfg)

    def _mock_process(
        self,
        frames: List[np.ndarray],
        seat_id: str,
        t_start: float,
        t_end: float,
        seat_cfg: Optional[SeatConfig],
    ) -> PerceptionResult:
        # Deterministic synthetic behaviour for tests
        # Rotate head slightly based on seat_id and time
        salt = sum(ord(c) for c in seat_id)
        yaw = 10.0 * math.sin(t_start * 0.5 + salt)
        pitch = 5.0 * math.cos(t_start * 0.3 + salt)

        # Desk line proxy
        h, w = frames[0].shape[:2]
        desk_y = int(h * 0.6)
        wrist_l = (int(w * 0.4), desk_y - 10)
        wrist_r = (int(w * 0.6), desk_y - 10)

        # Fake detections (mostly empty, occasional book or allowed item)
        detected = []
        if (int(t_start) + salt) % 15 == 0:
            detected.append({"label": "cell phone", "confidence": 0.65, "bbox": (10, 10, 50, 70)})

        return PerceptionResult(
            seat_id=seat_id,
            t_start=t_start,
            t_end=t_end,
            yaw=yaw,
            pitch=pitch,
            head_visible=True,
            face_count=1,
            wrist_left=wrist_l,
            wrist_right=wrist_r,
            hands_below_desk=False,
            detected_objects=detected,
            keypoints=np.zeros((17, 3), dtype=np.float32),
        )

    def _real_process(
        self,
        frames: List[np.ndarray],
        seat_id: str,
        t_start: float,
        t_end: float,
        seat_cfg: Optional[SeatConfig],
    ) -> PerceptionResult:
        # Take representative frame (middle frame)
        rep_frame = frames[len(frames) // 2]
        h, w = rep_frame.shape[:2]

        offset_x, offset_y = 0, 0
        target_frame = rep_frame
        desk_y = int(h * 0.7)  # default desk boundary inside ROI

        # Crop to seat ROI if seat configuration provided
        if seat_cfg is not None:
            x1 = max(0, seat_cfg.cx - seat_cfg.w)
            y1 = max(0, seat_cfg.cy - seat_cfg.h)
            x2 = min(w, seat_cfg.cx + seat_cfg.w)
            y2 = min(h, seat_cfg.cy + seat_cfg.h)
            if x2 > x1 and y2 > y1:
                target_frame = rep_frame[y1:y2, x1:x2]
                offset_x, offset_y = x1, y1
                desk_y = int((y2 - y1) * 0.7)

        # 1. Pose estimation on seat ROI
        pose_res = self.pose_model(target_frame, verbose=False, conf=self.cfg.yolo_conf_threshold)
        kpts = None
        face_count = 0
        head_visible = False
        yaw = None
        pitch = None
        wrist_l = None
        wrist_r = None
        hands_below_desk = False

        if pose_res and len(pose_res[0]) > 0:
            boxes = pose_res[0].boxes
            face_count = len(boxes)
            # Pick largest detected person
            best_idx = 0
            if len(boxes) > 1:
                areas = [(b.xyxy[0][2] - b.xyxy[0][0]) * (b.xyxy[0][3] - b.xyxy[0][1]) for b in boxes]
                best_idx = int(np.argmax(areas))

            if pose_res[0].keypoints is not None and len(pose_res[0].keypoints.data) > best_idx:
                raw_kp = pose_res[0].keypoints.data[best_idx].cpu().numpy()
                kpts = raw_kp.copy()
                head_visible = True
                yaw = compute_head_yaw_class(raw_kp)

                # Wrist positions mapped to frame coordinates
                if len(raw_kp) > KP_LEFT_WRIST and raw_kp[KP_LEFT_WRIST][2] > 0.3:
                    wrist_l = (float(raw_kp[KP_LEFT_WRIST][0]) + offset_x, float(raw_kp[KP_LEFT_WRIST][1]) + offset_y)
                if len(raw_kp) > KP_RIGHT_WRIST and raw_kp[KP_RIGHT_WRIST][2] > 0.3:
                    wrist_r = (float(raw_kp[KP_RIGHT_WRIST][0]) + offset_x, float(raw_kp[KP_RIGHT_WRIST][1]) + offset_y)

                # Check hands below desk line (in crop coords)
                if len(raw_kp) > KP_LEFT_WRIST and len(raw_kp) > KP_RIGHT_WRIST:
                    if raw_kp[KP_LEFT_WRIST][1] > desk_y and raw_kp[KP_RIGHT_WRIST][1] > desk_y:
                        hands_below_desk = True

        # 2. Object detection on seat ROI
        detected_objects = []
        det_res = self.det_model(target_frame, verbose=False, conf=self.cfg.yolo_conf_threshold)
        if det_res and len(det_res[0]) > 0:
            names = det_res[0].names
            for box in det_res[0].boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                label = names.get(cls_id, str(cls_id))
                xyxy = [
                    float(box.xyxy[0][0]) + offset_x,
                    float(box.xyxy[0][1]) + offset_y,
                    float(box.xyxy[0][2]) + offset_x,
                    float(box.xyxy[0][3]) + offset_y,
                ]

                # Target classes for invigilation: cell phone, book
                if label in ["cell phone", "book"] or label in self.cfg.allowed_items:
                    detected_objects.append({
                        "label": label,
                        "confidence": conf,
                        "bbox": tuple(xyxy),
                    })

        return PerceptionResult(
            seat_id=seat_id,
            t_start=t_start,
            t_end=t_end,
            yaw=yaw,
            pitch=pitch,
            head_visible=head_visible,
            face_count=face_count,
            wrist_left=wrist_l,
            wrist_right=wrist_r,
            hands_below_desk=hands_below_desk,
            detected_objects=detected_objects,
            keypoints=kpts,
        )
