"""
app.py  –  Streamlit Dashboard for In-Classroom Exam Invigilation
==================================================================
Features:
  - Video Input:
      * Choose from real classroom cheating dataset videos (.MOV / .mp4)
      * Drag-and-drop file uploader for any custom exam video
      * Live webcam / RTSP stream or custom path
  - Real AI Perception:
      * YOLOv8-pose keypoint estimation (Head yaw proxy, wrists)
      * YOLOv8 object detection (cell phones, notes, books)
      * Auto-seat detection / calibration from video
  - Live Classroom Video Display with seat bounding boxes colored by threat level:
      * Green: Info (Score < 5)
      * Yellow: Watch (Score >= 5)
      * Red: Alert (Score >= 8)
  - Alert & Event Feed with Evidence Snapshot Viewer (backed by SQLite)
  - Interactive Invigilator Chat Assistant
"""
import glob
import json
import logging
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import streamlit as st

from src.agent import QueryAgent
from src.config import Config, SeatConfig
from src.gate import MotionGate
from src.memory import EventMemory
from src.perception_class import PerceptionClassroom
from src.reader import Segment
from src.rules import (
    RuleEngine,
    R1HeadTurned,
    R2NeighbourGlance,
    R3HiddenHands,
    R4Phone,
    R5UnauthorisedItem,
    R6ItemPassing,
    R7Talking,
    R8OutOfSeat,
)
from src.scorer import Scorer, ThreatLevel, SuspiciousEvent

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("InvigilationApp")

# Set Streamlit page configuration
st.set_page_config(
    page_title="Exam Invigilation Assistant",
    layout="wide",
    page_icon="🎓",
    initial_sidebar_state="expanded",
)

# Color palette for threat levels (BGR for OpenCV, Hex for UI)
COLOR_MAP = {
    ThreatLevel.INFO: (60, 180, 75),     # Green
    ThreatLevel.WATCH: (0, 215, 255),    # Yellow
    ThreatLevel.ALERT: (30, 30, 225),    # Red
}
HEX_COLOR_MAP = {
    ThreatLevel.INFO: "#2ECC71",
    ThreatLevel.WATCH: "#F1C40F",
    ThreatLevel.ALERT: "#E74C3C",
}


@st.cache_resource
def load_models():
    """Cache YOLOv8 models in memory to avoid repeated loads."""
    from ultralytics import YOLO
    log.info("Loading YOLOv8 models into memory...")
    pose_m = YOLO("yolov8n-pose.pt")
    det_m = YOLO("yolov8n.pt")
    return pose_m, det_m


def auto_detect_seats(first_frame: np.ndarray, target_width: int = 640) -> List[SeatConfig]:
    """
    Run YOLO person detection on the first frame of a classroom video
    to automatically locate student seats.
    """
    from ultralytics import YOLO
    pose_m, det_m = load_models()

    h, w = first_frame.shape[:2]
    scale = target_width / max(w, 1)
    res_frame = cv2.resize(first_frame, (target_width, max(1, int(h * scale))))
    fh, fw = res_frame.shape[:2]

    res = det_m(res_frame, verbose=False, conf=0.35)
    person_boxes = []
    if res and len(res[0]) > 0:
        for b in res[0].boxes:
            if int(b.cls[0].item()) == 0:  # person
                xyxy = b.xyxy[0].tolist()
                bw = xyxy[2] - xyxy[0]
                bh = xyxy[3] - xyxy[1]
                # Filter out tiny noise boxes
                if bw > 30 and bh > 40:
                    person_boxes.append(xyxy)

    # Sort persons left-to-right
    person_boxes.sort(key=lambda b: (b[0] + b[2]) / 2.0)

    if not person_boxes:
        # Fallback to standard 3-seat grid if no person is detected
        return [
            SeatConfig(seat_id="S1", cx=int(fw * 0.25), cy=int(fh * 0.5), w=80, h=110, row=0, col=0),
            SeatConfig(seat_id="S2", cx=int(fw * 0.75), cy=int(fh * 0.5), w=80, h=110, row=0, col=1),
        ]

    seats = []
    for i, b in enumerate(person_boxes):
        cx = int((b[0] + b[2]) / 2.0)
        cy = int((b[1] + b[3]) / 2.0)
        # Pad slightly to include desk area and head motion
        w_half = max(70, int((b[2] - b[0]) * 0.65))
        h_half = max(90, int((b[3] - b[1]) * 0.65))
        seats.append(
            SeatConfig(
                seat_id=f"S{i + 1}",
                cx=cx,
                cy=cy,
                w=w_half,
                h=h_half,
                row=0,
                col=i,
                permitted=False,
            )
        )
    return seats


def find_sample_videos() -> List[str]:
    """Find sample cheating / classroom videos in datasets directory."""
    candidates = []
    patterns = [
        "../datasets/**/*.MOV",
        "../datasets/**/*.mp4",
        "datasets/**/*.MOV",
        "datasets/**/*.mp4",
        "clips/*.mp4",
    ]
    for pat in patterns:
        for p in glob.glob(pat, recursive=True):
            p_abs = os.path.abspath(p)
            if p_abs not in candidates and os.path.isfile(p_abs):
                candidates.append(p_abs)
    return sorted(candidates)


def get_webcam_cap(camera_idx: int = 0) -> Optional[cv2.VideoCapture]:
    """Retrieve or initialize persistent cv2.VideoCapture for live webcam streaming."""
    cap = st.session_state.get("webcam_cap")
    if cap is not None and cap.isOpened():
        return cap
    try:
        cap = cv2.VideoCapture(camera_idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            st.session_state["webcam_cap"] = cap
            return cap
    except Exception as e:
        log.error("Failed to open webcam: %s", e)
    return None


def release_webcam_cap():
    """Release persistent webcam handle cleanly."""
    cap = st.session_state.get("webcam_cap")
    if cap is not None:
        try:
            cap.release()
        except Exception:
            pass
        st.session_state["webcam_cap"] = None


def read_segment_at_time(
    video_source: str,
    start_t: float,
    duration: float = 1.0,
    target_width: int = 640,
    dry_run: bool = False,
) -> Tuple[Optional[Segment], float]:
    """
    Read a 1-second segment of frames from video source at start_t.
    Supports recorded video files, RTSP streams, and live webcams.
    Returns (Segment, total_duration_seconds).
    """
    if dry_run:
        from src.reader import _synthetic_frame
        fps = 25.0
        n_frames = max(1, int(round(fps * duration)))
        h = int(target_width * 9 / 16)
        frames = [_synthetic_frame(target_width, h, start_t + i / fps) for i in range(n_frames)]
        seg = Segment(frames, start_t, fps, target_width, h, int(start_t // duration))
        return seg, 120.0

    try:
        src = int(video_source)
        is_cam = True
    except (ValueError, TypeError):
        src = video_source
        is_cam = False

    if is_cam:
        cap = get_webcam_cap(src)
        if cap is None or not cap.isOpened():
            return None, 0.0
        fps = 20.0
        total_duration = 7200.0  # continuous live session
        frames = []
        # For live webcam, capture just 2 fresh frames for instant real-time response (< 0.1s)
        n_frames = 2
        for _ in range(n_frames):
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            h, w = frame.shape[:2]
            if w != target_width:
                scale = target_width / w
                frame = cv2.resize(frame, (target_width, max(1, int(h * scale))), interpolation=cv2.INTER_LINEAR)
            frames.append(frame)
        if not frames:
            return None, total_duration
        seg = Segment(
            frames=frames,
            t_start=start_t,
            fps=fps,
            width=frames[0].shape[1],
            height=frames[0].shape[0],
            segment_idx=int(start_t // duration),
        )
        return seg, total_duration

    # Recorded file path
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        return None, 0.0

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    total_duration = total_frames / max(fps, 1.0) if total_frames > 0 else 60.0

    start_frame = int(round(start_t * fps))
    if total_frames > 0 and start_frame >= total_frames:
        cap.release()
        return None, total_duration

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frames = []
    n_frames = max(1, int(round(fps * duration)))
    for _ in range(n_frames):
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        h, w = frame.shape[:2]
        if w != target_width:
            scale = target_width / w
            frame = cv2.resize(frame, (target_width, max(1, int(h * scale))), interpolation=cv2.INTER_LINEAR)
        frames.append(frame)
    cap.release()

    if not frames:
        return None, total_duration

    seg = Segment(
        frames=frames,
        t_start=start_t,
        fps=fps,
        width=frames[0].shape[1],
        height=frames[0].shape[0],
        segment_idx=int(start_t // duration),
    )
    return seg, total_duration


def draw_seat_overlays(
    frame: np.ndarray,
    seats: List[SeatConfig],
    scorer: Scorer,
    current_t: float,
    perception_results: Optional[dict] = None,
    active_events: Optional[List[SuspiciousEvent]] = None,
) -> np.ndarray:
    """Draw bounding boxes, threat badges, and detected annotations on the video."""
    img = frame.copy()
    h, w = img.shape[:2]

    # Map of seat_id -> active event
    seat_event_map = {}
    if active_events:
        for ev in active_events:
            seat_event_map[ev.seat_id] = ev

    for seat in seats:
        level = scorer.get_level(seat.seat_id, current_t)
        score = scorer.get_score(seat.seat_id, current_t)

        has_event = seat.seat_id in seat_event_map
        if level == ThreatLevel.ALERT or has_event:
            color = (30, 30, 225)  # Bright Red
            thickness = 3
            ev_name = f" - [{seat_event_map[seat.seat_id].rule_id}]" if has_event else ""
            badge_text = f"Seat {seat.seat_id} | ALERT ({score:.1f}){ev_name}"
        elif level == ThreatLevel.WATCH:
            color = (0, 215, 255)  # Yellow
            thickness = 2
            badge_text = f"Seat {seat.seat_id} | WATCH ({score:.1f})"
        else:
            color = (60, 180, 75)  # Green
            thickness = 2
            badge_text = f"Seat {seat.seat_id} | OK ({score:.1f})"

        x1 = max(0, seat.cx - seat.w)
        y1 = max(0, seat.cy - seat.h)
        x2 = min(w, seat.cx + seat.w)
        y2 = min(h, seat.cy + seat.h)

        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

        if seat.permitted:
            badge_text += " [PERMITTED]"

        # Draw header background bar for readability
        cv2.rectangle(img, (x1, max(0, y1 - 24)), (min(w, x1 + 240), y1), color, -1)
        cv2.putText(
            img,
            badge_text,
            (x1 + 4, max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # Draw perception annotations (Yaw, wrists, detected objects)
        if perception_results and seat.seat_id in perception_results:
            p = perception_results[seat.seat_id]
            ann_lines = []
            if p.yaw is not None:
                yaw_color = (0, 0, 255) if abs(p.yaw) > 25.0 else (255, 255, 255)
                ann_lines.append((f"Yaw: {p.yaw:+.0f}°", yaw_color))
            if p.hands_below_desk:
                ann_lines.append(("⚠️ Hands below desk", (0, 140, 255)))

            # Objects detected
            for obj in p.detected_objects:
                lbl = obj["label"]
                conf = obj["confidence"]
                obj_box = [int(v) for v in obj["bbox"]]
                # Highlight unauthorized objects in red
                is_alert_obj = lbl in ["cell phone", "book"]
                box_c = (0, 0, 255) if is_alert_obj else (0, 255, 255)
                cv2.rectangle(img, (obj_box[0], obj_box[1]), (obj_box[2], obj_box[3]), box_c, 2)
                cv2.putText(
                    img,
                    f"ALERT: {lbl} ({conf:.2f})" if is_alert_obj else f"{lbl} ({conf:.2f})",
                    (obj_box[0], max(15, obj_box[1] - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    box_c,
                    2,
                    cv2.LINE_AA,
                )
                ann_lines.append((f"[{lbl.upper()} {conf:.2f}]", box_c))

            for idx, (line, txt_col) in enumerate(ann_lines):
                cv2.putText(
                    img,
                    line,
                    (x1 + 6, min(y2 - 6, y1 + 20 + idx * 18)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    txt_col,
                    1,
                    cv2.LINE_AA,
                )

            # Draw wrists if available
            if p.wrist_left:
                cv2.circle(img, (int(p.wrist_left[0]), int(p.wrist_left[1])), 5, (0, 255, 255), -1)
            if p.wrist_right:
                cv2.circle(img, (int(p.wrist_right[0]), int(p.wrist_right[1])), 5, (0, 255, 255), -1)

    return img


def init_session_state():
    """Initialize persistent Streamlit session states."""
    if "cfg" not in st.session_state:
        cfg = Config(dry_run=False)
        st.session_state["cfg"] = cfg

    if "memory" not in st.session_state:
        st.session_state["memory"] = EventMemory()

    if "scorer" not in st.session_state:
        scorer = Scorer()
        scorer.alert_on_any_event = True
        st.session_state["scorer"] = scorer

    if "rule_engine" not in st.session_state:
        engine = RuleEngine(st.session_state["cfg"])
        # Configure tuned rules for short video and real classroom monitoring
        engine.rules = [
            R1HeadTurned(duration_s=2.0, weight=2),
            R2NeighbourGlance(glance_s=1.5, window_s=120.0, count_thresh=2, weight=3),
            R3HiddenHands(duration_s=2.5, pitch_down_thresh=15.0, weight=3),
            R4Phone(conf_thresh=0.35, confirm_count=1, window_size=3, weight=5),
            R5UnauthorisedItem(allowed_items=st.session_state["cfg"].allowed_items, conf_thresh=0.35, weight=4),
            R6ItemPassing(dist_px=220.0, duration_s=1.0, weight=5),
            R7Talking(duration_s=2.0, oscillation_thresh=2, weight=3),
            R8OutOfSeat(duration_s=4.0, weight=3),
        ]
        st.session_state["rule_engine"] = engine

    if "perception" not in st.session_state:
        perc = PerceptionClassroom(st.session_state["cfg"])
        try:
            pose_m, det_m = load_models()
            perc.pose_model = pose_m
            perc.det_model = det_m
        except Exception as e:
            log.warning("Could not pre-load YOLO models: %s", e)
        st.session_state["perception"] = perc

    if "sim_time" not in st.session_state:
        st.session_state["sim_time"] = 0.0

    if "total_duration" not in st.session_state:
        st.session_state["total_duration"] = 120.0

    if "current_annotated_frame" not in st.session_state:
        st.session_state["current_annotated_frame"] = None

    if "last_perception_results" not in st.session_state:
        st.session_state["last_perception_results"] = {}

    if "latest_events" not in st.session_state:
        st.session_state["latest_events"] = []

    if "auto_play" not in st.session_state:
        st.session_state["auto_play"] = False

    if "webcam_cap" not in st.session_state:
        st.session_state["webcam_cap"] = None

    if "live_webcam_running" not in st.session_state:
        st.session_state["live_webcam_running"] = False

    if "messages" not in st.session_state:
        st.session_state["messages"] = [
            {
                "role": "assistant",
                "content": (
                    "👋 Hello, Invigilator! I'm your AI exam assistant.\n\n"
                    "After running the video analysis, ask me anything:\n"
                    "- *\"What did the student at Seat 1 do?\"*\n"
                    "- *\"Were any phones detected?\"*\n"
                    "- *\"Who had the most suspicious behaviour?\"*\n"
                    "- *\"Give me a summary of the exam room.\"*\n\n"
                
                ),
            }
        ]


def safe_update_agent_context(
    agent_inst: QueryAgent,
    video_name: str,
    seats: List[SeatConfig],
    sim_time: float,
    perception_results: dict,
) -> None:
    """Safely update context attributes on QueryAgent across module reload states."""
    if hasattr(agent_inst, "update_context"):
        agent_inst.update_context(
            video_name=video_name,
            seats=seats,
            sim_time=sim_time,
            perception_results=perception_results,
        )
    else:
        agent_inst.video_name = video_name
        agent_inst.active_seats = seats
        agent_inst.sim_time = sim_time
        agent_inst.perception_results = perception_results


def main():
    init_session_state()

    cfg: Config = st.session_state["cfg"]
    memory: EventMemory = st.session_state["memory"]
    scorer: Scorer = st.session_state["scorer"]
    rule_engine: RuleEngine = st.session_state["rule_engine"]
    perception: PerceptionClassroom = st.session_state["perception"]

    agent = QueryAgent(memory=memory, scorer=scorer, cfg=cfg, perception=perception)

    # ── Sidebar: Video & Controls ──────────────────────────────────────────
    st.sidebar.title("🛠️ Classroom Invigilator Controls")

    # Mode selection
    use_dry_run = st.sidebar.checkbox(
        "Dry-Run Mode (Synthetic Frames)",
        value=False,
        help="Check this only if you want synthetic noise frames without real video or AI inference.",
    )
    cfg.dry_run = use_dry_run

    st.sidebar.markdown("---")
    st.sidebar.subheader("📹 Classroom Video Source")

    video_input_type = st.sidebar.radio(
        "Select Input Type:",
        ["Live Webcam", "Sample Dataset Video", "Upload Video File", "Custom Video / RTSP Path"],
        index=0,
    )

    sample_videos = find_sample_videos()
    chosen_video_path = None

    if video_input_type == "Live Webcam":
        cam_idx = st.sidebar.number_input("Webcam Device Index:", min_value=0, max_value=4, value=0, step=1)
        chosen_video_path = str(cam_idx)
        st.sidebar.caption(f"🟢 Connected to Camera Device `{cam_idx}`.")

    elif video_input_type == "Sample Dataset Video":
        if sample_videos:
            display_names = {os.path.basename(v): v for v in sample_videos}
            selected_name = st.sidebar.selectbox("Choose Sample Video:", list(display_names.keys()), index=0)
            chosen_video_path = display_names[selected_name]
            st.sidebar.caption(f"Path: `{os.path.basename(chosen_video_path)}`")
        else:
            st.sidebar.warning("No sample videos found in datasets folder.")
            chosen_video_path = "0"

    elif video_input_type == "Upload Video File":
        uploaded_file = st.sidebar.file_uploader(
            "Upload Classroom Video",
            type=["mp4", "mov", "avi", "mkv", "webm"],
            help="Upload an exam classroom video file to analyze.",
        )
        if uploaded_file is not None:
            temp_dir = tempfile.gettempdir()
            save_path = os.path.join(temp_dir, f"uploaded_{uploaded_file.name}")
            with open(save_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            chosen_video_path = save_path
            st.sidebar.success(f"Loaded: `{uploaded_file.name}`")
        else:
            st.sidebar.info("Upload a video file to begin analysis.")
            chosen_video_path = None

    else:
        chosen_video_path = st.sidebar.text_input("Camera Index / Video Path", value="0")

    # Detect video source changes and reset if source changed
    if chosen_video_path and chosen_video_path != cfg.source:
        release_webcam_cap()
        cfg.source = chosen_video_path
        st.session_state["sim_time"] = 0.0
        st.session_state["current_annotated_frame"] = None
        st.session_state["last_perception_results"] = {}
        st.session_state["latest_events"] = []
        st.session_state["live_webcam_running"] = False
        st.session_state["messages"] = []

        # Reset memory & scorer so past video events do not bleed into the new session
        memory.clear_session()
        scorer.seats.clear()

        # Re-initialize rule engine
        eng = RuleEngine(cfg)
        eng.rules = [
            R1HeadTurned(duration_s=2.0, weight=2),
            R2NeighbourGlance(glance_s=1.5, window_s=120.0, count_thresh=2, weight=3),
            R3HiddenHands(duration_s=2.5, pitch_down_thresh=15.0, weight=3),
            R4Phone(conf_thresh=0.35, confirm_count=1, window_size=3, weight=5),
            R5UnauthorisedItem(allowed_items=cfg.allowed_items, conf_thresh=0.35, weight=4),
            R6ItemPassing(dist_px=220.0, duration_s=1.0, weight=5),
            R7Talking(duration_s=2.0, oscillation_thresh=2, weight=3),
            R8OutOfSeat(duration_s=4.0, weight=3),
        ]
        st.session_state["rule_engine"] = eng

        if video_input_type == "Live Webcam":
            # Default candidate seat for webcam
            cfg.seats = [SeatConfig(seat_id="S1", cx=320, cy=240, w=220, h=240, row=0, col=0)]
        elif not cfg.dry_run and os.path.isfile(chosen_video_path):
            cap = cv2.VideoCapture(chosen_video_path)
            ok, f0 = cap.read()
            cap.release()
            if ok:
                cfg.seats = auto_detect_seats(f0, cfg.target_width)

    # Seat Setup / Auto-calibration
    st.sidebar.markdown("---")
    st.sidebar.subheader("🪑 Candidate Seats")

    col_btn1, col_btn2 = st.sidebar.columns(2)
    with col_btn1:
        if st.button("🎯 Auto-Detect Seats", help="Scan live webcam or video to detect candidate desk positions"):
            if video_input_type == "Live Webcam":
                cam_cap = get_webcam_cap(int(chosen_video_path))
                if cam_cap is not None:
                    ok, f0 = cam_cap.read()
                    if ok:
                        cfg.seats = auto_detect_seats(f0, cfg.target_width)
                        st.sidebar.success(f"Calibrated {len(cfg.seats)} candidate seat(s)!")
                        st.rerun()
            elif cfg.source and os.path.isfile(str(cfg.source)):
                cap = cv2.VideoCapture(str(cfg.source))
                ok, f0 = cap.read()
                cap.release()
                if ok:
                    cfg.seats = auto_detect_seats(f0, cfg.target_width)
                    st.sidebar.success(f"Detected {len(cfg.seats)} student seats!")
                    st.rerun()

    with col_btn2:
        if st.button("🔄 Reset Seats"):
            if video_input_type == "Live Webcam":
                cfg.seats = [SeatConfig(seat_id="S1", cx=320, cy=240, w=220, h=240, row=0, col=0)]
                st.sidebar.info("Reset to candidate Seat S1")
            elif os.path.exists("seats.json"):
                with open("seats.json") as f:
                    cfg.seats = [SeatConfig(**s) for s in json.load(f)]
                st.sidebar.info("Reset to seats.json")
            st.rerun()

    # Dynamic Seat Absence Permissions (Only shown once seats are identified from video, scaling for N students)
    if cfg.seats:
        with st.sidebar.expander(f"🪑 Candidate Seat Permissions ({len(cfg.seats)} Identified)", expanded=False):
            st.caption(f"Configured for {len(cfg.seats)} candidate seat(s) from footage.")
            permitted_ids = st.multiselect(
                "Permit Absence for Seats:",
                options=[s.seat_id for s in cfg.seats],
                default=[s.seat_id for s in cfg.seats if s.permitted],
                help="Students selected here will not trigger R8 Out of Seat alarms.",
                key="seat_permission_multiselect",
            )
            for s in cfg.seats:
                s.permitted = (s.seat_id in permitted_ids)

    # Rule calibration sliders & Alert settings
    st.sidebar.markdown("---")
    st.sidebar.subheader("🚨 Alert & Sensitivity Settings")
    instant_alert = st.sidebar.toggle(
        "Immediate Alert on Any Rule Violation",
        value=True,
        help="When enabled, any confirmed rule violation immediately raises a high-priority ALERT.",
    )
    scorer.alert_on_any_event = instant_alert

    phone_conf = st.sidebar.slider("Phone Detection Sensitivity", 0.20, 0.80, 0.35, step=0.05)
    reach_dist = st.sidebar.slider("Item Passing Reach Distance (px)", 100, 350, 220, step=10)
    yaw_thresh = st.sidebar.slider("Head Yaw Threshold (°)", 15.0, 50.0, 25.0, step=1.0)
    cfg.phone_conf_threshold = phone_conf

    # Dynamically update active rule parameters
    for r in rule_engine.rules:
        if r.rule_id == "R4":
            r.conf_thresh = phone_conf
        elif r.rule_id == "R6":
            r.dist_px = float(reach_dist)

    is_webcam_mode = (video_input_type == "Live Webcam")

    # ── Main Header ────────────────────────────────────────────────────────
    if is_webcam_mode:
        st.title("🎥 Live Candidate Webcam Invigilation Assistant")
        st.caption("AI-Powered Real-Time Behavioral Screening • Live Pose & Object Detection • Instant Alerts & Evidence Logging")
    else:
        st.title("🎓 Offline Classroom Exam Invigilation Assistant")
        st.caption("AI-Powered Real-Time Suspicious Behavioral Screening • YOLOv8-Pose & Object Detection • Evidence Logging")

    # Processing function for one segment
    def step_analysis(forward_seconds: float = 1.0):
        t_now = st.session_state["sim_time"]
        seg, total_dur = read_segment_at_time(
            video_source=str(cfg.source),
            start_t=t_now,
            duration=cfg.segment_seconds,
            target_width=cfg.target_width,
            dry_run=cfg.dry_run,
        )
        st.session_state["total_duration"] = total_dur

        if seg is None or len(seg.frames) == 0:
            st.session_state["auto_play"] = False
            st.session_state["live_webcam_running"] = False
            st.warning("Video stream ended or webcam unavailable.")
            return

        # Advance sim_time
        st.session_state["sim_time"] += cfg.segment_seconds
        current_t = st.session_state["sim_time"]

        # Run Motion Gate
        gate = MotionGate(cfg, cfg.seats)
        gate_decisions = gate.evaluate(seg)

        # Run Heavy Perception (YOLO pose + object)
        seat_results = {}
        for seat in cfg.seats:
            if gate_decisions.get(seat.seat_id, True):
                res = perception.process_seat(seg.frames, seat.seat_id, seg.t_start, seg.t_end, seat)
                seat_results[seat.seat_id] = res

        st.session_state["last_perception_results"] = seat_results

        # Evaluate RuleEngine (R1–R8)
        events = rule_engine.evaluate_all(seat_results, cfg.seats, current_t)
        new_alerts = []
        for ev in events:
            if scorer.can_trigger(ev.seat_id, ev.rule_id, current_t):
                scorer.record_event(ev)
                rep_frame = seg.middle_frame.copy()
                memory.insert_event(ev, representative_frame=rep_frame, clip_frames=seg.frames)
                new_alerts.append(ev)

        st.session_state["latest_events"] = new_alerts

        # Draw overlays
        annotated = draw_seat_overlays(
            seg.middle_frame,
            cfg.seats,
            scorer,
            current_t,
            perception_results=seat_results,
            active_events=new_alerts,
        )
        st.session_state["current_annotated_frame"] = annotated

    now_t = st.session_state["sim_time"]
    tot_dur = max(1.0, st.session_state["total_duration"])

    # ── Control Bar (Webcam Mode vs Recorded File Mode) ────────────────────
    if is_webcam_mode:
        st.markdown("### 🔴 Live Webcam Monitoring Controls")
        c_dur, c_start, c_step, c_reset, c_report = st.columns([1.8, 1.8, 1.2, 1.2, 2.3])
        with c_dur:
            stream_duration = st.selectbox(
                "Monitoring Duration:",
                [10, 30, 60, 90, 120, 150, 180],
                index=6,
                format_func=lambda s: f"{s}s ({s // 60}m {s % 60:02d}s)" if s >= 60 else f"{s} seconds",
                help="Monitoring duration extended up to 180 seconds (3 minutes) distributed across intervals.",
            )
        with c_start:
            start_stream = st.button("🔴 Start Live Stream", type="primary", use_container_width=True)
        with c_step:
            step_click = st.button("📸 Step 1s", use_container_width=True)
        with c_reset:
            if st.button("⏹️ Reset Session", use_container_width=True):
                release_webcam_cap()
                memory.clear_session()
                scorer.seats.clear()
                st.session_state["sim_time"] = 0.0
                st.session_state["current_annotated_frame"] = None
                st.session_state["last_perception_results"] = {}
                st.session_state["latest_events"] = []
                st.session_state["messages"] = []
                st.rerun()
        with c_report:
            if st.button("📄 Generate Live Report", use_container_width=True):
                safe_update_agent_context(
                    agent,
                    video_name="Live Candidate Webcam",
                    seats=cfg.seats,
                    sim_time=st.session_state["sim_time"],
                    perception_results=st.session_state.get("last_perception_results", {}),
                )
                report = agent.generate_exam_report()
                st.session_state["messages"].append({"role": "assistant", "content": report})
                st.rerun()

    else:
        st.markdown("### ⏯️ Video Analysis Controls")
        c_play, c_step, c_step5, c_reset, c_metric1, c_metric2 = st.columns([1.5, 1.2, 1.2, 1.2, 2, 2])

        with c_play:
            auto_play = st.toggle("🔁 Auto-Play Stream", value=st.session_state["auto_play"])
            st.session_state["auto_play"] = auto_play

        with c_step:
            if st.button("▶️ Step +1s"):
                step_analysis(1.0)

        with c_step5:
            if st.button("⏩ Skip +5s"):
                for _ in range(5):
                    step_analysis(1.0)

        with c_reset:
            if st.button("⏹️ Reset"):
                st.session_state["sim_time"] = 0.0
                st.session_state["current_annotated_frame"] = None
                st.session_state["last_perception_results"] = {}
                st.session_state["auto_play"] = False
                st.rerun()

        with c_metric1:
            st.metric("Video Time", f"{now_t:.1f}s / {tot_dur:.1f}s")
        with c_metric2:
            max_level = ThreatLevel.INFO
            for s in cfg.seats:
                lvl = scorer.get_level(s.seat_id, now_t)
                if lvl == ThreatLevel.ALERT:
                    max_level = ThreatLevel.ALERT
                    break
                elif lvl == ThreatLevel.WATCH:
                    max_level = ThreatLevel.WATCH
            st.metric("Room Threat Status", max_level.value)

        # Progress bar
        prog = min(1.0, max(0.0, now_t / tot_dur))
        st.progress(prog)

    # ── Active Alert Banner ────────────────────────────────────────────────
    latest_alerts = st.session_state.get("latest_events", [])
    if latest_alerts:
        for ev in latest_alerts:
            st.error(
                f"🚨 **ACTIVE EXAM ALERT: RULE VIOLATION TRIGGERED!**\n\n"
                f"• **Seat:** `{ev.seat_id}`\n"
                f"• **Rule Broken:** `[{ev.rule_id}] {ev.rule_name}` (Weight: {ev.weight})\n"
                f"• **Time:** `{ev.t_start:.1f}s – {ev.t_end:.1f}s`\n"
                f"• **Violation Details:** {ev.details}\n"
                f"• **Confidence:** `{ev.confidence:.2f}`\n\n"
                f"📸 *Evidence snapshot and clip archived to SQLite database.*",
                icon="🚨",
            )
    else:
        # Check if any seat is currently on ALERT status
        alert_seats = [s.seat_id for s in cfg.seats if scorer.get_level(s.seat_id, now_t) == ThreatLevel.ALERT]
        if alert_seats:
            st.error(f"🚨 **ACTIVE EXAM ALERT:** Seat(s) **{', '.join(alert_seats)}** are under active Alert status for suspicious rule violations!", icon="⚠️")

    # Streaming Loop Execution for Recorded Video
    if not is_webcam_mode and st.session_state.get("auto_play", False):
        if now_t < tot_dur:
            step_analysis(1.0)
            time.sleep(0.05)
            st.rerun()
        else:
            st.session_state["auto_play"] = False

    # If no frame yet, do initial step (for recorded files only)
    if not is_webcam_mode and st.session_state["current_annotated_frame"] is None and cfg.source:
        step_analysis(1.0)

    # ── Columns: Video + Live Feed ─────────────────────────────────────────
    col_video, col_feed = st.columns([3, 2])

    with col_video:
        if is_webcam_mode:
            st.subheader("📹 Live Webcam Stream & AI Detections")
            stream_box = st.empty()
            stat_bar = st.empty()

            if start_stream:
                # Clear session state for clean live webcam monitoring session!
                release_webcam_cap()
                memory.clear_session()
                scorer.seats.clear()
                st.session_state["sim_time"] = 0.0
                st.session_state["latest_events"] = []
                st.session_state["current_annotated_frame"] = None

                stat_bar.info(f"🔴 Starting live behavioral monitoring ({stream_duration}s / {stream_duration // 60}m {stream_duration % 60:02d}s session)... Move, glance, or test behavior.")
                prog_bar = st.progress(0.0)
                for sec in range(int(stream_duration)):
                    step_analysis(1.0)
                    now_t = st.session_state["sim_time"]
                    if st.session_state["current_annotated_frame"] is not None:
                        ann_rgb = cv2.cvtColor(st.session_state["current_annotated_frame"], cv2.COLOR_BGR2RGB)
                        stream_box.image(ann_rgb, use_container_width=True)

                    pct = (sec + 1) / int(stream_duration)
                    prog_bar.progress(pct)

                    # Compute highest active threat level across seats
                    max_lvl = ThreatLevel.INFO
                    for s in cfg.seats:
                        lvl = scorer.get_level(s.seat_id, now_t)
                        if lvl == ThreatLevel.ALERT:
                            max_lvl = ThreatLevel.ALERT
                            break
                        elif lvl == ThreatLevel.WATCH:
                            max_lvl = ThreatLevel.WATCH

                    stat_bar.info(
                        f"🔴 **Live Monitoring Active:** `{sec + 1}s / {stream_duration}s` ({int(pct * 100)}%) • "
                        f"**Interval:** Minute {(sec // 60) + 1} (T+{sec % 60:02d}s) • "
                        f"**Room Status:** `{max_lvl.value}`"
                    )
                    time.sleep(0.04)

                prog_bar.empty()
                stat_bar.success(f"✅ Live session complete ({stream_duration}s / {stream_duration // 60}m {stream_duration % 60:02d}s analyzed). Full evidence recorded.")

                # Update agent with live context & generate grounded report
                safe_update_agent_context(
                    agent,
                    video_name="Live Candidate Webcam",
                    seats=cfg.seats,
                    sim_time=st.session_state["sim_time"],
                    perception_results=st.session_state.get("last_perception_results", {}),
                )
                full_rep = agent.generate_exam_report()
                st.session_state["messages"].append({"role": "assistant", "content": full_rep})
                st.rerun()
            elif step_click:
                step_analysis(1.0)
                if st.session_state["current_annotated_frame"] is not None:
                    ann_rgb = cv2.cvtColor(st.session_state["current_annotated_frame"], cv2.COLOR_BGR2RGB)
                    stream_box.image(ann_rgb, use_container_width=True)
            else:
                if st.session_state["current_annotated_frame"] is not None:
                    ann_rgb = cv2.cvtColor(st.session_state["current_annotated_frame"], cv2.COLOR_BGR2RGB)
                    stream_box.image(ann_rgb, use_container_width=True)
                    seat_labels = ", ".join(s.seat_id for s in cfg.seats) if cfg.seats else "S1"
                    st.caption(f"Candidate(s) Monitored: **{seat_labels}** ({len(cfg.seats)} seats) • Elapsed: **{now_t:.1f}s**")
                else:
                    st.info("💡 Click **'🔴 Start Live Stream'** (e.g. 180s) or **'📸 Step 1s'** to monitor your webcam live with AI.")
        else:
            st.subheader("📹 Classroom Video & Analysis")
            tab_video, tab_ai = st.tabs(["🎬 Sample Video Player", "🧠 AI Detection Overlays"])

            with tab_video:
                if chosen_video_path and os.path.isfile(chosen_video_path):
                    try:
                        with open(chosen_video_path, "rb") as vf:
                            vbytes = vf.read()
                        st.video(vbytes, format="video/mp4")
                        st.caption(f"Playing video: `{os.path.basename(chosen_video_path)}` • Total length: {tot_dur:.1f}s")
                    except Exception as e:
                        st.error(f"Could not load video player: {e}")
                else:
                    st.info("No video file loaded. Choose a sample video from the sidebar.")

            with tab_ai:
                if st.session_state["current_annotated_frame"] is not None:
                    annotated_rgb = cv2.cvtColor(st.session_state["current_annotated_frame"], cv2.COLOR_BGR2RGB)
                    st.image(annotated_rgb, use_container_width=True)
                    st.caption(f"Current Video Timestamp: **{now_t:.1f}s / {tot_dur:.1f}s** • Seats Evaluated: {len(cfg.seats)}")
                else:
                    st.info("Click '▶️ Step +1s' or '🚀 Run Full Analysis' to inspect AI detection overlays.")

            # Full Video Analysis Button (for recorded video files)
            if st.button("🚀 Run Full Video Analysis (All Segments)", type="primary"):
                with st.spinner("Analyzing all video segments with YOLOv8 & RuleEngine..."):
                    # ── Clear stale data before fresh analysis ──────────────────
                    memory.clear_session()
                    scorer.seats.clear()
                    st.session_state["sim_time"] = 0.0
                    st.session_state["auto_play"] = False
                    n_segments = max(1, int(tot_dur // cfg.segment_seconds))
                    prog_bar = st.progress(0.0)
                    all_events_found = []
                    for s_i in range(n_segments):
                        step_analysis(1.0)
                        prog_bar.progress(min(1.0, (s_i + 1) / n_segments))
                        for e in st.session_state.get("latest_events", []):
                            all_events_found.append(e)

                    all_recorded = memory.list_events()
                    full_report = agent.generate_exam_report()
                    st.session_state["messages"].append({
                        "role": "assistant",
                        "content": full_report,
                    })
                    if all_recorded:
                        st.error(f"🚨 **ANALYSIS ALERT: {len(all_recorded)} Rule Violations Detected across {len(cfg.seats)} Seats! See detailed report in Chat below.**")
                    else:
                        st.success("Analysis complete: No rule violations detected in this video.")
                    st.rerun()

            # Timestamp scrubber slider
            if tot_dur > 1.0:
                scrub_t = st.slider(
                    "Seek Video Timestamp (seconds)",
                    min_value=0.0,
                    max_value=float(tot_dur),
                    value=float(min(now_t, tot_dur)),
                    step=1.0,
                    help="Move slider to inspect AI detections at a specific second of the video.",
                )
                if scrub_t != now_t and not st.session_state["auto_play"]:
                    st.session_state["sim_time"] = scrub_t
                    step_analysis(1.0)
                    st.rerun()

    with col_feed:
        st.subheader("🚨 Live Event & Threat Feed")

        # Threat status badges
        pills = []
        for s in cfg.seats:
            lvl = scorer.get_level(s.seat_id, now_t)
            score = scorer.get_score(s.seat_id, now_t)
            hex_c = HEX_COLOR_MAP[lvl]
            pills.append(
                f"<span style='background-color:{hex_c}; color:white; padding:5px 12px; margin:2px; "
                f"border-radius:12px; font-weight:bold; display:inline-block;'>{s.seat_id}: {lvl.value} ({score:.1f})</span>"
            )
        st.markdown(" ".join(pills), unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

        # Overview of recorded events & active alerts (no raw expander codes)
        all_recorded = memory.list_events()
        if all_recorded:
            st.metric("Total Events Flagged", len(all_recorded))
            alert_seats = [
                s.seat_id for s in cfg.seats
                if scorer.get_level(s.seat_id, now_t) in (ThreatLevel.WATCH, ThreatLevel.ALERT)
                or any(e["seat"] == s.seat_id for e in all_recorded)
            ]
            if alert_seats:
                st.warning(f"⚠️ Flagged candidates under observation: {', '.join(f'**Seat {sid}**' for sid in set(alert_seats))}")
            st.info("💡 Complete activity timelines, phone detections, and video insights are available in the **AI Assistant** conversation below.")
        else:
            st.info("No suspicious physical events flagged yet. Room is quiet.")

    st.markdown("---")

    # ── Interactive Invigilation Chat Assistant ────────────────────────────
    st.subheader("💬 Ask the Invigilation Assistant")
    st.caption("Ask questions in plain English — the AI will explain candidate activities and video evidence.")

    # Pre-filled quick prompt buttons
    first_seat = cfg.seats[0].seat_id if cfg.seats else "S1"
    col_q1, col_q2, col_q3, col_q4, col_q5 = st.columns(5)
    quick_query = None
    with col_q1:
        if st.button("📋 Full Video Report"):
            quick_query = "Give me the analysis report based on the video footage."
    with col_q2:
        if st.button(f"👤 What is {first_seat} doing?"):
            quick_query = f"What is student at {first_seat} doing right now in the footage?"
    with col_q3:
        if st.button(f"📱 Did {first_seat} use phone?"):
            quick_query = f"Did the student at {first_seat} use a mobile phone?"
    with col_q4:
        if st.button("🪑 How many students?"):
            quick_query = "How many candidate seats and students are in the video?"
    with col_q5:
        if st.button("🚨 Who is on alert?"):
            quick_query = "Who is currently on alert or watch status?"

    # Display chat conversation
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_prompt = st.chat_input("Ask anything, e.g. 'What is Seat S1 doing?' or 'Give me the analysis'")
    prompt_to_send = quick_query or user_prompt

    if prompt_to_send:
        st.session_state["messages"].append({"role": "user", "content": prompt_to_send})
        with st.chat_message("user"):
            st.markdown(prompt_to_send)

        source_label = "Live Candidate Webcam" if is_webcam_mode else (os.path.basename(str(cfg.source)) if cfg.source else "Video Footage")
        safe_update_agent_context(
            agent,
            video_name=source_label,
            seats=cfg.seats,
            sim_time=st.session_state["sim_time"],
            perception_results=st.session_state.get("last_perception_results", {}),
        )

        response = agent.query(prompt_to_send)
        st.session_state["messages"].append({"role": "assistant", "content": response})
        with st.chat_message("assistant"):
            st.markdown(response)


if __name__ == "__main__":
    main()
