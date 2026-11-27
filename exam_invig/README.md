# Exam Invigilation Assistant (Classroom Offline Mode)

A complete, runnable prototype of an **Exam Invigilation Assistant** designed for college project demonstrations and offline classroom examination monitoring.

It analyzes offline classroom video (wide-angle ceiling or front-of-room camera), screens for suspicious physical behaviors, maintains a 10s cooldown and continuous half-life decay, logs evidence to an SQLite database, and provides an interactive invigilator chat interface.

> **Ethical Note & Design Philosophy:**  
> The system **never declares "cheating"**. It strictly flags observed physical events (e.g. prolonged head turn, unauthorized device presence, item passing) to aid human invigilators with time-indexed evidence.

---

## 🏗️ Architecture & Pipeline

```
                                  [Room Camera / Video File]
                                              │
                                              ▼
                             1. VideoReader (1-s segments @ 640px)
                                              │
                                              ▼
                             2. MotionGate (Per-Seat ROI Gating)
                              ├── [Quiet Seats] ──> Skip Heavy Path (sampled >= once / 2s)
                              └── [Active Seats] ─┐
                                                  │
                                                  ▼
                               3. PerceptionClassroom (Heavy Path)
                                 ├── YOLOv8n-pose (Yaw proxy, Wrists vs Desk)
                                 └── YOLOv8n (Cell phone, Book / Notes)
                                                  │
                                                  ▼
                               4. Calibration (First 90s baseline learning)
                                                  │
                                                  ▼
                               5. RuleEngine (R1–R8 from rules.yaml)
                                                  │
                                                  ▼
                               6. Scorer (Cooldown + 120s Half-life Decay)
                                                  │
                                                  ▼
                               7. EventMemory (SQLite + JPEG Snapshots & MP4 Clips)
                                                  │
                                       ┌──────────┴──────────┐
                                       ▼                     ▼
                             8. QueryAgent (Chat)     9. Streamlit Dashboard
```

---

## 📋 Rule Set Summary (`rules.yaml`)

| Rule ID | Rule Name | Description | Weight |
|---|---|---|:---:|
| **R1** | Head turned away | $\|yaw\| > \text{threshold}$ for $\ge 3\text{s}$ | 1 |
| **R2** | Neighbour glance | Turned towards adjacent desk $\ge 2\text{s}$, 3 times in 5 mins | 3 |
| **R3** | Hidden hands | Wrists concealed below desk line + head down $\ge 5\text{s}$ | 2 |
| **R4** | Cell phone detected | Phone confidence $\ge 0.50$ in 3 of 5 consecutive segments | 5 |
| **R5** | Unauthorised item | Book / notes / paper slips on desk (excluding allowed whitelist) | 3 |
| **R6** | Item passing | Neighbouring wrists within $\le 50\text{px}$ for $\ge 1\text{s}$ | 4 |
| **R7** | Talking / Whispering | Mouth opening/closing oscillation $\ge 3\text{s}$ | 2 |
| **R8** | Out of seat | Student unseated / missing $\ge 10\text{s}$ (unless permitted by teacher) | 2 |

### Threat Levels
- **Info**: Score $< 5$ (Normal activity)
- **Watch**: Score $\ge 5$ (Monitor closely)
- **Alert**: Score $\ge 8$ AND (at least 2 distinct events OR one event with weight $\ge 4$)

---

## 🚀 Quickstart & Setup

### 1. Installation
Ensure Python 3.10+ is installed:
```bash
pip install -r requirements.txt
```

### 2. Verify with Unit Tests
Run the complete test suite (20 tests covering all pipeline stages):
```bash
pytest
```

### 3. Run Pipeline Smoke Test (`--dry-run`)
Runs with synthetic video and mock detectors without downloading any neural network weights:
```bash
python run_phase1.py --dry-run --segments 5
```

### 4. Run Benchmark Suite
Compares FPS, throughput, and seat-frame skip rate with `MotionGate` ON vs. OFF, and calculates precision/recall against ground truth:
```bash
python -m src.benchmark --dry-run --segments 15
```

### 5. Launch the Streamlit Invigilator Dashboard
```bash
streamlit run app.py
```

---

## 🪑 Seat Calibration (`seats.json`)
Seats in the classroom are defined once with pixel coordinates corresponding to the camera field of view:
```json
[
  {
    "seat_id": "S1",
    "cx": 160,
    "cy": 180,
    "w": 70,
    "h": 90,
    "row": 0,
    "col": 0,
    "permitted": false
  }
]
```
Invigilators can toggle individual seat absence permissions from the UI sidebar (e.g. bathroom break, authorized leave), preventing false **R8 (Out of seat)** alarms.

---

## 💬 Query Agent Capabilities
The Invigilator Chat Assistant supports interactive questions:
- *"Who is currently on alert?"* → Lists seats with score $\ge 5$ or $\ge 8$.
- *"Show timeline for S1"* → Returns chronological events with timestamps and details.
- *"Top students"* → Displays students with highest cumulative suspicious events.
- *"Evidence for event 1"* → Displays saved JPEG snapshot and MP4 clip path.
- *"Summarize room"* → High-level breakdown of the entire exam session.
- *(Optional)* Connects seamlessly to a local LLM via [Ollama](https://ollama.com) (`http://localhost:11434/api/generate`) if available.

---

## 🔒 Privacy, Security & Limitations

1. **No Face Recognition or Biometric Tracking:**  
   The system does **not** identify or store personal student identities, biometric templates, or facial recognition embeddings. Only anonymous seat IDs (`S1`, `S2`, ...) are tracked.
2. **Selective Media Storage:**  
   Video clips and snapshots are saved **only** for flagged suspicious events. Continuous recording of peaceful exam sessions is discarded.
3. **Automatic Retention Policy:**  
   Evidence records older than `retention_days` (default 30 days) are automatically pruned from disk and SQLite.
4. **Hardware Limitations:**  
   - Designed for standard CPU laptops. Resizing to 640px and `MotionGate` ensure sustainable real-time throughput.
   - For rooms with dense occlusions, wide-angle overhead cameras with proper lighting give optimal pose estimation results.
