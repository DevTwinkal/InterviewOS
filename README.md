# 🎯 AI Interview Coach

> **Real-time body language coaching powered by computer vision and GPT-4o.**  
> Built with Stream Vision Agents SDK · FastAPI · OpenAI · Vanilla JS

---

## Architecture

```
Browser (Webcam)
    │
    ├── Stream Video SDK  → joins a Stream call
    │
    └── WebSocket ──────────────────────────────────┐
                                                    ▼
                                          FastAPI (main.py)
                                                    │
                                     ┌──────────────┴───────────────┐
                                     ▼                              ▼
                           Vision Agent                   Feedback Generator
                        (vision_agent.py)               (feedback_generator.py)
                               │                                    │
                               ▼                                    ▼
                       Behavior Analyzer               GPT-4o (max 20 words,
                    (behavior_analyzer.py)              debounced every 5s)
                               │
                               ▼
                      BehaviorMetrics
                   posture / eye_contact /
                   stability / attention
```

---

## Quickstart

### 1 — Clone & set up environment

```bash
git clone <your-repo-url>
cd ai-interview-coach
cp .env.example .env
# → fill in .env with your API keys
```

### 2 — Install Python dependencies

```bash
cd backend
python -m venv .venv
# Windows
.\.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r ../requirements.txt
```

### 3 — Start the backend

```bash
python main.py
# Server runs on http://localhost:8000
```

### 4 — Open the frontend

Open `frontend/index.html` directly in Chrome/Firefox, or serve with any static server:

```bash
# npx option (no install needed)
npx serve ./frontend
```

Navigate to `http://localhost:3000` (or wherever the file is served).

### 5 — Start a session

1. Enter a **User ID** and a **Call ID** in the session setup panel.
2. Click **▶ Start Session** — allow camera access.
3. The backend vision agent joins the same Stream call ID and starts analysing your pose.
4. Watch your **Posture / Eye Contact / Stability** scores update in real time.
5. GPT-4o feedback tips appear in the coaching panel (debounced to avoid spam).

---

## Environment Variables

| Key | Description |
|-----|-------------|
| `STREAM_API_KEY` | Stream Video / Chat project API key |
| `STREAM_API_SECRET` | Stream project API secret (keep private!) |
| `OPENAI_API_KEY` | OpenAI API key (used for GPT-4o feedback) |
| `GOOGLE_API_KEY` | Google AI key (for Gemini in Vision Agents SDK) |
| `BACKEND_HOST` | Host to bind FastAPI (default `0.0.0.0`) |
| `BACKEND_PORT` | Port (default `8000`) |
| `FRONTEND_ORIGIN` | CORS allowed origin (default `http://localhost:3000`) |

---

## Project Structure

```
ai-interview-coach/
├── .env.example
├── requirements.txt
├── README.md
├── backend/
│   ├── main.py                  ← FastAPI server
│   ├── vision_agent.py          ← Stream Vision Agents SDK wrapper
│   ├── behavior_analyzer.py     ← YOLO Pose → BehaviorMetrics
│   └── feedback_generator.py   ← GPT-4o coaching feedback
└── frontend/
    ├── index.html               ← Main page
    ├── style.css                ← Premium dark UI
    └── app.js                   ← WebSocket client + live UI
```

---

## Simulation Mode

If the `stream-vision-agents` SDK is not installed (or during development),
the vision agent automatically falls back to **simulation mode** — it generates
slowly-drifting random metrics so you can test the full UI and WebSocket pipeline
without real video hardware.

---

## WebSocket Protocol

**Client → Server** (on connect):
```json
{ "call_id": "interview-session-001", "user_id": "alice" }
```

**Server → Client** (streaming):
```json
{ "type": "metrics",  "data": { "posture": 82, "eye_contact": 76, "stability": 91, "attention": 83 } }
{ "type": "feedback", "data": { "text": "Great posture — now try to look slightly more toward the camera." } }
```

---

## License

MIT
