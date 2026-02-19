# SentinelIQ SOC Platform v2
## Agentic Insider Threat Detection — Complete Setup Guide

---

## Project Structure

```
soc/
├── backend/
│   ├── main.py                  ← FastAPI entry point
│   ├── db/
│   │   └── database.py          ← SQLAlchemy models (users, events, alerts, investigations)
│   ├── routers/
│   │   └── api.py               ← All REST endpoints
│   └── agent/
│       └── investigator.py      ← OpenAI agentic investigator
├── ml/
│   ├── feature_engineering.py   ← CSV → feature vector (19 features)
│   ├── train_model.py           ← Train RandomForest, save model
│   └── predict.py               ← Load model, score users
├── simulator/
│   └── simulator.py             ← Sends live events to backend
├── models/                      ← Created after training
│   ├── insider_threat_model.pkl
│   └── feature_importance.json
├── frontend/                    ← React app (Vite)
│   └── src/App.jsx
├── requirements.txt
└── .env.example
```

---

## Step 1 — Python Setup

```bash
cd soc/
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

---

## Step 2 — Environment Variables

```bash
cp .env.example .env
# Edit .env and add your OpenAI API key:
# OPENAI_API_KEY=sk-...
```

---

## Step 3 — Train the ML Model (Optional but recommended)

If you have `llm_synthetic.csv`:
```bash
python ml/train_model.py --data path/to/llm_synthetic.csv
```

If you skip this, the system falls back to a heuristic model automatically.
You'll see output like:
```
Accuracy : 0.9200
ROC-AUC  : 0.9650
[✓] Model saved → models/insider_threat_model.pkl
```

---

## Step 4 — Start the Backend

```bash
# From soc/ directory:
uvicorn backend.main:app --reload --port 8000
```

You should see:
```
[+] Initializing database...
[+] SentinelIQ SOC API ready → http://localhost:8000
[+] API docs → http://localhost:8000/docs
```

Visit http://localhost:8000/docs to see all endpoints (Swagger UI).

---

## Step 5 — Start the Simulator

Open a new terminal:
```bash
cd soc/
source venv/bin/activate
python simulator/simulator.py
```

You'll see live events:
```
🟢 🔑 [Sarah Chen        ] logon   — Normal login at workstation
🔴 📄 [Marcus Webb       ] file    — Mass copy of customer PII
🔴 🔌 [Marcus Webb       ] device  — USB drive mounted — 128GB
🟢 📧 [Priya Nair        ] email   — Sent onboarding documents
```

The simulator auto-triggers `/analyze/{user_id}` every 5 events.

---

## Step 6 — React Frontend

```bash
cd soc/frontend/
npm create vite@latest . -- --template react
npm install axios recharts lucide-react
```

Replace `src/App.jsx` with the provided `SentinelIQ_v2_Dashboard.jsx`.

```bash
npm run dev
# Opens at http://localhost:5173
```

---

## API Endpoints Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/stats` | Dashboard overview stats |
| GET | `/api/users` | All users with risk scores |
| POST | `/api/users` | Register a user |
| POST | `/api/event` | Add a behavioral event |
| GET | `/api/events/recent` | Last 50 events (live feed) |
| GET | `/api/timeline/{user_id}` | User's chronological activity |
| POST | `/api/analyze/{user_id}` | Run ML + trigger LLM agent |
| GET | `/api/alerts` | All alerts |
| GET | `/api/alert/{alert_id}` | Alert details + features |
| GET | `/api/report/{alert_id}` | Full investigation report |
| POST | `/api/action/disable_user/{user_id}` | Disable account |
| POST | `/api/action/block_usb/{user_id}` | Block USB |
| POST | `/api/query` | Natural language log query |

---

## How the System Works

```
Simulator → POST /api/event → SQLite DB
                ↓ (every 5 events)
         POST /api/analyze/{user_id}
                ↓
     ML Model (RandomForest) → risk_score
                ↓ (if risk > 0.45)
     LLM Agent (OpenAI) → investigation
         - calls get_login_history()
         - calls get_file_activity()
         - calls get_usb_activity()
         - calls get_http_activity()
         - reasons step-by-step
         - stores verdict in DB
                ↓
     React polls GET /api/alerts every 5s
     → Shows risk scores, SHAP importance,
       AI investigation report, lockdown buttons
```

---

## Dashboard Pages

| Page | What you see |
|------|-------------|
| **Dashboard** | Stats overview, employee risk table, live event feed |
| **Alerts** | All ML-triggered alerts with AI investigation status |
| **Case File** | User deep dive: feature importance bar chart, risk score gauge, behavioral timeline, disable/block buttons |
| **Investigation** | Full AI agent report: verdict, explanation, evidence tools, recommended action |
| **Log Query** | Natural language search over all activity logs |

---

## Demo Script (for judges)

1. Start backend → simulator → frontend
2. Wait ~60 seconds for events to accumulate
3. Navigate to **Dashboard** → show live event feed
4. Click a high-risk user → **Case File** → click "Run Analysis"
5. Show **Explainable Risk Score** bar chart → "this is WHY they were flagged"
6. Navigate to **Investigation** → show AI agent's step-by-step reasoning
7. Click **"Disable Account"** → show one-click response
8. Show **Log Query** → type "Who copied files late at night?"

Total demo time: ~5 minutes. Every step is automated.

---

## Connecting Your Own Trained GMFN Model

In `backend/routers/api.py`, the `/analyze/{user_id}` endpoint calls `ml/predict.py`.
To use your GMFN PyTorch model instead of RandomForest:

```python
# In ml/predict.py, replace score_user() with:
import torch
from your_model import GMFN

model = GMFN(structured_dim=20, semantic_dim=384)
model.load_state_dict(torch.load("models/gmfn_model.pth"))
model.eval()

def score_user(events):
    features = extract_features_from_events(events)
    x = torch.FloatTensor([[features[f] for f in FEATURE_COLUMNS]])
    with torch.no_grad():
        prob = model(x, sem_vector).item()  # add semantic encoding
    return {"risk_score": prob, ...}
```
