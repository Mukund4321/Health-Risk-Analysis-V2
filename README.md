# Health Risk Indicator v2

A lightweight multimodal health risk screening prototype.

## Overview

This project combines four quick checks into a single guided workflow:

1. Voice analysis (clarity, fluency, RMS energy)
2. Motor control analysis (spiral stroke tremor, jerkiness, speed consistency)
3. Eyelid image analysis (color + edge heuristics)
4. Medical document analysis (mock regex-based extraction)

It returns per-step findings, overall risk, confidence, and a detailed report with PDF download.

## Tech Stack

| Layer | Stack | Default URL |
|---|---|---|
| Frontend | React 18 + Vite | http://localhost:5173 |
| Backend | Flask + NumPy + OpenCV | http://localhost:5000 |
| Storage | Stateless (in-memory session data) | None |

## Features

- 4-step wizard UI with real-time results
- Risk scoring from 5% to 100% (never 0%)
- Detailed findings with severity labels
- Combined health risk report across all modalities
- Downloadable PDF report for the current session

## API Endpoints

### Analysis endpoints

- POST /api/quick-analyze/voice
  - multipart/form-data
  - field name: audio

- POST /api/quick-analyze/motor
  - application/json
  - body shape:

```json
{
  "points": [[x1, y1], [x2, y2], [x3, y3]]
}
```

- POST /api/quick-analyze/eyelid
  - multipart/form-data
  - field name: image

- POST /api/quick-analyze/document
  - multipart/form-data
  - field name: document

### Report endpoints

- POST /api/report/detailed
  - application/json
  - optional patient metadata in body

- POST /api/report/pdf
  - application/json
  - returns downloadable PDF

- GET /api/health
  - backend health check

## Prerequisites (Any Laptop)

Install these first:

- Git
- Python 3.10+ (3.11+ recommended)
- Node.js 18+ and npm

Verify versions:

```bash
git --version
python --version
node --version
npm --version
```

## Quick Start (Windows PowerShell)

Open two terminals in project root.

### Terminal 1: Backend

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

### Terminal 2: Frontend

```powershell
cd frontend
npm install
npm run dev
```

Then open http://localhost:5173.

## Run On Another Laptop

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd health-risk-indicator-v2
```

### 2. Install backend dependencies

Windows PowerShell:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

macOS/Linux:

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

### 3. Install frontend dependencies

Windows/macOS/Linux:

```bash
cd frontend
npm install
npm run dev
```

### 4. Open the app

- Frontend: http://localhost:5173
- Backend health check: http://localhost:5000/api/health

## If Frontend and Backend Are On Different Machines

By default, the frontend currently calls http://localhost:5000.

If your backend runs on another laptop in the same network, update API_BASE in frontend/src/App.jsx to that laptop's IP, for example:

```js
const API_BASE = "http://192.168.1.50:5000";
```

Then restart the frontend.

## Troubleshooting

- Port already in use:
  - Change frontend port in frontend/vite.config.js
  - Or stop the process using the port

- PowerShell script execution blocked:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

- Python package build issues:
  - Upgrade pip first: python -m pip install --upgrade pip

- Microphone permission denied:
  - Allow browser microphone access for localhost

## Important Note

This is a prototype screening tool, not a diagnostic medical system.

- It uses lightweight heuristic logic.
- It is not trained on clinical pretrained models.
- Outputs should be interpreted as indicative, not definitive.