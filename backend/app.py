import math
import os
import re
import tempfile
import time
import wave
from datetime import datetime
from io import BytesIO
from typing import Dict, List, Tuple

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": ["http://localhost:5173", "http://localhost:3173"]}})


session_store: Dict[str, Dict] = {}


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def score_to_level(score: float) -> str:
    if score < 0.34:
        return "Low"
    if score < 0.67:
        return "Moderate"
    return "High"


def score_to_status(score: float) -> str:
    level = score_to_level(score)
    return level


def get_session_id() -> str:
    sid = request.headers.get("X-Session-Id", "").strip()
    if sid:
        return sid
    return request.remote_addr or "anonymous"


def ensure_session(sid: str) -> Dict:
    if sid not in session_store:
        session_store[sid] = {
            "voice": None,
            "motor": None,
            "eyelid": None,
            "document": None,
            "updated_at": time.time(),
        }
    session_store[sid]["updated_at"] = time.time()
    return session_store[sid]


def moving_average(data: np.ndarray, window: int) -> np.ndarray:
    if len(data) < window:
        return data
    kernel = np.ones(window, dtype=np.float32) / window
    return np.convolve(data, kernel, mode="same")


def analyze_voice_file(path: str) -> Dict:
    abnormalities = []
    metrics = {}

    try:
        with wave.open(path, "rb") as wf:
            framerate = wf.getframerate()
            nframes = wf.getnframes()
            sampwidth = wf.getsampwidth()
            channels = wf.getnchannels()
            raw = wf.readframes(nframes)

        if sampwidth == 1:
            signal = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
            signal = (signal - 128.0) / 128.0
        elif sampwidth == 2:
            signal = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        else:
            signal = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0

        if channels > 1:
            signal = signal.reshape(-1, channels).mean(axis=1)

        if signal.size == 0 or framerate <= 0:
            raise ValueError("Invalid audio signal")

        duration = signal.size / float(framerate)

        frame_size = max(1, int(0.04 * framerate))
        frame_hop = max(1, int(0.02 * framerate))
        rms_vals = []
        for i in range(0, max(1, signal.size - frame_size), frame_hop):
            frame = signal[i : i + frame_size]
            if frame.size == 0:
                continue
            rms_vals.append(float(np.sqrt(np.mean(frame ** 2) + 1e-9)))
        rms = np.array(rms_vals if rms_vals else [0.0], dtype=np.float32)
        avg_rms = float(np.mean(rms))

        pause_threshold = max(0.01, avg_rms * 0.35)
        pauses = int(np.sum(rms < pause_threshold))
        pause_ratio = float(pauses / max(1, len(rms)))

        nfft = int(2 ** np.ceil(np.log2(min(signal.size, 4096))))
        nfft = max(256, nfft)
        fft = np.abs(np.fft.rfft(signal[:nfft]))
        freqs = np.fft.rfftfreq(nfft, d=1.0 / framerate)
        centroid = float(np.sum(freqs * fft) / (np.sum(fft) + 1e-9))

        clarity_risk = clamp(abs(centroid - 1600.0) / 2200.0, 0.0, 1.0)
        fluency_risk = clamp((pause_ratio - 0.08) / 0.42, 0.0, 1.0)
        energy_risk = clamp((0.055 - avg_rms) / 0.055, 0.0, 1.0)

        risk_score = 0.4 * clarity_risk + 0.35 * fluency_risk + 0.25 * energy_risk
        risk_score = clamp(risk_score, 0.05, 1.0)

        if clarity_risk > 0.5:
            abnormalities.append(
                {
                    "type": "Voice clarity",
                    "severity": "Moderate" if clarity_risk < 0.75 else "High",
                    "description": "Spectral centroid suggests reduced vocal clarity.",
                    "modality": "Voice",
                }
            )
        if fluency_risk > 0.4:
            abnormalities.append(
                {
                    "type": "Speech fluency",
                    "severity": "Moderate" if fluency_risk < 0.75 else "High",
                    "description": "Frequent pauses detected in short speech sample.",
                    "modality": "Voice",
                }
            )
        if energy_risk > 0.35:
            abnormalities.append(
                {
                    "type": "Vocal energy",
                    "severity": "Moderate" if energy_risk < 0.75 else "High",
                    "description": "Low RMS energy may indicate weak phonation.",
                    "modality": "Voice",
                }
            )

        metrics = {
            "duration_sec": round(duration, 3),
            "spectral_centroid": round(centroid, 2),
            "pause_ratio": round(pause_ratio, 3),
            "rms": round(avg_rms, 4),
        }
    except Exception:
        risk_score = 0.22
        abnormalities = [
            {
                "type": "Audio parse fallback",
                "severity": "Moderate",
                "description": "Could not fully parse waveform; fallback rule applied.",
                "modality": "Voice",
            }
        ]
        metrics = {
            "duration_sec": 0.0,
            "spectral_centroid": 0.0,
            "pause_ratio": 0.0,
            "rms": 0.0,
        }

    return {
        "risk_score": float(clamp(risk_score, 0.05, 1.0)),
        "abnormalities": abnormalities,
        "metrics": metrics,
    }


def compute_angles(points: np.ndarray) -> np.ndarray:
    if len(points) < 3:
        return np.array([], dtype=np.float32)
    vectors = np.diff(points, axis=0)
    angles = []
    for i in range(1, len(vectors)):
        v1 = vectors[i - 1]
        v2 = vectors[i]
        n1 = np.linalg.norm(v1)
        n2 = np.linalg.norm(v2)
        if n1 < 1e-6 or n2 < 1e-6:
            continue
        cosang = clamp(float(np.dot(v1, v2) / (n1 * n2)), -1.0, 1.0)
        angles.append(math.degrees(math.acos(cosang)))
    return np.array(angles, dtype=np.float32)


def analyze_motor(points: List[List[float]]) -> Dict:
    if not points or len(points) < 6:
        return {
            "risk_score": 0.3,
            "abnormalities": [
                {
                    "type": "Insufficient data",
                    "severity": "Moderate",
                    "description": "Too few points to evaluate motor control robustly.",
                    "modality": "Motor",
                }
            ],
            "metrics": {"tremor_px": 0.0, "jerkiness": 0.0, "speed_cv": 0.0},
        }

    p = np.array(points, dtype=np.float32)

    smooth_x = moving_average(p[:, 0], window=7)
    smooth_y = moving_average(p[:, 1], window=7)
    smooth_path = np.column_stack([smooth_x, smooth_y])
    deviations = np.linalg.norm(p - smooth_path, axis=1)
    tremor = float(np.mean(deviations))

    angles = compute_angles(p)
    jerkiness = float(np.mean(angles)) if angles.size else 0.0

    deltas = np.diff(p, axis=0)
    speed = np.linalg.norm(deltas, axis=1)
    speed_mean = float(np.mean(speed)) if speed.size else 0.0
    speed_std = float(np.std(speed)) if speed.size else 0.0
    speed_cv = float(speed_std / (speed_mean + 1e-9))

    tremor_risk = clamp((tremor - 1.8) / 6.5, 0.0, 1.0)
    jerk_risk = clamp((jerkiness - 18.0) / 58.0, 0.0, 1.0)
    speed_risk = clamp((speed_cv - 0.22) / 0.75, 0.0, 1.0)

    risk = 0.45 * tremor_risk + 0.3 * jerk_risk + 0.25 * speed_risk
    risk = clamp(risk, 0.05, 1.0)

    abnormalities = []
    if tremor > 6.0:
        severity = "High"
        abnormalities.append(
            {
                "type": "Tremor",
                "severity": severity,
                "description": "Point deviation exceeds 6px indicating severe tremor.",
                "modality": "Motor",
            }
        )
    elif tremor > 3.5:
        severity = "Moderate"
        abnormalities.append(
            {
                "type": "Tremor",
                "severity": severity,
                "description": "Point deviation above 3.5px suggests moderate tremor.",
                "modality": "Motor",
            }
        )

    if jerkiness > 42:
        abnormalities.append(
            {
                "type": "Jerkiness",
                "severity": "High" if jerkiness > 60 else "Moderate",
                "description": "Frequent abrupt direction changes detected.",
                "modality": "Motor",
            }
        )

    if speed_cv > 0.55:
        abnormalities.append(
            {
                "type": "Speed inconsistency",
                "severity": "High" if speed_cv > 0.8 else "Moderate",
                "description": "Drawing speed is unstable along the stroke.",
                "modality": "Motor",
            }
        )

    return {
        "risk_score": float(risk),
        "abnormalities": abnormalities,
        "metrics": {
            "tremor_px": round(tremor, 3),
            "jerkiness": round(jerkiness, 3),
            "speed_cv": round(speed_cv, 3),
        },
    }


def analyze_eyelid_image(path: str) -> Dict:
    img = cv2.imread(path)
    if img is None:
        return {
            "risk_score": 0.25,
            "abnormalities": [
                {
                    "type": "Image read",
                    "severity": "Moderate",
                    "description": "Could not decode image; fallback analysis used.",
                    "modality": "Eyelid",
                }
            ],
            "metrics": {},
        }

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w, _ = rgb.shape
    roi = rgb[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]

    mean_r = float(np.mean(roi[:, :, 0]))
    mean_g = float(np.mean(roi[:, :, 1]))
    mean_b = float(np.mean(roi[:, :, 2]))

    yellow_index = clamp((mean_r + mean_g - 1.3 * mean_b) / 255.0, 0.0, 1.0)
    pale_index = clamp((210.0 - (mean_r + mean_g + mean_b) / 3.0) / 120.0, 0.0, 1.0)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 70, 150)
    edge_density = float(np.mean(edges > 0))
    swelling_index = clamp((0.1 - edge_density) / 0.1, 0.0, 1.0)

    risk = 0.4 * pale_index + 0.35 * yellow_index + 0.25 * swelling_index
    risk = clamp(risk, 0.05, 1.0)

    abnormalities = []
    if pale_index > 0.45:
        abnormalities.append(
            {
                "type": "Possible anemia",
                "severity": "Moderate" if pale_index < 0.75 else "High",
                "description": "Pale eyelid coloration detected.",
                "modality": "Eyelid",
            }
        )
    if yellow_index > 0.45:
        abnormalities.append(
            {
                "type": "Possible jaundice",
                "severity": "Moderate" if yellow_index < 0.75 else "High",
                "description": "Yellowish color bias observed in eyelid region.",
                "modality": "Eyelid",
            }
        )
    if swelling_index > 0.45:
        abnormalities.append(
            {
                "type": "Possible swelling",
                "severity": "Moderate" if swelling_index < 0.75 else "High",
                "description": "Edge profile suggests reduced lid definition.",
                "modality": "Eyelid",
            }
        )

    return {
        "risk_score": float(risk),
        "abnormalities": abnormalities,
        "metrics": {
            "mean_rgb": [round(mean_r, 2), round(mean_g, 2), round(mean_b, 2)],
            "yellow_index": round(yellow_index, 3),
            "pale_index": round(pale_index, 3),
            "swelling_index": round(swelling_index, 3),
        },
    }


def analyze_document(path: str, filename: str) -> Dict:
    base = (filename or os.path.basename(path)).lower()
    score = 0.15
    abnormalities = []

    pattern_map: List[Tuple[str, float, str, str]] = [
        (r"(high[_-]?bp|hypertension)", 0.22, "Blood pressure", "Indicates elevated blood pressure history."),
        (r"(glucose|diabet)", 0.26, "Glucose", "Document naming implies glucose-related findings."),
        (r"(cholesterol|lipid)", 0.2, "Lipids", "Potential lipid profile abnormality referenced."),
        (r"(liver|bilirubin|jaundice)", 0.28, "Liver marker", "Possible bilirubin or liver marker concern."),
    ]

    for pattern, delta, ftype, desc in pattern_map:
        if re.search(pattern, base):
            score += delta
            abnormalities.append(
                {
                    "type": ftype,
                    "severity": "Moderate" if delta < 0.26 else "High",
                    "description": desc,
                    "modality": "Document",
                }
            )

    if not abnormalities:
        abnormalities = [
            {
                "type": "Document review",
                "severity": "Low",
                "description": "No high-risk pattern found in filename; mock low concern.",
                "modality": "Document",
            }
        ]

    return {
        "risk_score": float(clamp(score, 0.05, 1.0)),
        "abnormalities": abnormalities,
        "metrics": {"source": "mock_filename_regex"},
    }


def build_health_report(session_data: Dict) -> Dict:
    voice_score = float(session_data.get("voice", {}).get("risk_score", 0.05) if session_data.get("voice") else 0.05)
    motor_score = float(session_data.get("motor", {}).get("risk_score", 0.05) if session_data.get("motor") else 0.05)
    eyelid_score = float(session_data.get("eyelid", {}).get("risk_score", 0.05) if session_data.get("eyelid") else 0.05)
    doc_score = float(session_data.get("document", {}).get("risk_score", 0.05) if session_data.get("document") else 0.05)

    overall = 0.25 * voice_score + 0.25 * motor_score + 0.25 * eyelid_score + 0.25 * doc_score
    overall = float(clamp(overall, 0.05, 1.0))

    completed = sum(1 for key in ["voice", "motor", "eyelid", "document"] if session_data.get(key) is not None)
    confidence = float(clamp(0.35 + 0.15 * completed, 0.35, 0.95))

    abnormalities = []
    for key in ["voice", "motor", "eyelid", "document"]:
        data = session_data.get(key)
        if data and data.get("abnormalities"):
            abnormalities.extend(data["abnormalities"])

    modality_breakdown = [
        {"modality": "Voice", "score": round(voice_score, 4), "status": score_to_status(voice_score)},
        {"modality": "Motor", "score": round(motor_score, 4), "status": score_to_status(motor_score)},
        {"modality": "Eyelid", "score": round(eyelid_score, 4), "status": score_to_status(eyelid_score)},
        {"modality": "Document", "score": round(doc_score, 4), "status": score_to_status(doc_score)},
    ]

    return {
        "overall_risk_score": round(overall, 4),
        "risk_level": score_to_level(overall),
        "confidence_score": round(confidence, 3),
        "modality_breakdown": modality_breakdown,
        "abnormalities": abnormalities,
    }


def make_response(voice=None, motor=None, eyelid=None, document=None, report=None):
    return jsonify(
        {
            "success": True,
            "voice_analysis": voice,
            "motor_analysis": motor,
            "eyelid_analysis": eyelid,
            "document_analysis": document,
            "health_risk_report": report,
        }
    )


def build_detailed_report_payload(sid: str, patient: Dict = None) -> Dict:
    sess = ensure_session(sid)
    patient = patient or {}
    report = build_health_report(sess)

    completed_modalities = [
        key
        for key in ["voice", "motor", "eyelid", "document"]
        if sess.get(key) is not None
    ]

    summary_lines = [
        f"Overall risk is {report['risk_level']} at {int(round(report['overall_risk_score'] * 100))}%.",
        f"Confidence score is {int(round(report['confidence_score'] * 100))}% based on {len(completed_modalities)}/4 completed modalities.",
    ]

    if report["abnormalities"]:
        high_count = sum(
            1
            for ab in report["abnormalities"]
            if (ab.get("severity", "").lower() in ["high", "severe"])
        )
        mod_count = sum(
            1
            for ab in report["abnormalities"]
            if ab.get("severity", "").lower() == "moderate"
        )
        summary_lines.append(
            f"Detected abnormalities: {high_count} high/severe and {mod_count} moderate findings."
        )
    else:
        summary_lines.append("No major abnormalities were detected in available modalities.")

    recommendations = []
    if report["risk_level"] == "High":
        recommendations.extend(
            [
                "Seek in-person clinical evaluation as soon as possible.",
                "Repeat measurements with better sample quality for confirmation.",
            ]
        )
    elif report["risk_level"] == "Moderate":
        recommendations.extend(
            [
                "Schedule a follow-up check within 1-2 weeks.",
                "Track symptom progression and repeat this screening after rest.",
            ]
        )
    else:
        recommendations.extend(
            [
                "Continue routine monitoring and healthy lifestyle measures.",
                "Re-screen if any new symptoms appear.",
            ]
        )

    return {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "session_id": sid,
        "patient": {
            "name": patient.get("name", "Unknown"),
            "age": patient.get("age", "Unknown"),
            "sex": patient.get("sex", "Unknown"),
            "patient_id": patient.get("patient_id", "N/A"),
            "notes": patient.get("notes", ""),
        },
        "summary": " ".join(summary_lines),
        "recommendations": recommendations,
        "modalities": {
            "voice": sess.get("voice"),
            "motor": sess.get("motor"),
            "eyelid": sess.get("eyelid"),
            "document": sess.get("document"),
        },
        "health_risk_report": report,
    }


def render_report_pdf(report_payload: Dict) -> BytesIO:
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4
    x_margin = 40
    y = height - 40

    def write_line(text: str, size: int = 10, leading: int = 14, bold: bool = False):
        nonlocal y
        if y < 50:
            pdf.showPage()
            y = height - 40
        pdf.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        pdf.drawString(x_margin, y, text[:130])
        y -= leading

    patient = report_payload["patient"]
    hr = report_payload["health_risk_report"]

    write_line("Health Risk Assessment Report", size=15, leading=18, bold=True)
    write_line(f"Generated: {report_payload['generated_at']}", size=9)
    write_line(f"Session: {report_payload['session_id']}", size=9)
    write_line("", size=8, leading=8)

    write_line("Patient Information", size=12, bold=True)
    write_line(f"Name: {patient['name']}")
    write_line(f"Age: {patient['age']}    Sex: {patient['sex']}    Patient ID: {patient['patient_id']}")
    if patient.get("notes"):
        write_line(f"Notes: {patient['notes']}")
    write_line("", size=8, leading=8)

    write_line("Overall Risk", size=12, bold=True)
    write_line(
        f"Overall Score: {int(round(hr['overall_risk_score'] * 100))}%    Level: {hr['risk_level']}    Confidence: {int(round(hr['confidence_score'] * 100))}%"
    )
    write_line(report_payload["summary"])
    write_line("", size=8, leading=8)

    write_line("Modality Breakdown", size=12, bold=True)
    for item in hr.get("modality_breakdown", []):
        write_line(f"- {item['modality']}: {int(round(item['score'] * 100))}% ({item['status']})")

    write_line("", size=8, leading=8)
    write_line("Abnormalities", size=12, bold=True)
    abnormalities = hr.get("abnormalities", [])
    if not abnormalities:
        write_line("- None detected in submitted samples.")
    else:
        for ab in abnormalities[:25]:
            write_line(
                f"- [{ab.get('modality', 'Unknown')}] {ab.get('type', 'Finding')} | {ab.get('severity', 'Low')}: {ab.get('description', '')}"
            )

    write_line("", size=8, leading=8)
    write_line("Recommendations", size=12, bold=True)
    for rec in report_payload.get("recommendations", []):
        write_line(f"- {rec}")

    write_line("", size=8, leading=8)
    write_line("Disclaimer: Prototype screening tool for educational use only. Not a diagnosis.", size=8)

    pdf.save()
    buffer.seek(0)
    return buffer


@app.route("/api/quick-analyze/voice", methods=["POST"])
def quick_analyze_voice():
    sid = get_session_id()
    sess = ensure_session(sid)

    if "audio" not in request.files:
        return jsonify({"success": False, "error": "Missing audio file field 'audio'"}), 400

    audio_file = request.files["audio"]
    if not audio_file.filename:
        return jsonify({"success": False, "error": "Empty filename for audio upload"}), 400

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        audio_file.save(tmp.name)
        tmp_path = tmp.name

    try:
        analysis = analyze_voice_file(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    analysis["risk_score"] = float(clamp(analysis.get("risk_score", 0.05), 0.05, 1.0))
    sess["voice"] = analysis
    report = build_health_report(sess)
    return make_response(voice=analysis, report=report)


@app.route("/api/quick-analyze/motor", methods=["POST"])
def quick_analyze_motor():
    sid = get_session_id()
    sess = ensure_session(sid)

    data = request.get_json(silent=True) or {}
    points = data.get("points", [])
    if not isinstance(points, list):
        return jsonify({"success": False, "error": "Invalid payload: 'points' must be a list"}), 400

    analysis = analyze_motor(points)
    analysis["risk_score"] = float(clamp(analysis.get("risk_score", 0.05), 0.05, 1.0))
    sess["motor"] = analysis
    report = build_health_report(sess)
    return make_response(motor=analysis, report=report)


@app.route("/api/quick-analyze/eyelid", methods=["POST"])
def quick_analyze_eyelid():
    sid = get_session_id()
    sess = ensure_session(sid)

    if "image" not in request.files:
        return jsonify({"success": False, "error": "Missing image file field 'image'"}), 400

    img_file = request.files["image"]
    if not img_file.filename:
        return jsonify({"success": False, "error": "Empty filename for image upload"}), 400

    suffix = os.path.splitext(img_file.filename)[1] or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        img_file.save(tmp.name)
        tmp_path = tmp.name

    try:
        analysis = analyze_eyelid_image(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    analysis["risk_score"] = float(clamp(analysis.get("risk_score", 0.05), 0.05, 1.0))
    sess["eyelid"] = analysis
    report = build_health_report(sess)
    return make_response(eyelid=analysis, report=report)


@app.route("/api/quick-analyze/document", methods=["POST"])
def quick_analyze_document():
    sid = get_session_id()
    sess = ensure_session(sid)

    if "document" not in request.files:
        return jsonify({"success": False, "error": "Missing file field 'document'"}), 400

    doc_file = request.files["document"]
    if not doc_file.filename:
        return jsonify({"success": False, "error": "Empty filename for document upload"}), 400

    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(doc_file.filename)[1] or ".png") as tmp:
        doc_file.save(tmp.name)
        tmp_path = tmp.name

    try:
        analysis = analyze_document(tmp_path, doc_file.filename)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    analysis["risk_score"] = float(clamp(analysis.get("risk_score", 0.05), 0.05, 1.0))
    sess["document"] = analysis
    report = build_health_report(sess)
    return make_response(document=analysis, report=report)


@app.route("/api/health", methods=["GET"])
def health_check():
    return jsonify({"success": True, "service": "health-risk-indicator-backend"})


@app.route("/api/report/detailed", methods=["POST"])
def detailed_report():
    sid = get_session_id()
    payload = request.get_json(silent=True) or {}
    patient = payload.get("patient", {}) if isinstance(payload, dict) else {}
    report_payload = build_detailed_report_payload(sid, patient)
    return jsonify({"success": True, "report": report_payload})


@app.route("/api/report/pdf", methods=["POST"])
def report_pdf():
    sid = get_session_id()
    payload = request.get_json(silent=True) or {}
    patient = payload.get("patient", {}) if isinstance(payload, dict) else {}
    report_payload = build_detailed_report_payload(sid, patient)
    pdf_buffer = render_report_pdf(report_payload)
    filename = f"health-risk-report-{sid[:12]}.pdf"
    return send_file(
        pdf_buffer,
        mimetype="application/pdf",
        as_attachment=True,
        download_name=filename,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)