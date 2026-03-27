import { useEffect, useMemo, useRef, useState } from "react";

const API_BASE = "http://localhost:5000";

const steps = [
  { key: "voice", title: "Voice Recording" },
  { key: "motor", title: "Motor Control" },
  { key: "eyelid", title: "Eyelid Analysis" },
  { key: "document", title: "Document Upload" },
];

function toPercent(score) {
  return Math.round(Math.max(0.05, Math.min(1, Number(score || 0.05))) * 100);
}

function severityClass(severity) {
  const v = (severity || "").toLowerCase();
  if (v === "high" || v === "severe") return "sev-high";
  if (v === "moderate") return "sev-moderate";
  return "sev-low";
}

function levelClass(level) {
  const v = (level || "").toLowerCase();
  if (v === "high") return "level-high";
  if (v === "moderate") return "level-moderate";
  return "level-low";
}

function RiskCard({ title, analysis }) {
  if (!analysis) {
    return (
      <div className="result-card muted">
        <h4>{title}</h4>
        <p>No analysis yet.</p>
      </div>
    );
  }

  const percent = toPercent(analysis.risk_score);
  const level = percent < 34 ? "Low" : percent < 67 ? "Moderate" : "High";

  return (
    <div className="result-card">
      <h4>{title}</h4>
      <div className="metric-row">
        <span>Risk Score</span>
        <strong>{percent}%</strong>
      </div>
      <div className="risk-bar">
        <div className="risk-fill" style={{ width: `${percent}%` }} />
      </div>
      <div className="metric-row">
        <span>Risk Level</span>
        <span className={`pill ${levelClass(level)}`}>{level}</span>
      </div>
      <div className="findings">
        <h5>Detailed Findings</h5>
        {(analysis.abnormalities || []).length === 0 ? (
          <p className="quiet">No major abnormalities detected.</p>
        ) : (
          (analysis.abnormalities || []).map((item, idx) => (
            <div key={`${item.type}-${idx}`} className="finding-item">
              <span className={`pill ${severityClass(item.severity)}`}>{item.severity}</span>
              <div>
                <strong>{item.type}</strong>
                <p>{item.description}</p>
              </div>
            </div>
          ))
        )}
      </div>
    </div>
  );
}

export default function App() {
  const [step, setStep] = useState(0);
  const [sessionId] = useState(() => `session-${Date.now()}-${Math.floor(Math.random() * 100000)}`);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const [voiceBlob, setVoiceBlob] = useState(null);
  const [voiceUrl, setVoiceUrl] = useState("");
  const [isRecording, setIsRecording] = useState(false);
  const [voiceResult, setVoiceResult] = useState(null);

  const [motorPoints, setMotorPoints] = useState([]);
  const [motorResult, setMotorResult] = useState(null);

  const [eyelidFile, setEyelidFile] = useState(null);
  const [eyelidResult, setEyelidResult] = useState(null);

  const [docFile, setDocFile] = useState(null);
  const [docResult, setDocResult] = useState(null);

  const [overallReport, setOverallReport] = useState(null);
  const [detailedReport, setDetailedReport] = useState(null);
  const [patient, setPatient] = useState({
    name: "",
    age: "",
    sex: "",
    patient_id: "",
    notes: "",
  });

  const canvasRef = useRef(null);
  const drawingRef = useRef(false);
  const recorderRef = useRef(null);
  const chunksRef = useRef([]);
  const streamRef = useRef(null);

  const stepCompletion = useMemo(
    () => [!!voiceResult, !!motorResult, !!eyelidResult, !!docResult],
    [voiceResult, motorResult, eyelidResult, docResult]
  );

  useEffect(() => {
    return () => {
      if (voiceUrl) URL.revokeObjectURL(voiceUrl);
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
      }
    };
  }, [voiceUrl]);

  function updateFromResponse(data) {
    if (data?.voice_analysis) setVoiceResult(data.voice_analysis);
    if (data?.motor_analysis) setMotorResult(data.motor_analysis);
    if (data?.eyelid_analysis) setEyelidResult(data.eyelid_analysis);
    if (data?.document_analysis) setDocResult(data.document_analysis);
    if (data?.health_risk_report) setOverallReport(data.health_risk_report);
  }

  async function startVoiceRecording() {
    setError("");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;
      const recorder = new MediaRecorder(stream);
      recorderRef.current = recorder;
      chunksRef.current = [];

      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) chunksRef.current.push(event.data);
      };

      recorder.onstop = () => {
        const blob = new Blob(chunksRef.current, { type: "audio/wav" });
        setVoiceBlob(blob);
        if (voiceUrl) URL.revokeObjectURL(voiceUrl);
        setVoiceUrl(URL.createObjectURL(blob));
        setIsRecording(false);
        stream.getTracks().forEach((track) => track.stop());
      };

      recorder.start();
      setIsRecording(true);

      setTimeout(() => {
        if (recorderRef.current && recorderRef.current.state !== "inactive") {
          recorderRef.current.stop();
        }
      }, 4000);
    } catch (err) {
      setError("Microphone access failed. Please allow microphone permission.");
      setIsRecording(false);
    }
  }

  async function submitVoice() {
    if (!voiceBlob) {
      setError("Record 3-5 seconds of voice before analyzing.");
      return;
    }
    setBusy(true);
    setError("");
    try {
      const form = new FormData();
      form.append("audio", voiceBlob, "voice.wav");
      const response = await fetch(`${API_BASE}/api/quick-analyze/voice`, {
        method: "POST",
        headers: {
          "X-Session-Id": sessionId,
        },
        body: form,
      });
      const data = await response.json();
      if (!response.ok || !data.success) throw new Error(data.error || "Voice analysis failed");
      updateFromResponse(data);
    } catch (err) {
      setError(err.message || "Voice analysis failed.");
    } finally {
      setBusy(false);
    }
  }

  function getCanvasPoint(e) {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    return [e.clientX - rect.left, e.clientY - rect.top];
  }

  function drawLine(from, to) {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    ctx.strokeStyle = "#1c2a39";
    ctx.lineWidth = 2;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(from[0], from[1]);
    ctx.lineTo(to[0], to[1]);
    ctx.stroke();
  }

  function onPointerDown(e) {
    const p = getCanvasPoint(e);
    if (!p) return;
    drawingRef.current = true;
    setMotorPoints((prev) => [...prev, p]);
  }

  function onPointerMove(e) {
    if (!drawingRef.current) return;
    const p = getCanvasPoint(e);
    if (!p) return;
    setMotorPoints((prev) => {
      if (prev.length > 0) {
        drawLine(prev[prev.length - 1], p);
      }
      return [...prev, p];
    });
  }

  function onPointerUp() {
    drawingRef.current = false;
  }

  function clearCanvas() {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    setMotorPoints([]);
  }

  async function submitMotor() {
    if (motorPoints.length < 12) {
      setError("Draw a larger spiral before analysis.");
      return;
    }
    setBusy(true);
    setError("");
    try {
      const response = await fetch(`${API_BASE}/api/quick-analyze/motor`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Session-Id": sessionId,
        },
        body: JSON.stringify({ points: motorPoints }),
      });
      const data = await response.json();
      if (!response.ok || !data.success) throw new Error(data.error || "Motor analysis failed");
      updateFromResponse(data);
    } catch (err) {
      setError(err.message || "Motor analysis failed.");
    } finally {
      setBusy(false);
    }
  }

  async function submitEyelid() {
    if (!eyelidFile) {
      setError("Select an eyelid image first.");
      return;
    }
    setBusy(true);
    setError("");
    try {
      const form = new FormData();
      form.append("image", eyelidFile);
      const response = await fetch(`${API_BASE}/api/quick-analyze/eyelid`, {
        method: "POST",
        headers: {
          "X-Session-Id": sessionId,
        },
        body: form,
      });
      const data = await response.json();
      if (!response.ok || !data.success) throw new Error(data.error || "Eyelid analysis failed");
      updateFromResponse(data);
    } catch (err) {
      setError(err.message || "Eyelid analysis failed.");
    } finally {
      setBusy(false);
    }
  }

  async function submitDocument() {
    if (!docFile) {
      setError("Select a document image first.");
      return;
    }
    setBusy(true);
    setError("");
    try {
      const form = new FormData();
      form.append("document", docFile);
      const response = await fetch(`${API_BASE}/api/quick-analyze/document`, {
        method: "POST",
        headers: {
          "X-Session-Id": sessionId,
        },
        body: form,
      });
      const data = await response.json();
      if (!response.ok || !data.success) throw new Error(data.error || "Document analysis failed");
      updateFromResponse(data);
    } catch (err) {
      setError(err.message || "Document analysis failed.");
    } finally {
      setBusy(false);
    }
  }

  function updatePatient(field, value) {
    setPatient((prev) => ({ ...prev, [field]: value }));
  }

  async function generateDetailedReport() {
    setBusy(true);
    setError("");
    try {
      const response = await fetch(`${API_BASE}/api/report/detailed`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Session-Id": sessionId,
        },
        body: JSON.stringify({ patient }),
      });
      const data = await response.json();
      if (!response.ok || !data.success) throw new Error(data.error || "Report generation failed");
      setDetailedReport(data.report || null);
      if (data.report?.health_risk_report) setOverallReport(data.report.health_risk_report);
    } catch (err) {
      setError(err.message || "Report generation failed.");
    } finally {
      setBusy(false);
    }
  }

  async function downloadPdfReport() {
    setBusy(true);
    setError("");
    try {
      const response = await fetch(`${API_BASE}/api/report/pdf`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Session-Id": sessionId,
        },
        body: JSON.stringify({ patient }),
      });
      if (!response.ok) {
        let msg = "PDF download failed";
        try {
          const parsed = await response.json();
          msg = parsed.error || msg;
        } catch (e) {
          // Ignore parse errors and use fallback message.
        }
        throw new Error(msg);
      }
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `health-risk-report-${Date.now()}.pdf`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      setError(err.message || "PDF download failed.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="page">
      <header className="hero">
        <h1>Health Risk Assessment Wizard</h1>
        <p>
          Lightweight multimodal prototype. Complete each step to generate a local, explainable risk profile.
        </p>
      </header>

      <div className="wizard-card">
        <div className="stepper">
          {steps.map((s, idx) => (
            <button
              key={s.key}
              className={`step-chip ${idx === step ? "active" : ""} ${stepCompletion[idx] ? "done" : ""}`}
              onClick={() => setStep(idx)}
            >
              <span>{idx + 1}</span>
              {s.title}
            </button>
          ))}
        </div>

        {error ? <div className="error-box">{error}</div> : null}

        <section className="step-panel">
          {step === 0 && (
            <div>
              <h2>Step 1: Voice Recording</h2>
              <p>Record a 3-5 second voice sample and analyze clarity, fluency, and energy.</p>
              <div className="actions">
                <button className="btn" onClick={startVoiceRecording} disabled={isRecording || busy}>
                  {isRecording ? "Recording..." : "Start 4s Recording"}
                </button>
                <button className="btn accent" onClick={submitVoice} disabled={busy || !voiceBlob}>
                  Analyze Voice
                </button>
              </div>
              {voiceUrl ? <audio controls src={voiceUrl} className="audio-player" /> : null}
              <RiskCard title="Voice Analysis" analysis={voiceResult} />
            </div>
          )}

          {step === 1 && (
            <div>
              <h2>Step 2: Motor Control</h2>
              <p>Draw a spiral smoothly in the canvas. We evaluate tremor, jerkiness, and speed consistency.</p>
              <canvas
                ref={canvasRef}
                width={360}
                height={300}
                className="draw-canvas"
                onPointerDown={onPointerDown}
                onPointerMove={onPointerMove}
                onPointerUp={onPointerUp}
                onPointerLeave={onPointerUp}
              />
              <div className="actions">
                <button className="btn" onClick={clearCanvas} disabled={busy}>
                  Clear Canvas
                </button>
                <button className="btn accent" onClick={submitMotor} disabled={busy || motorPoints.length < 12}>
                  Analyze Motor
                </button>
              </div>
              <small className="quiet">Captured points: {motorPoints.length}</small>
              <RiskCard title="Motor Analysis" analysis={motorResult} />
            </div>
          )}

          {step === 2 && (
            <div>
              <h2>Step 3: Eyelid Analysis</h2>
              <p>Upload a close eyelid photo (jpg/png) for simple color and edge-based checks.</p>
              <input
                type="file"
                accept="image/png,image/jpeg"
                onChange={(e) => setEyelidFile(e.target.files?.[0] || null)}
              />
              <div className="actions">
                <button className="btn accent" onClick={submitEyelid} disabled={busy || !eyelidFile}>
                  Analyze Eyelid
                </button>
              </div>
              <RiskCard title="Eyelid Analysis" analysis={eyelidResult} />
            </div>
          )}

          {step === 3 && (
            <div>
              <h2>Step 4: Medical Document Upload</h2>
              <p>Upload a medical document image. This prototype runs lightweight regex-based mock extraction.</p>
              <input
                type="file"
                accept="image/png,image/jpeg"
                onChange={(e) => setDocFile(e.target.files?.[0] || null)}
              />
              <div className="actions">
                <button className="btn accent" onClick={submitDocument} disabled={busy || !docFile}>
                  Analyze Document
                </button>
              </div>
              <RiskCard title="Document Analysis" analysis={docResult} />
            </div>
          )}
        </section>

        <div className="nav-row">
          <button className="btn" onClick={() => setStep((s) => Math.max(0, s - 1))} disabled={step === 0}>
            Previous
          </button>
          <button className="btn" onClick={() => setStep((s) => Math.min(steps.length - 1, s + 1))} disabled={step === steps.length - 1}>
            Next
          </button>
        </div>
      </div>

      <section className="overall-card">
        <h3>Overall Health Risk</h3>
        <div className="patient-grid">
          <input
            type="text"
            placeholder="Patient name"
            value={patient.name}
            onChange={(e) => updatePatient("name", e.target.value)}
          />
          <input
            type="number"
            placeholder="Age"
            value={patient.age}
            onChange={(e) => updatePatient("age", e.target.value)}
          />
          <select value={patient.sex} onChange={(e) => updatePatient("sex", e.target.value)}>
            <option value="">Sex</option>
            <option value="Female">Female</option>
            <option value="Male">Male</option>
            <option value="Other">Other</option>
          </select>
          <input
            type="text"
            placeholder="Patient ID"
            value={patient.patient_id}
            onChange={(e) => updatePatient("patient_id", e.target.value)}
          />
          <textarea
            placeholder="Clinical notes (optional)"
            value={patient.notes}
            onChange={(e) => updatePatient("notes", e.target.value)}
            rows={2}
          />
        </div>

        <div className="actions">
          <button className="btn" onClick={generateDetailedReport} disabled={busy}>
            Generate Detailed Report
          </button>
          <button className="btn accent" onClick={downloadPdfReport} disabled={busy}>
            Download PDF Report
          </button>
        </div>

        {!overallReport ? (
          <p className="quiet">Complete one or more steps to see combined report.</p>
        ) : (
          <>
            <div className="metric-row">
              <span>Overall Score</span>
              <strong>{toPercent(overallReport.overall_risk_score)}%</strong>
            </div>
            <div className="risk-bar large">
              <div className="risk-fill" style={{ width: `${toPercent(overallReport.overall_risk_score)}%` }} />
            </div>
            <div className="metric-row">
              <span>Risk Level</span>
              <span className={`pill ${levelClass(overallReport.risk_level)}`}>{overallReport.risk_level}</span>
            </div>
            <div className="metric-row">
              <span>Confidence</span>
              <strong>{Math.round((overallReport.confidence_score || 0) * 100)}%</strong>
            </div>

            <h4>Modality Breakdown</h4>
            <div className="breakdown-grid">
              {(overallReport.modality_breakdown || []).map((item) => (
                <div key={item.modality} className="breakdown-item">
                  <span>{item.modality}</span>
                  <strong>{toPercent(item.score)}%</strong>
                  <span className={`pill ${levelClass(item.status)}`}>{item.status}</span>
                </div>
              ))}
            </div>

            {detailedReport ? (
              <div className="report-box">
                <h4>Detailed Narrative Report</h4>
                <p>{detailedReport.summary}</p>
                <h5>Recommendations</h5>
                <ul>
                  {(detailedReport.recommendations || []).map((item, idx) => (
                    <li key={`rec-${idx}`}>{item}</li>
                  ))}
                </ul>
                <h5>All Abnormalities</h5>
                {(detailedReport.health_risk_report?.abnormalities || []).length === 0 ? (
                  <p className="quiet">No abnormalities available.</p>
                ) : (
                  <ul>
                    {(detailedReport.health_risk_report?.abnormalities || []).map((ab, idx) => (
                      <li key={`ab-${idx}`}>
                        [{ab.modality}] {ab.type} ({ab.severity}): {ab.description}
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            ) : null}
          </>
        )}
      </section>
    </div>
  );
}