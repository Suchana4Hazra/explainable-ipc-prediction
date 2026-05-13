import { useEffect, useState, startTransition } from "react";
import FIRInput from "../components/FIRInput";
import PredictionResults from "../components/PredictionResults";
import PipelineSteps from "../components/PipelineSteps";
import ExplanationPanel from "../components/ExplanationPanel";
import PunishmentTable from "../components/PunishmentTable";
import QuickCaseLibrary from "../components/QuickCaseLibrary";
import StatusBoard from "../components/StatusBoard";
import { sampleCases } from "../data/sampleCases";
import { fetchHealth, runPrediction } from "../services/api";

const SAMPLE_FIR =
  "A man forcefully snatched a gold chain from a woman near the market and threatened her with a knife before fleeing the scene on a motorcycle.";

const INITIAL_FORM = {
  text: SAMPLE_FIR,
  top_k: 5,
  threshold: 0.4,
  include_explanation: true
};

export default function Dashboard() {
  const [form, setForm] = useState(INITIAL_FORM);
  const [mode, setMode] = useState("full");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [health, setHealth] = useState(null);

  useEffect(() => {
    let active = true;

    fetchHealth()
      .then((data) => {
        if (active) {
          setHealth(data);
        }
      })
      .catch(() => {
        if (active) {
          setHealth(null);
        }
      });

    return () => {
      active = false;
    };
  }, []);

  async function handleSubmit(event) {
    event.preventDefault();
    setLoading(true);
    setError("");

    try {
      const payload = {
        ...form,
        top_k: Number(form.top_k),
        threshold: Number(form.threshold),
        include_explanation: mode === "full" ? Boolean(form.include_explanation) : false
      };

      const data = await runPrediction(payload, mode);

      startTransition(() => {
        setResult(data);
      });
    } catch (submitError) {
      setError(submitError.message || "Prediction request failed.");
    } finally {
      setLoading(false);
    }
  }

  function handleReset() {
    setForm(INITIAL_FORM);
    setResult(null);
    setError("");
    setMode("full");
  }

  function handleSelectSample(sample) {
    setForm((current) => ({
      ...current,
      text: sample.text
    }));
    setResult(null);
    setError("");
  }

  const confidenceSummary = result?.confidence_summary || "Run the pipeline to inspect predictions.";

  return (
    <div className="page-shell">
      <section className="hero">
        <div className="hero-card">
          <p className="eyebrow">Explainable IPC Prediction</p>
          <h1>FIR Review Workspace</h1>
          <p>
            Review an FIR, inspect predicted IPC sections, compare retrieved legal context, and
            read explanation output without working through raw JSON responses.
          </p>
          <div className="hero-inline">
            <span className="hero-badge">Narrative intake</span>
            <span className="hero-badge">Grounded retrieval</span>
            <span className="hero-badge">Reasoned prediction</span>
          </div>
        </div>

        <div className="hero-grid">
          <article className="stat-card">
            <p className="stat-label">Working Mode</p>
            <p className="stat-value">{mode === "full" ? "Full pipeline" : "Fast pipeline"}</p>
          </article>
          <article className="stat-card">
            <p className="stat-label">Active Threshold</p>
            <p className="stat-value">{Number(form.threshold).toFixed(2)}</p>
          </article>
          <article className="stat-card">
            <p className="stat-label">Retrieval Depth</p>
            <p className="stat-value">Top {form.top_k}</p>
            <p className="stat-subtle">
              {health?.services?.embeddings || "Waiting for backend health check"}
            </p>
          </article>
        </div>
      </section>

      <StatusBoard health={health} result={result} mode={mode} />

      <section className="layout">
        <div className="left-rail">
          <div className="panel">
            <FIRInput
              form={form}
              setForm={setForm}
              mode={mode}
              setMode={setMode}
              loading={loading}
              onSubmit={handleSubmit}
              onReset={handleReset}
              error={error}
            />
          </div>

          <QuickCaseLibrary cases={sampleCases} onSelect={handleSelectSample} />
        </div>

        <div className="result-stack">
          <QuickCaseLibrary cases={sampleCases} onSelect={handleSelectSample} />

          {result ? (
            <>
              <div className="banner">
                <strong>{confidenceSummary}</strong>
                <span className="muted">
                  Use fast mode for quick iteration and full mode when you want grounded reasoning
                  tied to the predicted sections.
                </span>
              </div>

              <PipelineSteps result={result} health={health} />

              <div className="result-grid result-grid-balanced">
                <PredictionResults result={result} />
                <ExplanationPanel explanation={result.explanation} />
              </div>

              <PunishmentTable punishments={result.punishments} />
            </>
          ) : (
            <div className="empty-state">
              <h2>Start with an FIR narrative.</h2>
              <p>
                Paste the complaint text, choose fast or full analysis, and run the pipeline. The
                results will be organized into prediction, explanation, retrieval, and punishment
                views automatically.
              </p>
              <p className="footnote">
                Health data is pulled from <code>/health</code> on page load when available.
              </p>
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
