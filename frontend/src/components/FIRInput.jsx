export default function FIRInput({
  form,
  setForm,
  mode,
  setMode,
  loading,
  onSubmit,
  onReset,
  error
}) {
  function updateField(key, value) {
    setForm((current) => ({
      ...current,
      [key]: value
    }));
  }

  return (
    <form onSubmit={onSubmit}>
      <div className="section-heading">
        <div>
          <p className="section-kicker">Intake</p>
          <h2>Case input</h2>
        </div>
      </div>
      <p className="footnote" style={{ marginBottom: "16px" }}>
        Paste the incident narrative, then choose whether you want a quick prediction pass or the
        full explanation flow.
      </p>

      <div className="field">
        <label htmlFor="fir-text">FIR Narrative</label>
        <textarea
          id="fir-text"
          value={form.text}
          onChange={(event) => updateField("text", event.target.value)}
          placeholder="Paste the FIR narrative or complaint text here."
        />
      </div>

      <div className="toggle-row">
        <button
          type="button"
          className={`mode-chip ${mode === "fast" ? "active" : ""}`}
          onClick={() => setMode("fast")}
        >
          Fast pipeline
        </button>
        <button
          type="button"
          className={`mode-chip ${mode === "full" ? "active" : ""}`}
          onClick={() => setMode("full")}
        >
          Full pipeline
        </button>
      </div>

      <div className="control-grid">
        <div className="field">
          <label htmlFor="top-k">Top K Retrieval</label>
          <input
            id="top-k"
            type="number"
            min="1"
            max="20"
            value={form.top_k}
            onChange={(event) => updateField("top_k", event.target.value)}
          />
        </div>

        <div className="field">
          <label htmlFor="threshold">Threshold</label>
          <input
            id="threshold"
            type="number"
            step="0.01"
            min="0.1"
            max="0.99"
            value={form.threshold}
            onChange={(event) => updateField("threshold", event.target.value)}
          />
        </div>
      </div>

      <div className="field">
        <label htmlFor="include-explanation">Explanation Setting</label>
        <select
          id="include-explanation"
          value={String(form.include_explanation)}
          onChange={(event) => updateField("include_explanation", event.target.value === "true")}
          disabled={mode !== "full"}
        >
          <option value="true">Generate explanation</option>
          <option value="false">Skip explanation text</option>
        </select>
      </div>

      <div className="action-row">
        <button className="primary-button" type="submit" disabled={loading}>
          {loading ? "Generating output..." : "Generate output"}
        </button>
        <button className="secondary-button" type="button" onClick={onReset} disabled={loading}>
          Reset
        </button>
      </div>

      <div className="helper">
        <strong>Fast mode:</strong> runs retrieval and prediction only for quicker review.
        <br />
        <strong>Full mode:</strong> adds explanation generation and shows which model produced it.
      </div>

      {error ? <div className="error-box">{error}</div> : null}
    </form>
  );
}
