function scoreWidth(confidence) {
  return `${Math.round((confidence || 0) * 100)}%`;
}

export default function PredictionResults({ result }) {
  const topPredictions = result.predictions.filter((item) => item.predicted);

  return (
    <section className="panel panel-predictions">
      <div className="section-heading">
        <div>
          <p className="section-kicker">Output</p>
          <h2>Predicted IPC sections</h2>
        </div>
      </div>

      {result.top_sections.length ? (
        <div className="pill-row" style={{ marginBottom: "16px" }}>
          {result.top_sections.map((section) => (
            <span key={section} className="pill">
              IPC {section}
            </span>
          ))}
        </div>
      ) : (
        <p className="muted">No sections crossed the selected threshold.</p>
      )}

      <div className="prediction-list">
        {topPredictions.map((prediction) => (
          <article key={prediction.section} className="prediction-card highlight">
            <div className="card-head">
              <div>
                <h3>
                  IPC {prediction.section}: {prediction.title}
                </h3>
                <div className="tag-row">
                  <span className="mini-pill">{prediction.severity}</span>
                  <span className="mini-pill">
                    {prediction.cognizable ? "Cognizable" : "Non-cognizable"}
                  </span>
                  <span className="mini-pill">
                    {prediction.bailable ? "Bailable" : "Non-bailable"}
                  </span>
                </div>
              </div>
              <div className="confidence">{Math.round(prediction.confidence * 100)}%</div>
            </div>
            <div className="score-bar">
              <div className="score-fill" style={{ width: scoreWidth(prediction.confidence) }} />
            </div>
          </article>
        ))}
      </div>
    </section>
  );
}
