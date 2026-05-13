function getLlmStateLabel(health, result) {
  const modelUsed = result?.explanation?.llm_model_used;

  if (modelUsed) {
    return modelUsed;
  }

  if (health?.services?.llm) {
    return health.services.llm;
  }

  return "Awaiting backend response";
}

export default function StatusBoard({ health, result, mode }) {
  const healthOk = health?.status === "ok";
  const modelState = getLlmStateLabel(health, result);
  const predictionCount = result?.top_sections?.length || 0;
  const retrievalCount = result?.retrieved_sections?.length || 0;

  return (
    <section className="status-board">
      <article className="panel panel-trace status-card">
        <p className="section-kicker">Backend</p>
        <h3>{healthOk ? "Connected" : "Unavailable"}</h3>
        <p className="footnote">
          API health is read from <code>/health</code> on page load.
        </p>
      </article>

      <article className="panel panel-explanation status-card">
        <p className="section-kicker">Explanation engine</p>
        <h3>{modelState}</h3>
        <p className="footnote">
          Full mode uses the explainer. Fast mode skips it entirely.
        </p>
      </article>

      <article className="panel panel-predictions status-card">
        <p className="section-kicker">Latest run</p>
        <h3>
          {predictionCount} section{predictionCount === 1 ? "" : "s"}
        </h3>
        <p className="footnote">
          {retrievalCount} retrieved references in {mode === "full" ? "full" : "fast"} mode.
        </p>
      </article>
    </section>
  );
}
