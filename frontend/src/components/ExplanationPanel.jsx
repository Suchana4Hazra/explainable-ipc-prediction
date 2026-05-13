function cleanExplanationText(text) {
  if (!text) {
    return "";
  }

  return text.replace(/\*\*/g, "").trim();
}

export default function ExplanationPanel({ explanation }) {
  if (!explanation) {
    return (
      <section className="panel panel-explanation">
        <div className="section-heading">
          <div>
            <p className="section-kicker">Reasoning</p>
            <h2>Explanation</h2>
          </div>
        </div>
        <p className="muted">
          No explanation payload returned. Run the full pipeline or enable explanation generation.
        </p>
      </section>
    );
  }

  const entries = Object.entries(explanation.per_section || {});

  return (
    <section className="panel panel-explanation">
      <div className="section-heading">
        <div>
          <p className="section-kicker">Reasoning</p>
          <h2>Explanation</h2>
        </div>
      </div>
      <p className="footnote">
        Model used: <strong>{explanation.llm_model_used}</strong>
      </p>

      <div className="helper" style={{ marginTop: "16px" }}>
        {cleanExplanationText(explanation.full_text)}
      </div>

      {entries.length ? (
        <div className="section-list" style={{ marginTop: "16px" }}>
          {entries.map(([section, text]) => (
            <article key={section} className="section-card">
              <div className="card-head">
                <h4>IPC {section}</h4>
              </div>
              <p>{cleanExplanationText(text)}</p>
            </article>
          ))}
        </div>
      ) : null}

      {explanation.keywords_highlighted?.length ? (
        <>
          <h3 style={{ marginTop: "18px" }}>Keywords echoed in reasoning</h3>
          <div className="tag-row">
            {explanation.keywords_highlighted.map((keyword) => (
              <span key={keyword} className="mini-pill">
                {keyword}
              </span>
            ))}
          </div>
        </>
      ) : null}

      {explanation.supporting_cases?.length ? (
        <>
          <h3 style={{ marginTop: "18px" }}>Supporting cases</h3>
          <div className="supporting-case-grid">
            {explanation.supporting_cases.map((item) => (
              <article key={item} className="supporting-case-card">
                <strong>{item}</strong>
                <p>
                  This precedent was surfaced by the retriever as contextual support for the
                  explanation. Cross-check the facts and final disposition before treating it as a
                  persuasive parallel.
                </p>
              </article>
            ))}
          </div>
        </>
      ) : null}
    </section>
  );
}
