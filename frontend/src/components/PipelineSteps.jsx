export default function PipelineSteps({ result, health }) {
  return (
    <section className="pipeline-layout">
      <div className="panel panel-trace panel-compact">
        <div className="section-heading">
          <div>
            <p className="section-kicker">Trace</p>
            <h2>Pipeline trace</h2>
          </div>
        </div>
        <div className="key-value">
          <div className="kv-item">
            <span>Original Length</span>
            <strong>{result.preprocessing.original_length} tokens</strong>
          </div>
          <div className="kv-item">
            <span>Cleaned Length</span>
            <strong>{result.preprocessing.cleaned_length} tokens</strong>
          </div>
          <div className="kv-item">
            <span>Embedding Model</span>
            <strong>{result.embedding.model}</strong>
          </div>
          <div className="kv-item">
            <span>Embedding Size</span>
            <strong>{result.embedding.dimension}</strong>
          </div>
        </div>

        {result.preprocessing.keywords_found?.length ? (
          <>
            <h3 style={{ marginTop: "18px" }}>Keywords</h3>
            <div className="tag-row">
              {result.preprocessing.keywords_found.map((keyword) => (
                <span key={keyword} className="mini-pill mini-pill-trace">
                  {keyword}
                </span>
              ))}
            </div>
          </>
        ) : null}
      </div>

      <div className="panel panel-context panel-wide">
        <div className="section-heading">
          <div>
            <p className="section-kicker">Legal context</p>
            <h2>Retrieved sections and similar cases</h2>
          </div>
        </div>

        <div className="section-list">
          {result.retrieved_sections.map((section) => (
            <article key={section.section} className="section-card context-card">
              <div className="card-head">
                <div>
                  <h4>
                    IPC {section.section}: {section.title}
                  </h4>
                  <div className="tag-row">
                    <span className="mini-pill mini-pill-context">
                      {Math.round(section.similarity_score * 100)}% match
                    </span>
                    <span className="mini-pill mini-pill-context">
                      {section.cognizable ? "Cognizable" : "Non-cognizable"}
                    </span>
                    <span className="mini-pill mini-pill-context">
                      {section.bailable ? "Bailable" : "Non-bailable"}
                    </span>
                  </div>
                </div>
              </div>
              <p>{section.description}</p>
            </article>
          ))}
        </div>

        {result.similar_cases?.length ? (
          <>
            <h3 style={{ marginTop: "18px" }}>Similar cases</h3>
            <p className="footnote" style={{ marginBottom: "12px" }}>
              These are the closest retrieved precedents. Use them as supporting references, not as
              final authority, because similarity does not guarantee the same legal outcome.
            </p>
            <div className="case-list">
              {result.similar_cases.map((item) => (
                <article key={item.case_id} className="case-card support-card">
                  <div className="card-head">
                    <div>
                      <h4>{item.case_id || "Unlabeled case"}</h4>
                      <div className="tag-row">
                        <span className="mini-pill mini-pill-support">
                          {item.court || "Court unknown"}
                        </span>
                        <span className="mini-pill mini-pill-support">
                          {item.year || "Year unknown"}
                        </span>
                        <span className="mini-pill mini-pill-support">
                          {Math.round(item.similarity_score * 100)}% similarity
                        </span>
                      </div>
                    </div>
                  </div>
                  <p>{item.narrative_snippet}</p>
                  <p className="support-note">
                    Retrieved because the fact pattern overlaps with this FIR. Review the cited IPC
                    sections and outcome before relying on it as support.
                  </p>
                  {item.ipc_sections?.length ? (
                    <div className="tag-row">
                      {item.ipc_sections.map((sectionCode) => (
                        <span key={`${item.case_id}-${sectionCode}`} className="mini-pill mini-pill-support">
                          IPC {sectionCode}
                        </span>
                      ))}
                    </div>
                  ) : null}
                </article>
              ))}
            </div>
          </>
        ) : null}

        {health?.services ? (
          <>
            <h3 style={{ marginTop: "18px" }}>Backend services</h3>
            <div className="tag-row">
              {Object.entries(health.services).map(([key, value]) => (
                <span key={key} className="mini-pill mini-pill-trace">
                  {key}: {value}
                </span>
              ))}
            </div>
          </>
        ) : null}
      </div>
    </section>
  );
}
