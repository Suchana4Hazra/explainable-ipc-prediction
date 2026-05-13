export default function QuickCaseLibrary({ cases, onSelect }) {
  return (
    <section className="panel panel-context panel-compact sample-library">
      <div className="section-heading">
        <div>
          <p className="section-kicker">Case Library</p>
          <h2>Quick test narratives</h2>
        </div>
      </div>

      <p className="footnote">
        Load a realistic FIR sample, adjust threshold or retrieval depth, and run the pipeline.
      </p>

      <div className="sample-list">
        {cases.map((item) => (
          <article key={item.id} className="sample-card">
            <div className="card-head">
              <div>
                <h3>{item.title}</h3>
                <div className="tag-row">
                  {item.sections.map((section) => (
                    <span key={`${item.id}-${section}`} className="mini-pill mini-pill-context">
                      IPC {section}
                    </span>
                  ))}
                </div>
              </div>
              <button type="button" className="secondary-button sample-button" onClick={() => onSelect(item)}>
                Load
              </button>
            </div>
            <p>{item.text}</p>
          </article>
        ))}
      </div>
    </section>
  );
}
