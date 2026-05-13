export default function PunishmentTable({ punishments }) {
  return (
    <section className="panel panel-punishments">
      <div className="section-heading">
        <div>
          <p className="section-kicker">Sentencing</p>
          <h2>Punishments</h2>
        </div>
      </div>
      {punishments?.length ? (
        <div className="punishment-list">
          {punishments.map((item) => (
            <article key={item.section} className="punishment-card">
              <div className="card-head">
                <div>
                  <h3>
                    IPC {item.section}: {item.title}
                  </h3>
                  <span className="mini-pill">{item.severity}</span>
                </div>
                {item.bns_equivalent ? <div className="mini-pill">{item.bns_equivalent}</div> : null}
              </div>
              <p>{item.punishment}</p>
            </article>
          ))}
        </div>
      ) : (
        <p className="muted">No punishment data was returned for the predicted sections.</p>
      )}
    </section>
  );
}
