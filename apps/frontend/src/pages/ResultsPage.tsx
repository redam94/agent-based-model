import { Link } from "react-router-dom";

export default function ResultsPage() {
  return (
    <section>
      <h2>Results explorer</h2>
      <aside
        style={{
          marginTop: 16,
          padding: "12px 14px",
          background: "#1a1f28",
          border: "1px solid #2a3a50",
          borderLeft: "3px solid #8ab4f8",
          borderRadius: 4,
          fontSize: 14,
          color: "#c1c1c1",
        }}
      >
        <strong style={{ color: "#8ab4f8" }}>Deferred.</strong> A cross-run results explorer
        (timeseries, funnel, geo Plotly + CSV/PNG export) needs an artifact-fetch API that
        streams parquet columns or exposes pre-aggregated JSON. That endpoint lands with the
        T6.11 backend work; the route is reserved here so linking is stable.
      </aside>
      <p style={{ color: "#9aa0a6", fontSize: 13, marginTop: 16 }}>
        Until then, per-run artifact keys are listed on the <Link to="/runs">Run detail</Link>{" "}
        page and can be fetched directly from the object store by code-version-aware consumers.
      </p>
    </section>
  );
}
