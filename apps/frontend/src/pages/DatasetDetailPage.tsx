import { Link, useParams } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";

import { datasetsApi } from "../api/endpoints";
import type { FrameKind } from "../api/types";

export default function DatasetDetailPage() {
  const { datasetId = "" } = useParams();
  const { data, isLoading, error } = useQuery({
    queryKey: ["dataset", datasetId],
    queryFn: () => datasetsApi.get(datasetId),
    enabled: !!datasetId,
  });

  if (isLoading) return <p>Loading...</p>;
  if (error || !data) return <p style={{ color: "#f28b82" }}>Not found.</p>;

  const grouped = groupByFamily(data.frames.map((f) => f.kind));

  return (
    <section>
      <p>
        <Link to="/datasets">&larr; back to datasets</Link>
      </p>
      <h2 style={{ fontFamily: "monospace" }}>{data.dataset_id.slice(0, 16)}...</h2>
      <dl style={dlStyle}>
        <dt>Name</dt>
        <dd>{data.name ?? "-"}</dd>
        <dt>Fingerprint</dt>
        <dd style={mono}>{data.fingerprint}</dd>
        <dt>Created</dt>
        <dd>{new Date(data.created_at).toLocaleString()}</dd>
      </dl>

      <h3>Frames ({data.frames.length})</h3>
      <p style={{ color: "#9aa0a6", fontSize: 13 }}>
        Grouped by family: exogenous drivers, agent micro-data, creative flighting, targets.
      </p>

      {Object.entries(grouped).map(([family, kinds]) => (
        <div key={family} style={{ marginTop: 14 }}>
          <h4 style={{ margin: "0 0 6px", color: "#c1c1c1", fontSize: 14 }}>{family}</h4>
          <table style={{ borderCollapse: "collapse", width: "100%" }}>
            <thead>
              <tr style={{ textAlign: "left", borderBottom: "1px solid #333" }}>
                <th style={{ padding: "6px 8px" }}>Kind</th>
                <th style={{ padding: "6px 8px" }}>Rows</th>
                <th style={{ padding: "6px 8px" }}>Object key</th>
              </tr>
            </thead>
            <tbody>
              {data.frames
                .filter((f) => kinds.includes(f.kind))
                .map((f) => (
                  <tr key={f.kind} style={{ borderBottom: "1px solid #222" }}>
                    <td style={{ padding: "6px 8px" }}>
                      <code>{f.kind}</code>
                    </td>
                    <td style={{ padding: "6px 8px" }}>{f.n_rows.toLocaleString()}</td>
                    <td style={{ padding: "6px 8px", fontFamily: "monospace", fontSize: 12 }}>
                      {f.object_key}
                    </td>
                  </tr>
                ))}
            </tbody>
          </table>
        </div>
      ))}
    </section>
  );
}

function groupByFamily(kinds: FrameKind[]): Record<string, FrameKind[]> {
  const out: Record<string, FrameKind[]> = {
    "Exogenous drivers": [],
    "Agents": [],
    "Creative": [],
    "Targets": [],
  };
  for (const k of kinds) {
    if (k === "spend" || k === "price" || k === "macro") out["Exogenous drivers"].push(k);
    else if (k === "agents" || k.startsWith("agent_")) out["Agents"].push(k);
    else if (k === "creative_flighting") out["Creative"].push(k);
    else out["Targets"].push(k);
  }
  return Object.fromEntries(Object.entries(out).filter(([, v]) => v.length > 0));
}

const dlStyle: React.CSSProperties = {
  display: "grid",
  gridTemplateColumns: "140px 1fr",
  gap: "4px 12px",
  marginTop: 12,
};
const mono: React.CSSProperties = { fontFamily: "monospace", fontSize: 13 };
