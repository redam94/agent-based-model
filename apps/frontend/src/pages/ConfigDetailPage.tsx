import { Link, useParams } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";

import { configsApi } from "../api/endpoints";

export default function ConfigDetailPage() {
  const { configId = "" } = useParams();
  const { data, isLoading, error } = useQuery({
    queryKey: ["config", configId],
    queryFn: () => configsApi.get(configId),
    enabled: !!configId,
  });

  if (isLoading) return <p>Loading...</p>;
  if (error || !data) return <p style={{ color: "#f28b82" }}>Not found.</p>;

  return (
    <section>
      <p>
        <Link to="/configs">&larr; back to configs</Link>
      </p>
      <h2 style={{ fontFamily: "monospace" }}>{data.config_id.slice(0, 16)}...</h2>
      <dl style={dlStyle}>
        <dt>Name</dt>
        <dd>{data.name ?? "-"}</dd>
        <dt>Fingerprint</dt>
        <dd style={mono}>{data.fingerprint}</dd>
        <dt>Created</dt>
        <dd>{new Date(data.created_at).toLocaleString()}</dd>
      </dl>

      <h3>Files ({data.files.length})</h3>
      <table style={{ borderCollapse: "collapse", width: "100%" }}>
        <thead>
          <tr style={{ textAlign: "left", borderBottom: "1px solid #333" }}>
            <th style={{ padding: "6px 8px" }}>Filename</th>
            <th style={{ padding: "6px 8px" }}>Size</th>
            <th style={{ padding: "6px 8px" }}>Object key</th>
          </tr>
        </thead>
        <tbody>
          {data.files.map((f) => (
            <tr key={f.filename} style={{ borderBottom: "1px solid #222" }}>
              <td style={{ padding: "6px 8px" }}>
                <code>{f.filename}</code>
              </td>
              <td style={{ padding: "6px 8px" }}>{(f.size_bytes / 1024).toFixed(1)} kB</td>
              <td style={{ padding: "6px 8px", fontFamily: "monospace", fontSize: 12 }}>
                {f.object_key}
              </td>
            </tr>
          ))}
        </tbody>
      </table>

      <p style={{ color: "#9aa0a6", fontSize: 13, marginTop: 16 }}>
        Per-file YAML viewer lands with a <code>GET /configs/&#123;id&#125;/files/&#123;name&#125;</code>{" "}
        endpoint. For now, configs are immutable once uploaded; fingerprint is the identity.
      </p>
    </section>
  );
}

const dlStyle: React.CSSProperties = {
  display: "grid",
  gridTemplateColumns: "140px 1fr",
  gap: "4px 12px",
  marginTop: 12,
};
const mono: React.CSSProperties = { fontFamily: "monospace", fontSize: 13 };
