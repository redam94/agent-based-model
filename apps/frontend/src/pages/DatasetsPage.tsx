import { useState } from "react";
import { Link } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { datasetsApi } from "../api/endpoints";
import { ApiError } from "../api/client";
import UploadPicker from "../components/UploadPicker";

export default function DatasetsPage() {
  const qc = useQueryClient();
  const { data, isLoading, error } = useQuery({
    queryKey: ["datasets"],
    queryFn: datasetsApi.list,
  });

  const upload = useMutation({
    mutationFn: ({ files, name }: { files: File[]; name?: string }) =>
      datasetsApi.upload(files, name),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["datasets"] }),
  });

  const [name, setName] = useState("");
  const [files, setFiles] = useState<File[]>([]);

  return (
    <section>
      <h2>Datasets</h2>
      <p style={{ color: "#9aa0a6", fontSize: 13, marginTop: -8 }}>
        Upload tabular frames (parquet; filename =&gt; frame kind, e.g. <code>spend.parquet</code>).
        Fingerprint is computed server-side.
      </p>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          if (!files.length) return;
          upload.mutate(
            { files, name: name || undefined },
            { onSuccess: () => { setFiles([]); setName(""); } },
          );
        }}
        style={formStyle}
      >
        <label style={fieldStyle}>
          <span style={labelStyle}>Name (optional)</span>
          <input
            type="text"
            value={name}
            onChange={(e) => setName(e.target.value)}
            style={inputStyle}
            placeholder="my-dataset"
          />
        </label>

        <UploadPicker
          accept=".parquet,.pq"
          files={files}
          onChange={setFiles}
          label="Parquet frames"
          hint="One file per frame kind"
        />

        <button type="submit" disabled={!files.length || upload.isPending} style={buttonStyle}>
          {upload.isPending ? "Uploading..." : `Upload ${files.length || ""} file(s)`}
        </button>

        {upload.error instanceof ApiError && (
          <ErrorBlock err={upload.error} />
        )}
        {upload.data && (
          <aside style={successStyle}>
            Uploaded dataset{" "}
            <Link to={`/datasets/${upload.data.dataset_id}`}>
              <code>{upload.data.dataset_id.slice(0, 12)}...</code>
            </Link>{" "}
            (fingerprint <code>{upload.data.fingerprint.slice(0, 12)}</code>)
          </aside>
        )}
      </form>

      <h3 style={{ marginTop: 28 }}>All datasets</h3>
      {isLoading && <p>Loading...</p>}
      {error && <p style={{ color: "#f28b82" }}>Failed to load datasets.</p>}
      {data && data.length === 0 && <p style={{ color: "#9aa0a6" }}>None yet.</p>}
      {data && data.length > 0 && (
        <table style={{ width: "100%", borderCollapse: "collapse" }}>
          <thead>
            <tr style={{ textAlign: "left", borderBottom: "1px solid #333" }}>
              <th style={{ padding: "8px" }}>ID</th>
              <th style={{ padding: "8px" }}>Name</th>
              <th style={{ padding: "8px" }}>Frames</th>
              <th style={{ padding: "8px" }}>Created</th>
            </tr>
          </thead>
          <tbody>
            {data.map((d) => (
              <tr key={d.dataset_id} style={{ borderBottom: "1px solid #222" }}>
                <td style={{ padding: "8px", fontFamily: "monospace" }}>
                  <Link to={`/datasets/${d.dataset_id}`}>{d.dataset_id.slice(0, 12)}...</Link>
                </td>
                <td style={{ padding: "8px" }}>{d.name ?? "-"}</td>
                <td style={{ padding: "8px" }}>{d.n_frames}</td>
                <td style={{ padding: "8px" }}>{new Date(d.created_at).toLocaleString()}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}

function ErrorBlock({ err }: { err: ApiError }) {
  return (
    <aside
      style={{
        marginTop: 8,
        padding: 10,
        border: "1px solid #5a2323",
        background: "#1e0f0f",
        borderRadius: 4,
        fontSize: 13,
      }}
    >
      <strong style={{ color: "#f28b82" }}>Upload failed ({err.status}).</strong>
      <pre style={{ whiteSpace: "pre-wrap", margin: "6px 0 0", color: "#f9c9c6" }}>
        {JSON.stringify(err.body, null, 2)}
      </pre>
    </aside>
  );
}

const formStyle: React.CSSProperties = {
  display: "grid",
  gap: 12,
  maxWidth: 560,
  padding: 16,
  border: "1px solid #333",
  borderRadius: 8,
  marginTop: 12,
};
const fieldStyle: React.CSSProperties = { display: "grid", gap: 4 };
const labelStyle: React.CSSProperties = { fontSize: 12, color: "#9aa0a6" };
const inputStyle: React.CSSProperties = {
  padding: "6px 8px",
  background: "#111",
  color: "#eee",
  border: "1px solid #333",
  borderRadius: 4,
  fontSize: 14,
};
const buttonStyle: React.CSSProperties = {
  padding: "8px 16px",
  background: "#1f3a60",
  color: "#f5f5f5",
  border: "1px solid #2a5088",
  borderRadius: 4,
  fontSize: 14,
  fontWeight: 500,
};
const successStyle: React.CSSProperties = {
  padding: 10,
  background: "#1f2a1f",
  border: "1px solid #2f4a2f",
  borderRadius: 4,
  fontSize: 13,
  color: "#c8e6c9",
};
