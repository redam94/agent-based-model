import { useState } from "react";
import { Link } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { configsApi } from "../api/endpoints";
import { ApiError } from "../api/client";
import UploadPicker from "../components/UploadPicker";

export default function ConfigsPage() {
  const qc = useQueryClient();
  const { data, isLoading, error } = useQuery({
    queryKey: ["configs"],
    queryFn: configsApi.list,
  });

  const upload = useMutation({
    mutationFn: ({ files, name }: { files: File[]; name?: string }) =>
      configsApi.upload(files, name),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["configs"] }),
  });

  const [name, setName] = useState("");
  const [files, setFiles] = useState<File[]>([]);

  return (
    <section>
      <h2>Configs</h2>
      <p style={{ color: "#9aa0a6", fontSize: 13, marginTop: -8 }}>
        Upload YAML bundle -- one file per config model (e.g. <code>kernel.yaml</code>,{" "}
        <code>priors.yaml</code>). Each file is pydantic-validated; bundle fingerprint is emitted.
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
        <label style={{ display: "grid", gap: 4 }}>
          <span style={{ fontSize: 12, color: "#9aa0a6" }}>Name (optional)</span>
          <input
            type="text"
            value={name}
            onChange={(e) => setName(e.target.value)}
            style={inputStyle}
            placeholder="baseline-v1"
          />
        </label>

        <UploadPicker
          accept=".yaml,.yml"
          files={files}
          onChange={setFiles}
          label="YAML files"
          hint="kernel, priors, scenarios, ..."
        />

        <button type="submit" disabled={!files.length || upload.isPending} style={buttonStyle}>
          {upload.isPending ? "Uploading..." : `Upload ${files.length || ""} file(s)`}
        </button>

        {upload.error instanceof ApiError && (
          <aside style={errorStyle}>
            <strong style={{ color: "#f28b82" }}>Upload failed ({upload.error.status}).</strong>
            <pre style={{ whiteSpace: "pre-wrap", margin: "6px 0 0", color: "#f9c9c6" }}>
              {JSON.stringify(upload.error.body, null, 2)}
            </pre>
          </aside>
        )}
        {upload.data && (
          <aside style={successStyle}>
            Uploaded config{" "}
            <Link to={`/configs/${upload.data.config_id}`}>
              <code>{upload.data.config_id.slice(0, 12)}...</code>
            </Link>{" "}
            (fingerprint <code>{upload.data.fingerprint.slice(0, 12)}</code>)
          </aside>
        )}
      </form>

      <h3 style={{ marginTop: 28 }}>All configs</h3>
      {isLoading && <p>Loading...</p>}
      {error && <p style={{ color: "#f28b82" }}>Failed to load.</p>}
      {data && data.length === 0 && <p style={{ color: "#9aa0a6" }}>None yet.</p>}
      {data && data.length > 0 && (
        <ul style={{ paddingLeft: 16 }}>
          {data.map((c) => (
            <li key={c.config_id} style={{ marginBottom: 4 }}>
              <Link to={`/configs/${c.config_id}`}>
                <code>{c.config_id.slice(0, 12)}</code>
              </Link>{" "}
              - {c.name ?? "unnamed"} ({c.n_files} files,{" "}
              {new Date(c.created_at).toLocaleString()})
            </li>
          ))}
        </ul>
      )}
    </section>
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
const errorStyle: React.CSSProperties = {
  padding: 10,
  border: "1px solid #5a2323",
  background: "#1e0f0f",
  borderRadius: 4,
  fontSize: 13,
};
const successStyle: React.CSSProperties = {
  padding: 10,
  background: "#1f2a1f",
  border: "1px solid #2f4a2f",
  borderRadius: 4,
  fontSize: 13,
  color: "#c8e6c9",
};
