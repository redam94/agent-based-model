import { useState } from "react";
import { Link } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { configsApi, datasetsApi, runsApi } from "../api/endpoints";
import { ApiError } from "../api/client";
import type { RunSummary } from "../api/types";
import StatusBadge from "../components/StatusBadge";

export default function RunsPage() {
  const qc = useQueryClient();
  const { data: runs, isLoading } = useQuery({
    queryKey: ["runs"],
    queryFn: runsApi.list,
    refetchInterval: 5_000,
  });

  const submit = useMutation({
    mutationFn: runsApi.submit,
    onSuccess: () => qc.invalidateQueries({ queryKey: ["runs"] }),
  });

  return (
    <section>
      <h2>Runs</h2>
      <p style={{ color: "#9aa0a6", fontSize: 13, marginTop: -8 }}>
        A run is a single-seed deterministic kernel simulation. For uncertainty-aware views
        (posterior, NROY, calibration gates) see <Link to="/calibrations">Calibrations</Link>.
      </p>

      <SubmitForm onSubmit={(body) => submit.mutate(body)} pending={submit.isPending} />
      {submit.error && (
        <p style={{ color: "#f28b82" }}>
          Submit failed: {submit.error instanceof ApiError ? submit.error.message : String(submit.error)}
        </p>
      )}

      <h3 style={{ marginTop: 32 }}>Recent runs</h3>
      {isLoading && <p>Loading...</p>}
      {runs && runs.length === 0 && <p style={{ color: "#9aa0a6" }}>No runs yet.</p>}
      {runs && runs.length > 0 && <RunsTable runs={runs} />}
    </section>
  );
}

function RunsTable({ runs }: { runs: RunSummary[] }) {
  return (
    <table style={{ width: "100%", borderCollapse: "collapse" }}>
      <thead>
        <tr style={{ textAlign: "left", borderBottom: "1px solid #333" }}>
          <th style={{ padding: "8px" }}>Run ID</th>
          <th style={{ padding: "8px" }}>Status</th>
          <th style={{ padding: "8px" }}>Dataset</th>
          <th style={{ padding: "8px" }}>Config</th>
          <th style={{ padding: "8px" }}>Created</th>
        </tr>
      </thead>
      <tbody>
        {runs.map((r) => (
          <tr key={r.run_id} style={{ borderBottom: "1px solid #222" }}>
            <td style={{ padding: "8px", fontFamily: "monospace" }}>
              <Link to={`/runs/${r.run_id}`}>{r.run_id.slice(0, 12)}...</Link>
            </td>
            <td style={{ padding: "8px" }}>
              <StatusBadge status={r.status} />
            </td>
            <td style={{ padding: "8px", fontFamily: "monospace" }}>
              {r.dataset_id.slice(0, 10)}
            </td>
            <td style={{ padding: "8px", fontFamily: "monospace" }}>
              {r.config_id.slice(0, 10)}
            </td>
            <td style={{ padding: "8px" }}>{new Date(r.created_at).toLocaleString()}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function SubmitForm({
  onSubmit,
  pending,
}: {
  onSubmit: (body: { dataset_id: string; config_id: string; seed: number; label?: string }) => void;
  pending: boolean;
}) {
  const { data: datasets } = useQuery({ queryKey: ["datasets"], queryFn: datasetsApi.list });
  const { data: configs } = useQuery({ queryKey: ["configs"], queryFn: configsApi.list });

  const [datasetId, setDatasetId] = useState("");
  const [configId, setConfigId] = useState("");
  const [seed, setSeed] = useState(0);
  const [label, setLabel] = useState("");

  const canSubmit = datasetId && configId && !pending;

  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        if (!canSubmit) return;
        onSubmit({
          dataset_id: datasetId,
          config_id: configId,
          seed,
          label: label || undefined,
        });
      }}
      style={{
        display: "grid",
        gap: 12,
        maxWidth: 560,
        padding: 16,
        border: "1px solid #333",
        borderRadius: 8,
        marginTop: 16,
      }}
    >
      <label style={{ display: "grid", gap: 4 }}>
        <span style={{ fontSize: 12, color: "#9aa0a6" }}>Dataset</span>
        <select
          value={datasetId}
          onChange={(e) => setDatasetId(e.target.value)}
          style={inputStyle}
          required
        >
          <option value="">-- select --</option>
          {datasets?.map((d) => (
            <option key={d.dataset_id} value={d.dataset_id}>
              {d.name ?? d.dataset_id.slice(0, 12)}
            </option>
          ))}
        </select>
      </label>

      <label style={{ display: "grid", gap: 4 }}>
        <span style={{ fontSize: 12, color: "#9aa0a6" }}>Config</span>
        <select
          value={configId}
          onChange={(e) => setConfigId(e.target.value)}
          style={inputStyle}
          required
        >
          <option value="">-- select --</option>
          {configs?.map((c) => (
            <option key={c.config_id} value={c.config_id}>
              {c.name ?? c.config_id.slice(0, 12)}
            </option>
          ))}
        </select>
      </label>

      <label style={{ display: "grid", gap: 4 }}>
        <span style={{ fontSize: 12, color: "#9aa0a6" }}>Seed</span>
        <input
          type="number"
          min={0}
          value={seed}
          onChange={(e) => setSeed(Number(e.target.value))}
          style={inputStyle}
          required
        />
      </label>

      <label style={{ display: "grid", gap: 4 }}>
        <span style={{ fontSize: 12, color: "#9aa0a6" }}>Label (optional)</span>
        <input
          type="text"
          value={label}
          onChange={(e) => setLabel(e.target.value)}
          style={inputStyle}
        />
      </label>

      <button type="submit" disabled={!canSubmit} style={buttonStyle}>
        {pending ? "Submitting..." : "Submit run"}
      </button>
    </form>
  );
}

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
