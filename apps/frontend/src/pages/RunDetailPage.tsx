import { useParams, Link } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { runsApi } from "../api/endpoints";
import { useRunEvents } from "../api/useEventSource";
import StatusBadge from "../components/StatusBadge";
import ProgressBar from "../components/ProgressBar";
import SingleSeedDisclaimer from "../components/SingleSeedDisclaimer";

const TERMINAL = new Set(["completed", "failed", "cancelled"]);

export default function RunDetailPage() {
  const { runId = "" } = useParams();
  const qc = useQueryClient();

  const { data: run, isLoading, error } = useQuery({
    queryKey: ["run", runId],
    queryFn: () => runsApi.get(runId),
    enabled: !!runId,
    refetchInterval: (q) => {
      const status = q.state.data?.status;
      return status && TERMINAL.has(status) ? false : 2000;
    },
  });

  const cancel = useMutation({
    mutationFn: () => runsApi.cancel(runId),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["run", runId] }),
  });

  const streamEnabled = !!run && !TERMINAL.has(run.status);
  const { events, latest, status: sseStatus } = useRunEvents(runId, streamEnabled);

  if (isLoading) return <p>Loading...</p>;
  if (error || !run) return <p style={{ color: "#f28b82" }}>Run not found.</p>;

  return (
    <section>
      <p>
        <Link to="/runs">&larr; back to runs</Link>
      </p>

      <header style={{ display: "flex", alignItems: "baseline", gap: 16 }}>
        <h2 style={{ margin: 0, fontFamily: "monospace" }}>{run.run_id.slice(0, 16)}...</h2>
        <StatusBadge status={run.status} />
      </header>

      <SingleSeedDisclaimer />

      <dl style={dlStyle}>
        <dt>Dataset</dt>
        <dd style={mono}>{run.dataset_id}</dd>
        <dt>Config</dt>
        <dd style={mono}>{run.config_id}</dd>
        <dt>Seed</dt>
        <dd>{run.seed}</dd>
        <dt>Scenario</dt>
        <dd>{run.scenario_id ?? "-"}</dd>
        <dt>Created</dt>
        <dd>{new Date(run.created_at).toLocaleString()}</dd>
        <dt>Completed</dt>
        <dd>{run.completed_at ? new Date(run.completed_at).toLocaleString() : "-"}</dd>
      </dl>

      {run.error && (
        <div style={errorBox}>
          <strong>Error:</strong>
          <pre style={{ whiteSpace: "pre-wrap", margin: "8px 0 0" }}>{run.error}</pre>
        </div>
      )}

      {!TERMINAL.has(run.status) && (
        <section style={{ marginTop: 24 }}>
          <h3>Progress</h3>
          {latest ? (
            <>
              <ProgressBar iteration={latest.iteration} total={latest.total} />
              <ProgressDetails
                phase={latest.phase}
                iteration={latest.iteration}
                total={latest.total}
                loss={latest.loss}
                etaSeconds={latest.eta_seconds}
              />
            </>
          ) : (
            <p style={{ color: "#9aa0a6" }}>
              Waiting for first progress event... (SSE: {sseStatus})
            </p>
          )}
          {events.length > 0 && (
            <details style={{ marginTop: 12 }}>
              <summary style={{ color: "#9aa0a6", cursor: "pointer" }}>
                Event log ({events.length})
              </summary>
              <ul style={{ fontFamily: "monospace", fontSize: 12, color: "#c1c1c1" }}>
                {events.slice(-20).map((e, i) => (
                  <li key={i}>
                    {e.phase} {e.iteration}/{e.total}
                    {e.loss !== null && e.loss !== undefined && ` loss=${e.loss.toFixed(4)}`}
                  </li>
                ))}
              </ul>
            </details>
          )}
          <button
            onClick={() => cancel.mutate()}
            disabled={cancel.isPending}
            style={cancelBtn}
          >
            {cancel.isPending ? "Cancelling..." : "Cancel run"}
          </button>
        </section>
      )}

      {run.status === "completed" && run.manifest && (
        <section style={{ marginTop: 24 }}>
          <h3>Artifacts</h3>
          <p style={{ color: "#9aa0a6", fontSize: 13 }}>
            Object store keys. Fetch via the backend or S3 directly.
          </p>
          <table style={{ borderCollapse: "collapse" }}>
            <tbody>
              {Object.entries(run.manifest.artifacts).map(([name, key]) => (
                <tr key={name}>
                  <td style={{ padding: "4px 12px 4px 0", fontWeight: 500 }}>{name}</td>
                  <td style={{ padding: "4px 0", fontFamily: "monospace", fontSize: 13 }}>{key}</td>
                </tr>
              ))}
            </tbody>
          </table>

          <h4 style={{ marginTop: 20 }}>Provenance</h4>
          <dl style={dlStyle}>
            <dt>Code version</dt>
            <dd style={mono}>{run.manifest.code_version}</dd>
            <dt>Dataset fingerprint</dt>
            <dd style={mono}>{run.manifest.dataset_fingerprint}</dd>
            <dt>Config fingerprint</dt>
            <dd style={mono}>{run.manifest.config_fingerprint}</dd>
            <dt>Kernel variant</dt>
            <dd>{run.manifest.kernel_variant ?? "default"}</dd>
          </dl>
        </section>
      )}
    </section>
  );
}

function ProgressDetails({
  phase,
  iteration,
  total,
  loss,
  etaSeconds,
}: {
  phase: string;
  iteration: number;
  total: number;
  loss?: number | null;
  etaSeconds?: number | null;
}) {
  return (
    <p style={{ color: "#c1c1c1", fontSize: 13, marginTop: 8 }}>
      <code>{phase}</code> - iter {iteration}/{total}
      {loss !== null && loss !== undefined && <> - loss {loss.toFixed(4)}</>}
      {etaSeconds !== null && etaSeconds !== undefined && <> - ETA {formatEta(etaSeconds)}</>}
    </p>
  );
}

function formatEta(seconds: number): string {
  if (seconds < 60) return `${seconds.toFixed(0)}s`;
  const m = Math.floor(seconds / 60);
  const s = Math.round(seconds % 60);
  return `${m}m ${s}s`;
}

const dlStyle: React.CSSProperties = {
  display: "grid",
  gridTemplateColumns: "160px 1fr",
  gap: "4px 12px",
  marginTop: 16,
};

const mono: React.CSSProperties = { fontFamily: "monospace", fontSize: 13 };

const errorBox: React.CSSProperties = {
  marginTop: 16,
  padding: 12,
  border: "1px solid #5a2323",
  background: "#1e0f0f",
  borderRadius: 6,
};

const cancelBtn: React.CSSProperties = {
  marginTop: 16,
  padding: "6px 12px",
  background: "#3a1f1f",
  color: "#f28b82",
  border: "1px solid #5a2323",
  borderRadius: 4,
  fontSize: 13,
};
