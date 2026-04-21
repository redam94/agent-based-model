import { useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { optimizationsApi } from "../api/endpoints";
import { ApiError } from "../api/client";
import type { OptimizationMode } from "../api/types";
import DeferredBanner from "../components/DeferredBanner";
import StatusBadge from "../components/StatusBadge";
import AllocationBarChart, {
  fixtureAllocation,
} from "../components/charts/AllocationBarChart";
import AllocationTable from "../components/charts/AllocationTable";

const KPI_OPTIONS = [
  "total_sales",
  "average_awareness",
  "final_period_share",
  "brand_sales",
];

/**
 * Optimizations page. The backend endpoint is real (POST enqueues arq,
 * GET returns info + artifact keys). Submit validates ``n_alloc == n_channels``
 * server-side; the UI surfaces the 422 detail so the mismatch is obvious.
 *
 * When an optimization is ``completed``, the page fetches
 * ``GET /optimizations/{id}`` and walks its artifact keys. The allocation
 * bar chart is real-data-first, fixture-fallback.
 */
export default function OptimizationsPage() {
  const qc = useQueryClient();
  const { data: opts } = useQuery({
    queryKey: ["optimizations"],
    queryFn: optimizationsApi.list,
    refetchInterval: 5_000,
  });

  const submit = useMutation({
    mutationFn: optimizationsApi.create,
    onSuccess: () => qc.invalidateQueries({ queryKey: ["optimizations"] }),
  });

  const [optId, setOptId] = useState("opt-1");
  const [datasetId, setDatasetId] = useState("");
  const [configId, setConfigId] = useState("");
  const [calibrationId, setCalibrationId] = useState("");
  const [kpi, setKpi] = useState<string>(KPI_OPTIONS[0]);
  const [mode, setMode] = useState<OptimizationMode>("best_mean");
  const [totalBudget, setTotalBudget] = useState(100);
  const [nAlloc, setNAlloc] = useState(1);

  return (
    <section>
      <h2>Optimizations</h2>
      <p style={{ color: "#9aa0a6", fontSize: 13, marginTop: -8 }}>
        Budget allocation under the posterior. <strong>Best-mean</strong> (T5.9a) maximises
        E[KPI]; <strong>robust-minimax</strong> (T5.9b, deferred) maximises min-over-NROY KPI.
        Submit requires a posterior.parquet under <code>calibrations/&#123;id&#125;/</code>;{" "}
        <code>n_alloc</code> must equal the config&apos;s channel count.
      </p>

      <div style={formStyle}>
        <label style={fieldStyle}>
          <span style={labelStyle}>Optimization ID (slug)</span>
          <input
            type="text"
            value={optId}
            onChange={(e) => setOptId(e.target.value)}
            placeholder="opt-1"
            pattern="[A-Za-z0-9_.\-]+"
            style={inputStyle}
            required
          />
        </label>
        <label style={fieldStyle}>
          <span style={labelStyle}>Dataset ID (64-hex)</span>
          <input
            type="text"
            value={datasetId}
            onChange={(e) => setDatasetId(e.target.value)}
            pattern="[0-9a-f]{64}"
            style={inputStyle}
            required
          />
        </label>
        <label style={fieldStyle}>
          <span style={labelStyle}>Config ID (64-hex)</span>
          <input
            type="text"
            value={configId}
            onChange={(e) => setConfigId(e.target.value)}
            pattern="[0-9a-f]{64}"
            style={inputStyle}
            required
          />
        </label>
        <label style={fieldStyle}>
          <span style={labelStyle}>Calibration ID</span>
          <input
            type="text"
            value={calibrationId}
            onChange={(e) => setCalibrationId(e.target.value)}
            placeholder="cal-abc"
            style={inputStyle}
            required
          />
        </label>
        <label style={fieldStyle}>
          <span style={labelStyle}>KPI</span>
          <select value={kpi} onChange={(e) => setKpi(e.target.value)} style={inputStyle}>
            {KPI_OPTIONS.map((k) => (
              <option key={k} value={k}>{k}</option>
            ))}
          </select>
        </label>
        <fieldset style={{ border: "1px solid #333", borderRadius: 4, padding: "8px 12px" }}>
          <legend style={labelStyle}>Mode</legend>
          <label style={{ marginRight: 16 }}>
            <input
              type="radio"
              name="mode"
              checked={mode === "best_mean"}
              onChange={() => setMode("best_mean")}
            />{" "}
            best-mean
          </label>
          <label>
            <input
              type="radio"
              name="mode"
              checked={mode === "robust_minimax"}
              onChange={() => setMode("robust_minimax")}
            />{" "}
            robust-minimax <em style={{ color: "#7a7a7a" }}>(T5.9b deferred)</em>
          </label>
        </fieldset>
        <label style={fieldStyle}>
          <span style={labelStyle}>Total budget</span>
          <input
            type="number"
            min={0}
            step="0.1"
            value={totalBudget}
            onChange={(e) => setTotalBudget(Number(e.target.value))}
            style={inputStyle}
          />
        </label>
        <label style={fieldStyle}>
          <span style={labelStyle}>Allocation cells (must equal n_channels)</span>
          <input
            type="number"
            min={1}
            max={64}
            value={nAlloc}
            onChange={(e) => setNAlloc(Number(e.target.value))}
            style={inputStyle}
          />
        </label>
        <button
          type="button"
          onClick={() =>
            submit.mutate({
              optimization_id: optId,
              dataset_id: datasetId,
              config_id: configId,
              calibration_id: calibrationId,
              kpi,
              mode,
              total_budget: totalBudget,
              n_alloc: nAlloc,
            })
          }
          disabled={!datasetId || !configId || !calibrationId || submit.isPending}
          style={buttonStyle}
        >
          {submit.isPending ? "Submitting..." : "Run optimization"}
        </button>
        {submit.error instanceof ApiError && submit.error.status === 422 && (
          <aside style={errStyle}>
            <strong style={{ color: "#fdd663" }}>Validation failed (422):</strong>
            <pre style={{ whiteSpace: "pre-wrap", margin: "4px 0 0", fontSize: 12 }}>
              {JSON.stringify(submit.error.body, null, 2)}
            </pre>
          </aside>
        )}
        {submit.error && !(submit.error instanceof ApiError) && (
          <DeferredBanner error={submit.error} />
        )}
        {submit.error instanceof ApiError && submit.error.status !== 422 && (
          <DeferredBanner error={submit.error} />
        )}
        {submit.data && (
          <aside style={okStyle}>
            Submitted <code>{submit.data.optimization_id}</code> ({submit.data.status})
            {submit.data.deduplicated ? " - deduplicated" : ""}
          </aside>
        )}
      </div>

      <h3 style={{ marginTop: 28 }}>All optimizations</h3>
      {opts && opts.length === 0 && (
        <p style={{ color: "#9aa0a6" }}>None yet. Submit one above.</p>
      )}
      {opts && opts.length > 0 && (
        <table style={{ width: "100%", borderCollapse: "collapse" }}>
          <thead>
            <tr style={{ textAlign: "left", borderBottom: "1px solid #333" }}>
              <th style={{ padding: "6px 8px" }}>ID</th>
              <th style={{ padding: "6px 8px" }}>Status</th>
              <th style={{ padding: "6px 8px" }}>Mode</th>
              <th style={{ padding: "6px 8px" }}>Calibration</th>
              <th style={{ padding: "6px 8px" }}>Created</th>
            </tr>
          </thead>
          <tbody>
            {opts.map((o) => (
              <tr key={o.optimization_id} style={{ borderBottom: "1px solid #222" }}>
                <td style={{ padding: "6px 8px" }}>
                  <Link to={`/optimizations?select=${encodeURIComponent(o.optimization_id)}`}
                    replace>
                    <code>{o.optimization_id}</code>
                  </Link>
                </td>
                <td style={{ padding: "6px 8px" }}>
                  <StatusBadge status={o.status as never} />
                </td>
                <td style={{ padding: "6px 8px", fontFamily: "monospace", fontSize: 13 }}>{o.mode}</td>
                <td style={{ padding: "6px 8px", fontFamily: "monospace", fontSize: 13 }}>
                  {o.calibration_id}
                </td>
                <td style={{ padding: "6px 8px" }}>
                  {new Date(o.created_at).toLocaleString()}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}

      <OptimizationDetail />
    </section>
  );
}

function OptimizationDetail() {
  const [params] = useSearchParams();
  const selected = params.get("select");
  const { data: info } = useQuery({
    queryKey: ["optimization", selected],
    queryFn: () => (selected ? optimizationsApi.get(selected) : null),
    enabled: !!selected,
    refetchInterval: (q) =>
      q.state.data && ["completed", "failed", "cancelled"].includes(q.state.data.status)
        ? false
        : 3000,
  });

  if (!selected) {
    return (
      <section style={{ marginTop: 28 }}>
        <h3>Allocation chart</h3>
        <p style={{ color: "#9aa0a6", fontSize: 13 }}>
          Select an optimization above to see its real allocation. Fixture data shown below as
          a pattern preview.
        </p>
        <AllocationBarChart cells={fixtureAllocation} />
      </section>
    );
  }

  return (
    <section style={{ marginTop: 28 }}>
      <h3>Detail: <code>{selected}</code></h3>
      {!info && <p>Loading...</p>}
      {info && (
        <>
          <dl style={dlStyle}>
            <dt>Status</dt>
            <dd><StatusBadge status={info.status as never} /></dd>
            <dt>Mode</dt>
            <dd>{info.mode}</dd>
            <dt>KPI</dt>
            <dd>{info.kpi}</dd>
            <dt>Budget</dt>
            <dd>{info.total_budget.toFixed(2)} across {info.n_alloc} cells</dd>
            <dt>Created</dt>
            <dd>{new Date(info.created_at).toLocaleString()}</dd>
            {info.completed_at && (<>
              <dt>Completed</dt>
              <dd>{new Date(info.completed_at).toLocaleString()}</dd>
            </>)}
            {info.error && (<>
              <dt>Error</dt>
              <dd style={{ color: "#f28b82" }}>{info.error}</dd>
            </>)}
          </dl>
          {info.status === "completed" ? (
            <>
              <h4 style={{ marginTop: 16 }}>Allocation</h4>
              <AllocationTable
                optimizationId={info.optimization_id}
                totalBudget={info.total_budget}
              />
            </>
          ) : (
            <p style={{ color: "#9aa0a6", fontSize: 13, marginTop: 16 }}>
              Allocation artifact available when status=completed. Currently {info.status}.
            </p>
          )}
        </>
      )}
    </section>
  );
}

const formStyle: React.CSSProperties = {
  display: "grid",
  gap: 12,
  maxWidth: 640,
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
const errStyle: React.CSSProperties = {
  padding: 10,
  background: "#3a2f1f",
  border: "1px solid #5a4a23",
  borderRadius: 4,
  fontSize: 13,
  color: "#fdd663",
};
const okStyle: React.CSSProperties = {
  padding: 10,
  background: "#1f2a1f",
  border: "1px solid #2f4a2f",
  borderRadius: 4,
  fontSize: 13,
  color: "#c8e6c9",
};
const dlStyle: React.CSSProperties = {
  display: "grid",
  gridTemplateColumns: "140px 1fr",
  gap: "4px 12px",
  marginTop: 12,
};
