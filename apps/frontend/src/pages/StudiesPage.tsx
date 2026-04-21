import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { studiesApi } from "../api/endpoints";
import { ApiError } from "../api/client";
import type { StudyKind } from "../api/types";
import UqFanChart, { fixtureUq } from "../components/charts/UqFanChart";

const STUDY_DESCRIPTIONS: Record<StudyKind, string> = {
  sobol: "Sobol variance decomposition (Saltelli estimator) -- first-order + total effects.",
  morris: "Morris elementary effects -- cheap global screen.",
  lhs: "Latin hypercube sampler -- space-filling design for sweeps.",
  uq: "Posterior KPI fan chart + NROY overlay.",
  hm_wave: "Add one history matching wave to an existing calibration.",
  power: "Power curve for an effect size + sample size.",
  prior_sensitivity: "Prior-driven share: how much of the posterior is prior rather than data.",
};

export default function StudiesPage() {
  const qc = useQueryClient();
  const { data: studies } = useQuery({
    queryKey: ["studies"],
    queryFn: studiesApi.list,
  });

  const submit = useMutation({
    mutationFn: studiesApi.create,
    onSuccess: () => qc.invalidateQueries({ queryKey: ["studies"] }),
  });

  const [studyId, setStudyId] = useState("study-1");
  const [kind, setKind] = useState<StudyKind>("uq");
  const [calibrationId, setCalibrationId] = useState("");
  const [nSamples, setNSamples] = useState(256);

  return (
    <section>
      <h2>Studies</h2>
      <p style={{ color: "#9aa0a6", fontSize: 13, marginTop: -8 }}>
        Sensitivity, UQ, sweeps, HM waves, power, prior-sensitivity. Every posterior-based
        study overlays the <strong>NROY span</strong> so the reader sees two uncertainty sources:
        posterior (Bayesian) and NROY (history-matching).
      </p>

      <div style={formStyle}>
        <label style={fieldStyle}>
          <span style={labelStyle}>Study ID</span>
          <input
            type="text"
            value={studyId}
            onChange={(e) => setStudyId(e.target.value)}
            pattern="[A-Za-z0-9_.\-]+"
            style={inputStyle}
            required
          />
        </label>
        <label style={fieldStyle}>
          <span style={labelStyle}>Study type</span>
          <select value={kind} onChange={(e) => setKind(e.target.value as StudyKind)} style={inputStyle}>
            {Object.keys(STUDY_DESCRIPTIONS).map((k) => (
              <option key={k} value={k}>
                {k}
              </option>
            ))}
          </select>
        </label>
        <p style={{ fontSize: 12, color: "#9aa0a6", margin: 0 }}>{STUDY_DESCRIPTIONS[kind]}</p>

        <label style={fieldStyle}>
          <span style={labelStyle}>Calibration ID</span>
          <input
            type="text"
            value={calibrationId}
            onChange={(e) => setCalibrationId(e.target.value)}
            placeholder="cal-abc123"
            style={inputStyle}
          />
        </label>
        <label style={fieldStyle}>
          <span style={labelStyle}>Samples</span>
          <input
            type="number"
            min={16}
            max={8192}
            value={nSamples}
            onChange={(e) => setNSamples(Number(e.target.value))}
            style={inputStyle}
          />
        </label>
        <button
          type="button"
          onClick={() =>
            submit.mutate({
              study_id: studyId,
              kind,
              calibration_id: calibrationId,
              n_samples: nSamples,
            })
          }
          disabled={!calibrationId || submit.isPending}
          style={buttonStyle}
        >
          {submit.isPending ? "Launching..." : "Launch study"}
        </button>
        {submit.error instanceof ApiError && (
          <aside style={errStyle}>
            <strong>Submit failed ({submit.error.status}):</strong>
            <pre style={{ whiteSpace: "pre-wrap", margin: "4px 0 0", fontSize: 12 }}>
              {JSON.stringify(submit.error.body, null, 2)}
            </pre>
          </aside>
        )}
        {submit.data && (
          <aside style={okStyle}>
            Queued <code>{submit.data.study_id}</code> - status {submit.data.status}
          </aside>
        )}
      </div>

      <h3 style={{ marginTop: 28 }}>Signature chart (preview)</h3>
      <p style={{ color: "#9aa0a6", fontSize: 13 }}>
        UQ fan chart with NROY min/max overlay -- fixture data. Production wiring reads the
        study manifest&apos;s <code>fan_chart.parquet</code>.
      </p>
      <UqFanChart frame={fixtureUq} title="Total sales -- posterior + NROY" />

      <h3 style={{ marginTop: 28 }}>All studies</h3>
      {studies && studies.length === 0 && (
        <p style={{ color: "#9aa0a6" }}>None -- submit stub returns 501.</p>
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
  padding: 10, background: "#2a1a1a", border: "1px solid #5a2323",
  borderRadius: 4, fontSize: 13, color: "#f9c9c6",
};
const okStyle: React.CSSProperties = {
  padding: 10, background: "#1f2a1f", border: "1px solid #2f4a2f",
  borderRadius: 4, fontSize: 13, color: "#c8e6c9",
};
