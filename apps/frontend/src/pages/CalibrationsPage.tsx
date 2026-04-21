import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { calibrationsApi, configsApi, datasetsApi } from "../api/endpoints";
import DeferredBanner from "../components/DeferredBanner";
import NroyShrinkageChart, {
  fixtureNroyShrinkage,
} from "../components/charts/NroyShrinkageChart";

/**
 * Calibrations drive the uncertainty-aware parts of the product: HM + SBI +
 * HMC produce posteriors + NROY sets. The submit flow currently returns 501
 * because the backend task registration is deferred to P3. The *page* is
 * useful now for reviewing the visualization pattern -- one signature chart
 * per page, rendered off fixture data until the endpoint ships.
 */
export default function CalibrationsPage() {
  const qc = useQueryClient();
  const { data: datasets } = useQuery({ queryKey: ["datasets"], queryFn: datasetsApi.list });
  const { data: configs } = useQuery({ queryKey: ["configs"], queryFn: configsApi.list });
  const { data: calibrations } = useQuery({
    queryKey: ["calibrations"],
    queryFn: calibrationsApi.list,
  });

  const submit = useMutation({
    mutationFn: calibrationsApi.create,
    onSuccess: () => qc.invalidateQueries({ queryKey: ["calibrations"] }),
  });

  const [calibrationId, setCalibrationId] = useState("cal-1");
  const [datasetId, setDatasetId] = useState("");
  const [configId, setConfigId] = useState("");
  const [nWaves, setNWaves] = useState(5);

  return (
    <section>
      <h2>Calibrations</h2>
      <p style={{ color: "#9aa0a6", fontSize: 13, marginTop: -8 }}>
        History matching + SBI + HMC. Produces a posterior + NROY set; validation gates decide
        whether it&apos;s publishable. Submit endpoint is 501 today -- form works, banner surfaces
        the deferred phase.
      </p>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          submit.mutate({
            calibration_id: calibrationId,
            dataset_id: datasetId,
            config_id: configId,
            n_waves: nWaves,
          });
        }}
        style={formStyle}
      >
        <label style={fieldStyle}>
          <span style={labelStyle}>Calibration ID</span>
          <input
            type="text"
            value={calibrationId}
            onChange={(e) => setCalibrationId(e.target.value)}
            pattern="[A-Za-z0-9_.\-]+"
            style={inputStyle}
            required
          />
        </label>
        <label style={fieldStyle}>
          <span style={labelStyle}>Dataset</span>
          <select value={datasetId} onChange={(e) => setDatasetId(e.target.value)} style={inputStyle} required>
            <option value="">-- select --</option>
            {datasets?.map((d) => (
              <option key={d.dataset_id} value={d.dataset_id}>
                {d.name ?? d.dataset_id.slice(0, 12)}
              </option>
            ))}
          </select>
        </label>
        <label style={fieldStyle}>
          <span style={labelStyle}>Config</span>
          <select value={configId} onChange={(e) => setConfigId(e.target.value)} style={inputStyle} required>
            <option value="">-- select --</option>
            {configs?.map((c) => (
              <option key={c.config_id} value={c.config_id}>
                {c.name ?? c.config_id.slice(0, 12)}
              </option>
            ))}
          </select>
        </label>
        <label style={fieldStyle}>
          <span style={labelStyle}>HM waves</span>
          <input
            type="number"
            min={1}
            max={10}
            value={nWaves}
            onChange={(e) => setNWaves(Number(e.target.value))}
            style={inputStyle}
          />
        </label>
        <button type="submit" disabled={submit.isPending} style={buttonStyle}>
          {submit.isPending ? "Submitting..." : "Start calibration"}
        </button>
        <DeferredBanner error={submit.error} />
      </form>

      <h3 style={{ marginTop: 28 }}>Signature chart (preview)</h3>
      <p style={{ color: "#9aa0a6", fontSize: 13 }}>
        NROY fraction across waves -- fixture data. The endpoint delivering real per-wave NROY
        stats lands with T3.25 wire-up; this chart will read it without code changes beyond the
        prop source.
      </p>
      <NroyShrinkageChart waves={fixtureNroyShrinkage} />

      <h3 style={{ marginTop: 28 }}>All calibrations</h3>
      {calibrations && calibrations.length === 0 && (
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
