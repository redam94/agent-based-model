import { useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { scenariosApi } from "../api/endpoints";
import { ApiError } from "../api/client";
import SupportDistanceBadge, {
  computeFakeClass,
  supportNarrative,
  type SupportClass,
} from "../components/SupportDistanceBadge";

export default function ScenariosPage() {
  const qc = useQueryClient();
  const { data: scenarios } = useQuery({
    queryKey: ["scenarios"],
    queryFn: scenariosApi.list,
  });

  const submit = useMutation({
    mutationFn: scenariosApi.create,
    onSuccess: () => qc.invalidateQueries({ queryKey: ["scenarios"] }),
  });

  const [scenarioId, setScenarioId] = useState("scn-1");
  const [description, setDescription] = useState("");
  const [channels, setChannels] = useState<{ name: string; multiplier: number }[]>([
    { name: "tv", multiplier: 1.3 },
    { name: "digital", multiplier: 1.0 },
  ]);
  const [acknowledged, setAcknowledged] = useState(false);

  const peak = useMemo(
    () => Math.max(1.0, ...channels.map((c) => c.multiplier || 1.0)),
    [channels],
  );
  const supportClass: SupportClass = computeFakeClass(peak);
  const extrapolating = supportClass === "extrapolation";
  const blocked = extrapolating && !acknowledged;

  return (
    <section>
      <h2>Scenarios</h2>
      <p style={{ color: "#9aa0a6", fontSize: 13, marginTop: -8 }}>
        Per-channel spend multipliers applied on top of the baseline dataset. The{" "}
        <strong>support-distance badge</strong> classifies the scenario against the training
        envelope; extrapolations block submit unless explicitly acknowledged.
      </p>

      <div style={formStyle}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <strong>Support distance</strong>
          <SupportDistanceBadge cls={supportClass} />
        </div>
        <p style={{ color: "#9aa0a6", fontSize: 12, margin: 0 }}>
          {supportNarrative(supportClass)}
        </p>

        <label style={fieldStyle}>
          <span style={labelStyle}>Scenario ID</span>
          <input
            type="text"
            value={scenarioId}
            onChange={(e) => setScenarioId(e.target.value)}
            pattern="[A-Za-z0-9_.\-]+"
            style={inputStyle}
            required
          />
        </label>
        <label style={fieldStyle}>
          <span style={labelStyle}>Description</span>
          <input
            type="text"
            value={description}
            onChange={(e) => setDescription(e.target.value)}
            style={inputStyle}
          />
        </label>

        <div>
          <span style={labelStyle}>Spend multipliers (per channel)</span>
          <div style={{ display: "grid", gap: 4, marginTop: 4 }}>
            {channels.map((c, i) => (
              <div key={i} style={{ display: "grid", gridTemplateColumns: "1fr 120px 60px", gap: 6 }}>
                <input
                  type="text"
                  value={c.name}
                  onChange={(e) => {
                    const next = [...channels];
                    next[i] = { ...c, name: e.target.value };
                    setChannels(next);
                  }}
                  placeholder="channel name"
                  style={inputStyle}
                />
                <input
                  type="number"
                  min={0}
                  step="0.05"
                  value={c.multiplier}
                  onChange={(e) => {
                    const next = [...channels];
                    next[i] = { ...c, multiplier: Number(e.target.value) };
                    setChannels(next);
                  }}
                  style={inputStyle}
                />
                <button
                  type="button"
                  onClick={() => setChannels(channels.filter((_, j) => j !== i))}
                  style={{
                    background: "#2a1a1a", color: "#f28b82", border: "1px solid #5a2323",
                    borderRadius: 4, fontSize: 12,
                  }}
                >
                  remove
                </button>
              </div>
            ))}
            <button
              type="button"
              onClick={() => setChannels([...channels, { name: "", multiplier: 1.0 }])}
              style={{
                background: "#1a2a1a", color: "#c8e6c9", border: "1px solid #2f4a2f",
                borderRadius: 4, padding: "4px 10px", fontSize: 12, justifySelf: "start",
              }}
            >
              + add channel
            </button>
          </div>
        </div>

        {extrapolating && (
          <label
            style={{
              display: "flex", alignItems: "center", gap: 8, padding: "8px 10px",
              background: "#2a1a1a", border: "1px solid #5a2323", borderRadius: 4,
              fontSize: 13, color: "#f9c9c6",
            }}
          >
            <input
              type="checkbox"
              checked={acknowledged}
              onChange={(e) => setAcknowledged(e.target.checked)}
            />
            I acknowledge this scenario extrapolates beyond the calibration envelope. KPIs are
            non-falsifiable.
          </label>
        )}

        <button
          type="button"
          onClick={() => {
            const multipliers = Object.fromEntries(
              channels.filter((c) => c.name.trim()).map((c) => [c.name.trim(), c.multiplier]),
            );
            submit.mutate({
              scenario_id: scenarioId,
              description,
              spend_multipliers: multipliers,
              acknowledged_extrapolation: acknowledged,
            });
          }}
          disabled={blocked || submit.isPending}
          style={{
            ...buttonStyle,
            opacity: blocked ? 0.5 : 1,
            cursor: blocked ? "not-allowed" : "pointer",
          }}
        >
          {submit.isPending ? "Submitting..." : "Create scenario"}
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
            Created <code>{submit.data.scenario_id}</code> - support class{" "}
            {submit.data.support_class}
          </aside>
        )}
      </div>

      <h3 style={{ marginTop: 28 }}>All scenarios</h3>
      {scenarios && scenarios.length === 0 && (
        <p style={{ color: "#9aa0a6" }}>None yet.</p>
      )}
      {scenarios && scenarios.length > 0 && (
        <ul style={{ paddingLeft: 16 }}>
          {scenarios.map((s) => (
            <li key={s.scenario_id}>
              <code>{s.scenario_id}</code>{" "}
              <SupportDistanceBadge cls={s.support_class as SupportClass} />{" "}
              <span style={{ color: "#7a7a7a", fontSize: 12 }}>
                {new Date(s.created_at).toLocaleString()}
              </span>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

const formStyle: React.CSSProperties = {
  display: "grid", gap: 12, maxWidth: 640, padding: 16,
  border: "1px solid #333", borderRadius: 8, marginTop: 12,
};
const fieldStyle: React.CSSProperties = { display: "grid", gap: 4 };
const labelStyle: React.CSSProperties = { fontSize: 12, color: "#9aa0a6" };
const inputStyle: React.CSSProperties = {
  padding: "6px 8px", background: "#111", color: "#eee",
  border: "1px solid #333", borderRadius: 4, fontSize: 14,
};
const buttonStyle: React.CSSProperties = {
  padding: "8px 16px", background: "#1f3a60", color: "#f5f5f5",
  border: "1px solid #2a5088", borderRadius: 4, fontSize: 14, fontWeight: 500,
};
const errStyle: React.CSSProperties = {
  padding: 10, background: "#2a1a1a", border: "1px solid #5a2323",
  borderRadius: 4, fontSize: 13, color: "#f9c9c6",
};
const okStyle: React.CSSProperties = {
  padding: 10, background: "#1f2a1f", border: "1px solid #2f4a2f",
  borderRadius: 4, fontSize: 13, color: "#c8e6c9",
};
