import { Link } from "react-router-dom";

/**
 * Runs are deterministic single-seed simulations; any scalar surfaced here is
 * NOT an uncertainty-aware estimate. The load-bearing "no naked point estimate"
 * invariant for calibrated KPIs lives on Calibrations / Scenarios.
 */
export default function SingleSeedDisclaimer() {
  return (
    <aside
      style={{
        marginTop: 12,
        padding: "8px 12px",
        background: "#1a1f28",
        border: "1px solid #2a3a50",
        borderLeft: "3px solid #8ab4f8",
        borderRadius: 4,
        fontSize: 13,
        color: "#c1c1c1",
      }}
      role="note"
    >
      <strong style={{ color: "#8ab4f8" }}>Single seed.</strong> Metrics on this page come from
      one deterministic simulation. For posterior-averaged KPIs and NROY bounds, see{" "}
      <Link to="/calibrations">Calibrations</Link>.
    </aside>
  );
}
