/**
 * The load-bearing UX invariant: every scenario has a support-distance class
 * ("in-sample", "interpolation", "extrapolation") computed against the
 * calibration's stored design matrix. Submit is blocked on "extrapolation"
 * unless explicitly acknowledged -- the backend contract already carries
 * `acknowledged_extrapolation`; the UI enforces it here.
 *
 * Backend status: the classifier exists (packages/abm/src/abm/validation/
 * support_distance.py, T4.11) but no GET endpoint yet exposes it. The page
 * currently uses `computeFakeClass` against user-entered spend magnitudes so
 * the gating logic is reviewable. Swap for a real endpoint call when it ships.
 */

export type SupportClass = "in_sample" | "interpolation" | "extrapolation" | "unknown";

const STYLES: Record<SupportClass, { bg: string; fg: string; label: string; narrative: string }> = {
  in_sample: {
    bg: "#1e3a2b",
    fg: "#81c995",
    label: "IN SAMPLE",
    narrative: "Scenario lies within observed training support. KPIs are defensible.",
  },
  interpolation: {
    bg: "#2a2f3a",
    fg: "#c1c1c1",
    label: "INTERPOLATION",
    narrative: "Scenario is inside the convex hull but sparsely observed. KPIs are suggestive.",
  },
  extrapolation: {
    bg: "#3a1f1f",
    fg: "#f28b82",
    label: "EXTRAPOLATION",
    narrative: "Scenario exceeds the design envelope. KPIs have no empirical support.",
  },
  unknown: {
    bg: "#2a2a2a",
    fg: "#c1c1c1",
    label: "UNKNOWN",
    narrative: "Classifier not available -- calibration not selected.",
  },
};

export default function SupportDistanceBadge({ cls }: { cls: SupportClass }) {
  const s = STYLES[cls];
  return (
    <span
      style={{
        display: "inline-block",
        padding: "2px 8px",
        borderRadius: 10,
        background: s.bg,
        color: s.fg,
        fontSize: 12,
        fontWeight: 500,
        letterSpacing: 0.3,
      }}
      title={s.narrative}
    >
      {s.label}
    </span>
  );
}

export function supportNarrative(cls: SupportClass): string {
  return STYLES[cls].narrative;
}

/**
 * Stand-in for the real classifier. Rule: if total spend > 150% of baseline,
 * "extrapolation"; if > 110%, "interpolation"; else "in_sample". Real
 * classifier uses Mahalanobis distance + quantile thresholds against the
 * stored spend design matrix (packages/abm/.../support_distance.py).
 */
export function computeFakeClass(spendMultiplier: number): SupportClass {
  if (spendMultiplier > 1.5) return "extrapolation";
  if (spendMultiplier > 1.1) return "interpolation";
  return "in_sample";
}
