import type { RunStatus } from "../api/types";

const COLOURS: Record<RunStatus, { bg: string; fg: string }> = {
  queued: { bg: "#2a2a2a", fg: "#c1c1c1" },
  running: { bg: "#1f3a60", fg: "#8ab4f8" },
  completed: { bg: "#1e3a2b", fg: "#81c995" },
  failed: { bg: "#3a1f1f", fg: "#f28b82" },
  cancelled: { bg: "#3a2f1f", fg: "#fdd663" },
};

export default function StatusBadge({ status }: { status: RunStatus }) {
  const c = COLOURS[status];
  return (
    <span
      style={{
        display: "inline-block",
        padding: "2px 8px",
        borderRadius: 10,
        background: c.bg,
        color: c.fg,
        fontSize: 12,
        fontWeight: 500,
        letterSpacing: 0.3,
        textTransform: "uppercase",
      }}
    >
      {status}
    </span>
  );
}
