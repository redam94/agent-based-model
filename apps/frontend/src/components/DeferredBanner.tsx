import type { ApiError } from "../api/client";

/**
 * Shows a friendly "endpoint not wired yet" banner when a mutation comes
 * back 501 with `{detail: {deferred_to_phase: "Pn"}}`. Pages use this for
 * scenario/calibration/optimization/study submits that the backend has not
 * implemented. On non-501 errors the banner collapses to a regular error.
 */
export default function DeferredBanner({ error }: { error: unknown }) {
  const apiErr = error as ApiError | undefined;
  if (!apiErr) return null;

  const phase = typeof apiErr.deferredToPhase === "function" ? apiErr.deferredToPhase() : null;

  if (phase) {
    return (
      <aside
        style={{
          marginTop: 12,
          padding: "10px 12px",
          background: "#1f2a1f",
          border: "1px solid #2f4a2f",
          borderLeft: "3px solid #81c995",
          borderRadius: 4,
          fontSize: 13,
          color: "#c8e6c9",
        }}
        role="status"
      >
        <strong>Backend endpoint deferred to {phase}.</strong> The form submitted correctly; the
        handler returned 501 because the worker task behind it is not wired yet. UI will work
        without changes once the endpoint ships.
      </aside>
    );
  }

  return (
    <aside
      style={{
        marginTop: 12,
        padding: "10px 12px",
        background: "#2a1a1a",
        border: "1px solid #5a2323",
        borderLeft: "3px solid #f28b82",
        borderRadius: 4,
        fontSize: 13,
        color: "#f9c9c6",
      }}
      role="alert"
    >
      <strong>Request failed.</strong>{" "}
      {(apiErr.message ?? String(apiErr))}
    </aside>
  );
}
