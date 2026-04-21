import { useEffect, useRef, useState } from "react";

import type { ProgressEvent } from "./types";
import { eventSourceUrl } from "./client";

export type SseStatus = "idle" | "connecting" | "open" | "closed" | "error";

/**
 * Subscribe to `/runs/:id/events` SSE. Returns the latest ProgressEvent, the
 * full ordered history, and connection status. Closes the stream when the
 * run transitions to a terminal state -- the caller signals this via
 * `enabled=false`.
 */
export function useRunEvents(runId: string | null, enabled: boolean) {
  const [events, setEvents] = useState<ProgressEvent[]>([]);
  const [status, setStatus] = useState<SseStatus>("idle");
  const esRef = useRef<EventSource | null>(null);

  useEffect(() => {
    if (!runId || !enabled) return;

    setStatus("connecting");
    const es = new EventSource(eventSourceUrl(`/runs/${runId}/events`));
    esRef.current = es;

    es.onopen = () => setStatus("open");
    es.onerror = () => setStatus("error");
    es.onmessage = (ev) => {
      try {
        const parsed = JSON.parse(ev.data) as ProgressEvent;
        setEvents((prev) => [...prev, parsed]);
      } catch {
        /* malformed frame -- skip */
      }
    };

    return () => {
      es.close();
      esRef.current = null;
      setStatus("closed");
    };
  }, [runId, enabled]);

  const latest = events.length > 0 ? events[events.length - 1] : null;
  return { events, latest, status };
}
