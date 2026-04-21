/**
 * Thin fetch wrapper. All frontend requests go through `/api/*`, which Vite
 * dev-proxies to the FastAPI backend on port 8000. In production the same
 * prefix is served by the reverse proxy in front of both apps.
 */

const BASE = "/api";

export class ApiError extends Error {
  readonly status: number;
  readonly body: unknown;

  constructor(status: number, body: unknown, message: string) {
    super(message);
    this.status = status;
    this.body = body;
  }

  /**
   * Many endpoints are 501 stubs. The backend returns
   * `{detail: {resource, deferred_to_phase}}` in that case; the UI surfaces
   * the phase rather than pretending the submit worked.
   */
  deferredToPhase(): string | null {
    if (this.status !== 501) return null;
    const body = this.body as { detail?: { deferred_to_phase?: string } } | null;
    return body?.detail?.deferred_to_phase ?? null;
  }
}

async function request<T>(
  path: string,
  init: RequestInit & { json?: unknown } = {},
): Promise<T> {
  const { json, headers, ...rest } = init;
  const res = await fetch(`${BASE}${path}`, {
    ...rest,
    headers: {
      Accept: "application/json",
      ...(json !== undefined ? { "Content-Type": "application/json" } : {}),
      ...headers,
    },
    body: json !== undefined ? JSON.stringify(json) : rest.body,
  });

  if (!res.ok) {
    let body: unknown = null;
    try {
      body = await res.json();
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(res.status, body, `${rest.method ?? "GET"} ${path} -> ${res.status}`);
  }

  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

async function postForm<T>(path: string, form: FormData): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    method: "POST",
    body: form,
    headers: { Accept: "application/json" },
  });
  if (!res.ok) {
    let body: unknown = null;
    try {
      body = await res.json();
    } catch {
      /* non-JSON */
    }
    throw new ApiError(res.status, body, `POST ${path} -> ${res.status}`);
  }
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

export const api = {
  get: <T>(path: string) => request<T>(path),
  post: <T>(path: string, json?: unknown) => request<T>(path, { method: "POST", json }),
  postForm,
};

export function eventSourceUrl(path: string): string {
  return `${BASE}${path}`;
}
