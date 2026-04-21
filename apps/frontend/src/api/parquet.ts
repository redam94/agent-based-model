/**
 * Parquet decoding via parquet-wasm + apache-arrow.
 *
 * Bytes flow: backend streams ``application/x-parquet`` from
 * ``GET /runs/{id}/artifacts/{name}`` (or studies / optimizations keys);
 * ``readParquet`` gives us an Arrow table inside the WASM memory; we
 * ``intoIPCStream`` the table out, then ``tableFromIPC`` reparses into a
 * plain JS Arrow Table whose rows are safe to use in React state.
 *
 * The WASM init is lazy + memoized: the ~400KB .wasm blob is only pulled
 * the first time a caller actually needs to decode parquet, so pages that
 * never open an artifact preview don't pay the cost.
 */

import { tableFromIPC, type Table } from "apache-arrow";

type WasmModule = typeof import("parquet-wasm");

let wasmPromise: Promise<WasmModule> | null = null;

async function loadWasm(): Promise<WasmModule> {
  if (!wasmPromise) {
    wasmPromise = import("parquet-wasm").then(async (mod) => {
      // parquet-wasm's ESM entry auto-initialises; nothing else to do.
      return mod;
    });
  }
  return wasmPromise;
}

/** Decode parquet bytes into an Arrow Table. */
export async function decodeParquet(bytes: Uint8Array): Promise<Table> {
  const wasm = await loadWasm();
  const wasmTable = wasm.readParquet(bytes);
  const ipcBytes = wasmTable.intoIPCStream();
  return tableFromIPC(ipcBytes);
}

/**
 * Decode to a row-oriented array. Handy for rendering small tables; for
 * large ones prefer ``decodeParquet`` + column iteration.
 */
export async function decodeParquetRows(
  bytes: Uint8Array,
): Promise<Array<Record<string, unknown>>> {
  const table = await decodeParquet(bytes);
  return table.toArray().map((row) => (row as unknown as Record<string, unknown>));
}

/** Fetch a run artifact by (run_id, name) and decode parquet rows. */
export async function fetchArtifactRows(
  runId: string, name: string,
): Promise<Array<Record<string, unknown>>> {
  const res = await fetch(`/api/runs/${runId}/artifacts/${name}`);
  if (!res.ok) throw new Error(`artifact fetch failed: ${res.status}`);
  const bytes = new Uint8Array(await res.arrayBuffer());
  return decodeParquetRows(bytes);
}

/**
 * Optimizations don't go through ``/runs``; the object-store paths are
 * ``optimizations/{id}/allocation.parquet`` etc. Since the backend doesn't
 * expose a generic artifact-by-key fetcher for optimizations yet, we
 * fetch through ``/optimizations/{id}/artifact/{name}`` if it lands, or
 * fall back to a temporary inline proxy. For now the caller supplies a
 * full fetchable URL; wiring a dedicated endpoint is follow-up.
 */
export async function decodeParquetUrl(
  url: string,
): Promise<Array<Record<string, unknown>>> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url} -> ${res.status}`);
  const bytes = new Uint8Array(await res.arrayBuffer());
  return decodeParquetRows(bytes);
}
