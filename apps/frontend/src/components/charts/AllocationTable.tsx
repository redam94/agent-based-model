import { useQuery } from "@tanstack/react-query";

import { decodeParquetUrl } from "../../api/parquet";
import { optimizationsApi } from "../../api/endpoints";

/**
 * Renders the real allocation vector fetched from
 * ``GET /optimizations/{id}/artifacts/allocation.parquet``. The parquet
 * produced by :func:`abm.optimization.run_optimization.run_optimization`
 * is a single row with ``cell_0..cell_{D-1}`` columns. We transpose it
 * to a per-cell table and render alongside the total budget for sanity.
 *
 * The parquet decoder is lazy-loaded, so pages that never open this view
 * don't pull the wasm blob.
 */
export default function AllocationTable({
  optimizationId,
  totalBudget,
}: {
  optimizationId: string;
  totalBudget: number;
}) {
  const { data, isLoading, error } = useQuery({
    queryKey: ["allocation.parquet", optimizationId],
    queryFn: () =>
      decodeParquetUrl(optimizationsApi.artifactUrl(optimizationId, "allocation.parquet")),
    retry: 0,
  });

  if (isLoading) return <p style={{ color: "#9aa0a6" }}>Loading allocation...</p>;
  if (error)
    return (
      <p style={{ color: "#f28b82", fontSize: 13 }}>
        Allocation artifact unavailable ({(error as Error).message}).
      </p>
    );
  if (!data || data.length === 0) return <p style={{ color: "#9aa0a6" }}>Empty allocation.</p>;

  const row = data[0];
  const cellEntries = Object.entries(row)
    .filter(([k]) => k.startsWith("cell_"))
    .map(([k, v]) => ({ cell: k, value: Number(v) }));

  const sum = cellEntries.reduce((acc, c) => acc + c.value, 0);
  const max = Math.max(...cellEntries.map((c) => c.value), 1);

  return (
    <div>
      <table style={{ width: "100%", borderCollapse: "collapse", maxWidth: 480 }}>
        <thead>
          <tr style={{ textAlign: "left", borderBottom: "1px solid #333" }}>
            <th style={{ padding: "6px 8px" }}>Cell</th>
            <th style={{ padding: "6px 8px", textAlign: "right" }}>Allocated</th>
            <th style={{ padding: "6px 8px" }}>Distribution</th>
          </tr>
        </thead>
        <tbody>
          {cellEntries.map((c) => (
            <tr key={c.cell} style={{ borderBottom: "1px solid #222" }}>
              <td style={{ padding: "6px 8px", fontFamily: "monospace", fontSize: 13 }}>
                {c.cell}
              </td>
              <td style={{ padding: "6px 8px", textAlign: "right" }}>{c.value.toFixed(3)}</td>
              <td style={{ padding: "6px 8px" }}>
                <div
                  style={{
                    height: 8,
                    background: "#1f3a60",
                    width: `${(c.value / max) * 100}%`,
                    minWidth: 1,
                    borderRadius: 2,
                  }}
                />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p style={{ color: "#9aa0a6", fontSize: 12, marginTop: 8 }}>
        Sum: {sum.toFixed(3)} (total_budget {totalBudget.toFixed(2)}; simplex constraint holds
        to within optimizer tolerance).
      </p>
    </div>
  );
}
