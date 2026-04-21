/**
 * Best-mean allocation + NROY worst-case bound overlay. The bar shows the
 * optimizer's chosen per-cell spend; the orange marker per cell shows the
 * worst-case KPI contribution across the NROY set at that allocation. Two
 * series side-by-side so "best mean" and "robust worst case" are literally
 * visible as separate numbers -- no naked point estimate.
 */

import Plot from "./Plot";

export interface AllocationCell {
  label: string;
  allocation: number;
  worst_case?: number | null;
}

export const fixtureAllocation: AllocationCell[] = [
  { label: "TV Q1", allocation: 12.5, worst_case: 8.1 },
  { label: "TV Q2", allocation: 18.0, worst_case: 11.2 },
  { label: "TV Q3", allocation: 22.3, worst_case: 14.6 },
  { label: "TV Q4", allocation: 30.1, worst_case: 19.0 },
  { label: "Digital Q1", allocation: 7.4, worst_case: 5.2 },
  { label: "Digital Q4", allocation: 9.7, worst_case: 6.8 },
];

export default function AllocationBarChart({ cells }: { cells: AllocationCell[] }) {
  const hasWorst = cells.some((c) => c.worst_case !== null && c.worst_case !== undefined);
  return (
    <Plot
      data={[
        {
          x: cells.map((c) => c.label),
          y: cells.map((c) => c.allocation),
          type: "bar",
          name: "Best mean allocation",
          marker: { color: "#8ab4f8" },
        },
        ...(hasWorst
          ? [
              {
                x: cells.map((c) => c.label),
                y: cells.map((c) => c.worst_case ?? null),
                type: "bar" as const,
                name: "NROY worst-case",
                marker: { color: "#fdd663" },
              },
            ]
          : []),
      ]}
      layout={{
        title: { text: "Allocation vs NROY worst-case", font: { color: "#eee" } },
        paper_bgcolor: "transparent",
        plot_bgcolor: "#0f0f10",
        font: { color: "#c1c1c1" },
        xaxis: { title: { text: "Cell" }, gridcolor: "#262626" },
        yaxis: { title: { text: "spend" }, gridcolor: "#262626" },
        barmode: "group",
        margin: { t: 40, r: 20, b: 60, l: 60 },
        height: 360,
        legend: { orientation: "h", y: -0.2 },
      }}
      useResizeHandler
      style={{ width: "100%" }}
      config={{ displayModeBar: false }}
    />
  );
}
