/**
 * UQ fan chart for a KPI timeseries. Shows median + symmetric quantile bands
 * (50% / 80% / 95%) from the posterior, optionally with NROY worst/best
 * overlay traces. The NROY overlay is what enforces the "NROY span always
 * shown alongside posterior" product rule from T6.10.
 */

import Plot from "./Plot";

export interface UqFrame {
  t: number[];
  median: number[];
  q05: number[];
  q25: number[];
  q75: number[];
  q95: number[];
  nroy_min?: number[];
  nroy_max?: number[];
}

export const fixtureUq: UqFrame = (() => {
  const t = Array.from({ length: 52 }, (_, i) => i);
  const base = t.map((x) => 100 + 20 * Math.sin(x / 8) + 0.4 * x);
  const spread = (amp: number) => base.map((b, i) => b + amp * (i / 52));
  return {
    t,
    median: base,
    q75: spread(6),
    q25: spread(-6),
    q95: spread(14),
    q05: spread(-14),
    nroy_min: spread(-24),
    nroy_max: spread(24),
  };
})();

export default function UqFanChart({ frame, title = "KPI fan chart" }: { frame: UqFrame; title?: string }) {
  const { t, median, q05, q25, q75, q95, nroy_min, nroy_max } = frame;
  return (
    <Plot
      data={[
        ...(nroy_max
          ? [
              {
                x: t,
                y: nroy_max,
                type: "scatter" as const,
                mode: "lines" as const,
                name: "NROY max",
                line: { color: "#f28b82", width: 1, dash: "dot" as const },
              },
            ]
          : []),
        ...(nroy_min
          ? [
              {
                x: t,
                y: nroy_min,
                type: "scatter" as const,
                mode: "lines" as const,
                name: "NROY min",
                line: { color: "#f28b82", width: 1, dash: "dot" as const },
              },
            ]
          : []),
        {
          x: t,
          y: q95,
          type: "scatter",
          mode: "lines",
          line: { width: 0 },
          showlegend: false,
          hoverinfo: "skip",
        },
        {
          x: t,
          y: q05,
          type: "scatter",
          mode: "lines",
          fill: "tonexty",
          fillcolor: "rgba(138, 180, 248, 0.12)",
          line: { width: 0 },
          name: "95% posterior",
        },
        {
          x: t,
          y: q75,
          type: "scatter",
          mode: "lines",
          line: { width: 0 },
          showlegend: false,
          hoverinfo: "skip",
        },
        {
          x: t,
          y: q25,
          type: "scatter",
          mode: "lines",
          fill: "tonexty",
          fillcolor: "rgba(138, 180, 248, 0.3)",
          line: { width: 0 },
          name: "50% posterior",
        },
        {
          x: t,
          y: median,
          type: "scatter",
          mode: "lines",
          line: { color: "#8ab4f8", width: 2 },
          name: "posterior median",
        },
      ]}
      layout={{
        title: { text: title, font: { color: "#eee" } },
        paper_bgcolor: "transparent",
        plot_bgcolor: "#0f0f10",
        font: { color: "#c1c1c1" },
        xaxis: { title: { text: "period" }, gridcolor: "#262626" },
        yaxis: { title: { text: "KPI" }, gridcolor: "#262626" },
        margin: { t: 40, r: 20, b: 40, l: 60 },
        height: 360,
        legend: { orientation: "h", y: -0.2 },
      }}
      useResizeHandler
      style={{ width: "100%" }}
      config={{ displayModeBar: false }}
    />
  );
}
