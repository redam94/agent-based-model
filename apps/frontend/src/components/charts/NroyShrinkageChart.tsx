/**
 * NROY shrinkage across history-matching waves. Shows the fraction of the
 * prior volume that remains "not ruled out yet" after each wave's
 * implausibility cut. A healthy run halves NROY each wave for the first few
 * waves, then plateaus as the emulator reaches the posterior.
 *
 * Backend wiring: a `GET /calibrations/{id}/hm_waves` endpoint returning
 * `{wave, nroy_fraction, emin, emax}` would feed this directly. Until that
 * lands, the page renders this component with `fixtureNroyShrinkage` so the
 * visualization pattern is reviewable.
 */

import Plot from "./Plot";

export interface NroyWave {
  wave: number;
  nroy_fraction: number;
}

export const fixtureNroyShrinkage: NroyWave[] = [
  { wave: 0, nroy_fraction: 1.0 },
  { wave: 1, nroy_fraction: 0.42 },
  { wave: 2, nroy_fraction: 0.18 },
  { wave: 3, nroy_fraction: 0.09 },
  { wave: 4, nroy_fraction: 0.06 },
  { wave: 5, nroy_fraction: 0.055 },
];

export default function NroyShrinkageChart({ waves }: { waves: NroyWave[] }) {
  return (
    <Plot
      data={[
        {
          x: waves.map((w) => w.wave),
          y: waves.map((w) => w.nroy_fraction),
          type: "scatter",
          mode: "lines+markers",
          name: "NROY fraction",
          line: { color: "#8ab4f8", width: 2 },
          marker: { color: "#8ab4f8", size: 8 },
        },
      ]}
      layout={{
        title: { text: "NROY fraction by wave", font: { color: "#eee" } },
        paper_bgcolor: "transparent",
        plot_bgcolor: "#0f0f10",
        font: { color: "#c1c1c1" },
        xaxis: { title: { text: "Wave" }, gridcolor: "#262626" },
        yaxis: {
          title: { text: "fraction of prior volume" },
          type: "log",
          gridcolor: "#262626",
          range: [-2, 0],
        },
        margin: { t: 40, r: 20, b: 40, l: 60 },
        height: 320,
      }}
      useResizeHandler
      style={{ width: "100%" }}
      config={{ displayModeBar: false }}
    />
  );
}
