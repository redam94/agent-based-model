/**
 * Wraps react-plotly.js against `plotly.js-basic-dist-min` so we don't ship
 * the full ~3 MB Plotly bundle. All chart components in this folder import
 * `Plot` from here rather than from `react-plotly.js` directly.
 */

// @ts-expect-error -- plotly.js-basic-dist-min ships no types
import Plotly from "plotly.js-basic-dist-min";
import createPlotlyComponent from "react-plotly.js/factory";

const Plot = createPlotlyComponent(Plotly);

export default Plot;
