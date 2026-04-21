import { Navigate, Route, Routes } from "react-router-dom";

import Layout from "./components/Layout";
import DatasetsPage from "./pages/DatasetsPage";
import DatasetDetailPage from "./pages/DatasetDetailPage";
import ConfigsPage from "./pages/ConfigsPage";
import ConfigDetailPage from "./pages/ConfigDetailPage";
import RunsPage from "./pages/RunsPage";
import RunDetailPage from "./pages/RunDetailPage";
import CalibrationsPage from "./pages/CalibrationsPage";
import ScenariosPage from "./pages/ScenariosPage";
import OptimizationsPage from "./pages/OptimizationsPage";
import StudiesPage from "./pages/StudiesPage";
import ResultsPage from "./pages/ResultsPage";

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Navigate to="/runs" replace />} />
        <Route path="datasets" element={<DatasetsPage />} />
        <Route path="datasets/:datasetId" element={<DatasetDetailPage />} />
        <Route path="configs" element={<ConfigsPage />} />
        <Route path="configs/:configId" element={<ConfigDetailPage />} />
        <Route path="runs" element={<RunsPage />} />
        <Route path="runs/:runId" element={<RunDetailPage />} />
        <Route path="calibrations" element={<CalibrationsPage />} />
        <Route path="scenarios" element={<ScenariosPage />} />
        <Route path="optimizations" element={<OptimizationsPage />} />
        <Route path="studies" element={<StudiesPage />} />
        <Route path="results" element={<ResultsPage />} />
      </Route>
    </Routes>
  );
}
