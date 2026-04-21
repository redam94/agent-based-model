"""End-to-end tests for /calibrations/{id}/validation + /publish (T4.13, T4.14)."""

from __future__ import annotations

import json

from abm.validation import ValidationReport, write_report_json
from fastapi.testclient import TestClient


def _write_report_to_store(
    object_store, cal_id: str, rep: ValidationReport
) -> None:
    key = f"calibrations/{cal_id}/validation/{rep.check_name}.json"
    object_store.put_bytes(key, json.dumps(rep.to_json_dict()).encode("utf-8"))


class TestValidationEndpoint:
    def test_404_when_no_reports(self, client: TestClient) -> None:
        r = client.get("/calibrations/missing/validation")
        assert r.status_code == 404

    def test_returns_present_reports(self, client: TestClient, object_store) -> None:
        cal_id = "cal_abc"
        _write_report_to_store(
            object_store, cal_id,
            ValidationReport(check_name="ppc", passed=True, summary="ok"),
        )
        _write_report_to_store(
            object_store, cal_id,
            ValidationReport(check_name="invariance", passed=True, summary="ok"),
        )
        r = client.get(f"/calibrations/{cal_id}/validation")
        assert r.status_code == 200
        body = r.json()
        assert body["calibration_id"] == cal_id
        assert "ppc" in body["reports"]
        assert "invariance" in body["reports"]
        # Missing = the ones we didn't write
        assert "recovery" in body["missing"]


class TestPublishGate:
    def test_publish_passes_with_all_required(
        self, client: TestClient, object_store
    ) -> None:
        cal_id = "cal_pass"
        for check in ("ppc", "recovery", "invariance"):
            _write_report_to_store(
                object_store, cal_id,
                ValidationReport(check_name=check, passed=True, summary="ok"),
            )
        r = client.post(f"/calibrations/{cal_id}/publish")
        assert r.status_code == 200
        body = r.json()
        assert body["published"] is True
        assert body["passed"] is True
        assert body["failing_checks"] == []

    def test_publish_conflict_when_check_fails(
        self, client: TestClient, object_store
    ) -> None:
        cal_id = "cal_fail"
        _write_report_to_store(
            object_store, cal_id,
            ValidationReport(check_name="ppc", passed=True, summary="ok"),
        )
        _write_report_to_store(
            object_store, cal_id,
            ValidationReport(check_name="recovery", passed=False, summary="bad"),
        )
        _write_report_to_store(
            object_store, cal_id,
            ValidationReport(check_name="invariance", passed=True, summary="ok"),
        )
        r = client.post(f"/calibrations/{cal_id}/publish")
        assert r.status_code == 409
        detail = r.json()["detail"]
        assert detail["passed"] is False
        assert "recovery" in detail["failing_checks"]

    def test_publish_conflict_when_reports_missing(
        self, client: TestClient, object_store
    ) -> None:
        cal_id = "cal_missing"
        _write_report_to_store(
            object_store, cal_id,
            ValidationReport(check_name="ppc", passed=True, summary="ok"),
        )
        # recovery + invariance missing
        r = client.post(f"/calibrations/{cal_id}/publish")
        assert r.status_code == 409
        detail = r.json()["detail"]
        assert detail["passed"] is False
        assert any("recovery" in c for c in detail["failing_checks"])
