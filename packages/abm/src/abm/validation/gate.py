"""Publish gate (T4.14).

Aggregates the three load-bearing validation reports -- PPC (T4.6),
synthetic-DGP recovery (T3.30), and structural invariance (T4.9) -- into
a single publish-pass/fail decision. An optional SBC (T3.31) gate is
included; SBC is diagnostic-only in many pipelines, so the caller
decides whether to require it.

This is a **pure function** on ValidationReport objects. The FastAPI
endpoint (T4.13) wraps it without adding any new logic, which keeps the
gate logic testable without a test client.

From the plan: "Enforced from day one. No legacy users to protect."
Translation: this gate is hard; no feature flag, no override short of
editing the code. The exit is intentional -- gate logic that's easy to
turn off gets turned off.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from abm.validation.report import ValidationReport, write_report_json

__all__ = ["GateResult", "publish_gate", "write_gate_result"]


@dataclass(frozen=True)
class GateResult:
    passed: bool
    summary: str
    failing_checks: tuple[str, ...]
    """Names of validators that failed or were missing."""
    reports: tuple[ValidationReport, ...]
    """Every report the gate considered, in order."""


def publish_gate(
    *,
    ppc: ValidationReport | None,
    recovery: ValidationReport | None,
    invariance: ValidationReport | None,
    sbc: ValidationReport | None = None,
    require_sbc: bool = False,
) -> GateResult:
    """Aggregate validators into a publish decision.

    A ``None`` report is treated as a failing check when it's required.
    This matches the production behaviour we want: if the caller hasn't
    run a required validator, the gate fails rather than silently
    passing. The alternative -- "missing means skip" -- is exactly the
    kind of soft-gate default that erodes over time.

    ``require_sbc=False`` by default: SBC is diagnostic; passing or
    failing it doesn't directly block publication unless the caller flips
    the flag. PPC, recovery, invariance are always gating.
    """
    reports: list[ValidationReport] = []
    failing: list[str] = []

    for name, rep in [
        ("ppc", ppc),
        ("recovery", recovery),
        ("invariance", invariance),
    ]:
        if rep is None:
            failing.append(f"{name} (not run)")
            continue
        reports.append(rep)
        if not rep.passed:
            failing.append(name)

    if sbc is not None:
        reports.append(sbc)
        if require_sbc and not sbc.passed:
            failing.append("sbc")
    elif require_sbc:
        failing.append("sbc (not run)")

    passed = len(failing) == 0
    if passed:
        summary = (
            f"publish gate PASSED: all {len(reports)} required validators "
            "reported pass."
        )
    else:
        summary = (
            f"publish gate FAILED: {len(failing)} of "
            f"{3 + int(require_sbc)} required check(s) failed "
            f"({', '.join(failing)})."
        )

    return GateResult(
        passed=bool(passed),
        summary=summary,
        failing_checks=tuple(failing),
        reports=tuple(reports),
    )


def write_gate_result(gate: GateResult, run_dir: str | Path) -> None:
    """Write ``validation/gate.json`` plus one JSON per report."""
    run_dir = Path(run_dir)
    (run_dir / "validation").mkdir(parents=True, exist_ok=True)
    for r in gate.reports:
        write_report_json(r, run_dir / "validation" / f"{r.check_name}.json")
    # Gate summary file
    payload = {
        "passed": gate.passed,
        "summary": gate.summary,
        "failing_checks": list(gate.failing_checks),
        "n_reports": len(gate.reports),
        "report_names": [r.check_name for r in gate.reports],
    }
    with (run_dir / "validation" / "gate.json").open("w") as f:
        json.dump(payload, f, indent=2)
