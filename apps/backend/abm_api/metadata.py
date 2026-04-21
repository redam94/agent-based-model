"""SQLite metadata store for datasets, configs, runs.

Artifact bytes live in the object store; this database just indexes IDs
and status so ``GET`` endpoints don't have to scan S3. Schema is tiny
and idempotent -- safe to run :func:`init_db` at startup.

Why SQLite: one process (the api) writes; the worker writes status
updates. Contention is negligible at our scale. WAL mode lets readers
and writers coexist without locking. Switching to Postgres later is a
drop-in via SQLAlchemy, but that's premature.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    dataset_id  TEXT PRIMARY KEY,
    fingerprint TEXT NOT NULL,
    name        TEXT,
    created_at  TEXT NOT NULL,
    frames_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS configs (
    config_id   TEXT PRIMARY KEY,
    fingerprint TEXT NOT NULL,
    name        TEXT,
    created_at  TEXT NOT NULL,
    files_json  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    run_id       TEXT PRIMARY KEY,
    dataset_id   TEXT NOT NULL,
    config_id    TEXT NOT NULL,
    scenario_id  TEXT,
    seed         INTEGER NOT NULL,
    status       TEXT NOT NULL,
    created_at   TEXT NOT NULL,
    completed_at TEXT,
    error        TEXT,
    manifest_key TEXT,
    FOREIGN KEY (dataset_id) REFERENCES datasets(dataset_id),
    FOREIGN KEY (config_id)  REFERENCES configs(config_id)
);

CREATE INDEX IF NOT EXISTS idx_runs_status_created  ON runs(status, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_runs_dataset         ON runs(dataset_id, created_at DESC);

CREATE TABLE IF NOT EXISTS optimizations (
    optimization_id      TEXT PRIMARY KEY,
    dataset_id           TEXT NOT NULL,
    config_id            TEXT NOT NULL,
    calibration_id       TEXT NOT NULL,
    mode                 TEXT NOT NULL,
    kpi                  TEXT NOT NULL,
    n_alloc              INTEGER NOT NULL,
    total_budget         REAL NOT NULL,
    status               TEXT NOT NULL,
    created_at           TEXT NOT NULL,
    completed_at         TEXT,
    error                TEXT,
    manifest_key         TEXT,
    allocation_key       TEXT,
    worst_case_bound_key TEXT
);

CREATE INDEX IF NOT EXISTS idx_optimizations_status_created
    ON optimizations(status, created_at DESC);

CREATE TABLE IF NOT EXISTS scenarios (
    scenario_id               TEXT PRIMARY KEY,
    description               TEXT NOT NULL DEFAULT '',
    spend_multipliers_json    TEXT NOT NULL,
    acknowledged_extrapolation INTEGER NOT NULL DEFAULT 0,
    support_class             TEXT NOT NULL DEFAULT 'unknown',
    created_at                TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS studies (
    study_id      TEXT PRIMARY KEY,
    kind          TEXT NOT NULL,
    calibration_id TEXT NOT NULL,
    n_samples     INTEGER NOT NULL,
    status        TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    completed_at  TEXT,
    error         TEXT,
    manifest_key  TEXT
);

CREATE TABLE IF NOT EXISTS calibrations (
    calibration_id TEXT PRIMARY KEY,
    dataset_id     TEXT NOT NULL,
    config_id      TEXT NOT NULL,
    n_waves        INTEGER NOT NULL,
    status         TEXT NOT NULL,
    created_at     TEXT NOT NULL,
    completed_at   TEXT,
    error          TEXT,
    manifest_key   TEXT
);
"""


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass(frozen=True)
class DatasetRecord:
    dataset_id: str
    fingerprint: str
    name: str | None
    created_at: datetime
    frames: list[dict[str, object]]        # [{kind, object_key, size_bytes, n_rows}, ...]


@dataclass(frozen=True)
class ConfigRecord:
    config_id: str
    fingerprint: str
    name: str | None
    created_at: datetime
    files: list[dict[str, object]]          # [{filename, object_key, size_bytes}, ...]


@dataclass(frozen=True)
class ScenarioRecord:
    scenario_id: str
    description: str
    spend_multipliers: dict[str, float]
    acknowledged_extrapolation: bool
    support_class: str
    created_at: datetime


@dataclass(frozen=True)
class StudyRecord:
    study_id: str
    kind: str
    calibration_id: str
    n_samples: int
    status: str
    created_at: datetime
    completed_at: datetime | None
    error: str | None
    manifest_key: str | None


@dataclass(frozen=True)
class CalibrationRecord:
    calibration_id: str
    dataset_id: str
    config_id: str
    n_waves: int
    status: str
    created_at: datetime
    completed_at: datetime | None
    error: str | None
    manifest_key: str | None


@dataclass(frozen=True)
class OptimizationRecord:
    optimization_id: str
    dataset_id: str
    config_id: str
    calibration_id: str
    mode: str
    kpi: str
    n_alloc: int
    total_budget: float
    status: str
    created_at: datetime
    completed_at: datetime | None
    error: str | None
    manifest_key: str | None
    allocation_key: str | None
    worst_case_bound_key: str | None


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    dataset_id: str
    config_id: str
    scenario_id: str | None
    seed: int
    status: str
    created_at: datetime
    completed_at: datetime | None
    error: str | None
    manifest_key: str | None


class MetadataStore:
    """Thin wrapper around ``sqlite3.Connection``.

    A new connection per call -- SQLite with WAL is cheap to open, and
    this avoids thread-safety headaches when FastAPI runs handlers in
    the worker threadpool.
    """

    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as conn:
            conn.executescript(_SCHEMA)
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.commit()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self._path, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    # ------------------------------------------------------------------ datasets

    def upsert_dataset(self, rec: DatasetRecord) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO datasets(dataset_id, fingerprint, name, created_at, frames_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    rec.dataset_id,
                    rec.fingerprint,
                    rec.name,
                    rec.created_at.isoformat(timespec="seconds"),
                    json.dumps(rec.frames),
                ),
            )

    def get_dataset(self, dataset_id: str) -> DatasetRecord | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM datasets WHERE dataset_id=?", (dataset_id,)
            ).fetchone()
        if row is None:
            return None
        return DatasetRecord(
            dataset_id=row["dataset_id"],
            fingerprint=row["fingerprint"],
            name=row["name"],
            created_at=datetime.fromisoformat(row["created_at"]),
            frames=json.loads(row["frames_json"]),
        )

    def list_datasets(self, *, limit: int = 50, offset: int = 0) -> list[DatasetRecord]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM datasets ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [
            DatasetRecord(
                dataset_id=r["dataset_id"],
                fingerprint=r["fingerprint"],
                name=r["name"],
                created_at=datetime.fromisoformat(r["created_at"]),
                frames=json.loads(r["frames_json"]),
            )
            for r in rows
        ]

    # ------------------------------------------------------------------ configs

    def upsert_config(self, rec: ConfigRecord) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO configs(config_id, fingerprint, name, created_at, files_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    rec.config_id,
                    rec.fingerprint,
                    rec.name,
                    rec.created_at.isoformat(timespec="seconds"),
                    json.dumps(rec.files),
                ),
            )

    def get_config(self, config_id: str) -> ConfigRecord | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM configs WHERE config_id=?", (config_id,)
            ).fetchone()
        if row is None:
            return None
        return ConfigRecord(
            config_id=row["config_id"],
            fingerprint=row["fingerprint"],
            name=row["name"],
            created_at=datetime.fromisoformat(row["created_at"]),
            files=json.loads(row["files_json"]),
        )

    def list_configs(self, *, limit: int = 50, offset: int = 0) -> list[ConfigRecord]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM configs ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [
            ConfigRecord(
                config_id=r["config_id"],
                fingerprint=r["fingerprint"],
                name=r["name"],
                created_at=datetime.fromisoformat(r["created_at"]),
                files=json.loads(r["files_json"]),
            )
            for r in rows
        ]

    # ------------------------------------------------------------------ runs

    def upsert_run(
        self,
        *,
        run_id: str,
        dataset_id: str,
        config_id: str,
        scenario_id: str | None,
        seed: int,
        status: str,
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO runs(run_id, dataset_id, config_id, scenario_id, seed, "
                "status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (run_id, dataset_id, config_id, scenario_id, seed, status, _utc_now_iso()),
            )

    def update_run_status(
        self,
        run_id: str,
        *,
        status: str,
        error: str | None = None,
        manifest_key: str | None = None,
    ) -> None:
        completed = _utc_now_iso() if status in ("completed", "failed", "cancelled") else None
        with self._conn() as conn:
            conn.execute(
                "UPDATE runs SET status=?, completed_at=?, error=?, manifest_key=COALESCE(?, manifest_key) "
                "WHERE run_id=?",
                (status, completed, error, manifest_key, run_id),
            )

    def get_run(self, run_id: str) -> RunRecord | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            return None
        return RunRecord(
            run_id=row["run_id"],
            dataset_id=row["dataset_id"],
            config_id=row["config_id"],
            scenario_id=row["scenario_id"],
            seed=row["seed"],
            status=row["status"],
            created_at=datetime.fromisoformat(row["created_at"]),
            completed_at=datetime.fromisoformat(row["completed_at"]) if row["completed_at"] else None,
            error=row["error"],
            manifest_key=row["manifest_key"],
        )

    def list_runs(self, *, limit: int = 50, offset: int = 0) -> list[RunRecord]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [
            RunRecord(
                run_id=r["run_id"],
                dataset_id=r["dataset_id"],
                config_id=r["config_id"],
                scenario_id=r["scenario_id"],
                seed=r["seed"],
                status=r["status"],
                created_at=datetime.fromisoformat(r["created_at"]),
                completed_at=datetime.fromisoformat(r["completed_at"]) if r["completed_at"] else None,
                error=r["error"],
                manifest_key=r["manifest_key"],
            )
            for r in rows
        ]


    # ------------------------------------------------------------- optimizations

    def upsert_optimization(self, rec: OptimizationRecord) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO optimizations("
                "optimization_id, dataset_id, config_id, calibration_id, mode, kpi, "
                "n_alloc, total_budget, status, created_at, completed_at, error, "
                "manifest_key, allocation_key, worst_case_bound_key) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    rec.optimization_id,
                    rec.dataset_id,
                    rec.config_id,
                    rec.calibration_id,
                    rec.mode,
                    rec.kpi,
                    rec.n_alloc,
                    rec.total_budget,
                    rec.status,
                    rec.created_at.isoformat(timespec="seconds"),
                    rec.completed_at.isoformat(timespec="seconds") if rec.completed_at else None,
                    rec.error,
                    rec.manifest_key,
                    rec.allocation_key,
                    rec.worst_case_bound_key,
                ),
            )

    def update_optimization_status(
        self,
        optimization_id: str,
        *,
        status: str,
        error: str | None = None,
        manifest_key: str | None = None,
        allocation_key: str | None = None,
        worst_case_bound_key: str | None = None,
    ) -> None:
        completed = _utc_now_iso() if status in ("completed", "failed", "cancelled") else None
        with self._conn() as conn:
            conn.execute(
                "UPDATE optimizations SET "
                "status=?, completed_at=?, error=?, "
                "manifest_key=COALESCE(?, manifest_key), "
                "allocation_key=COALESCE(?, allocation_key), "
                "worst_case_bound_key=COALESCE(?, worst_case_bound_key) "
                "WHERE optimization_id=?",
                (
                    status,
                    completed,
                    error,
                    manifest_key,
                    allocation_key,
                    worst_case_bound_key,
                    optimization_id,
                ),
            )

    def get_optimization(self, optimization_id: str) -> OptimizationRecord | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM optimizations WHERE optimization_id=?", (optimization_id,)
            ).fetchone()
        if row is None:
            return None
        return _row_to_opt(row)

    def list_optimizations(
        self, *, limit: int = 50, offset: int = 0
    ) -> list[OptimizationRecord]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM optimizations ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [_row_to_opt(r) for r in rows]

    # -------------------------------------------------------------- scenarios

    def upsert_scenario(self, rec: ScenarioRecord) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO scenarios("
                "scenario_id, description, spend_multipliers_json, "
                "acknowledged_extrapolation, support_class, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    rec.scenario_id,
                    rec.description,
                    json.dumps(rec.spend_multipliers),
                    int(rec.acknowledged_extrapolation),
                    rec.support_class,
                    rec.created_at.isoformat(timespec="seconds"),
                ),
            )

    def get_scenario(self, scenario_id: str) -> ScenarioRecord | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM scenarios WHERE scenario_id=?", (scenario_id,)
            ).fetchone()
        if row is None:
            return None
        return _row_to_scenario(row)

    def list_scenarios(self, *, limit: int = 50, offset: int = 0) -> list[ScenarioRecord]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM scenarios ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [_row_to_scenario(r) for r in rows]

    # ----------------------------------------------------------------- studies

    def upsert_study(self, rec: StudyRecord) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO studies("
                "study_id, kind, calibration_id, n_samples, status, created_at, "
                "completed_at, error, manifest_key) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    rec.study_id,
                    rec.kind,
                    rec.calibration_id,
                    rec.n_samples,
                    rec.status,
                    rec.created_at.isoformat(timespec="seconds"),
                    rec.completed_at.isoformat(timespec="seconds") if rec.completed_at else None,
                    rec.error,
                    rec.manifest_key,
                ),
            )

    def update_study_status(
        self,
        study_id: str,
        *,
        status: str,
        error: str | None = None,
        manifest_key: str | None = None,
    ) -> None:
        completed = _utc_now_iso() if status in ("completed", "failed", "cancelled") else None
        with self._conn() as conn:
            conn.execute(
                "UPDATE studies SET status=?, completed_at=?, error=?, "
                "manifest_key=COALESCE(?, manifest_key) WHERE study_id=?",
                (status, completed, error, manifest_key, study_id),
            )

    def get_study(self, study_id: str) -> StudyRecord | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM studies WHERE study_id=?", (study_id,)).fetchone()
        return _row_to_study(row) if row else None

    def list_studies(self, *, limit: int = 50, offset: int = 0) -> list[StudyRecord]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM studies ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [_row_to_study(r) for r in rows]

    # ------------------------------------------------------------ calibrations

    def upsert_calibration(self, rec: CalibrationRecord) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO calibrations("
                "calibration_id, dataset_id, config_id, n_waves, status, created_at, "
                "completed_at, error, manifest_key) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    rec.calibration_id,
                    rec.dataset_id,
                    rec.config_id,
                    rec.n_waves,
                    rec.status,
                    rec.created_at.isoformat(timespec="seconds"),
                    rec.completed_at.isoformat(timespec="seconds") if rec.completed_at else None,
                    rec.error,
                    rec.manifest_key,
                ),
            )

    def update_calibration_status(
        self,
        calibration_id: str,
        *,
        status: str,
        error: str | None = None,
        manifest_key: str | None = None,
    ) -> None:
        completed = _utc_now_iso() if status in ("completed", "failed", "cancelled") else None
        with self._conn() as conn:
            conn.execute(
                "UPDATE calibrations SET status=?, completed_at=?, error=?, "
                "manifest_key=COALESCE(?, manifest_key) WHERE calibration_id=?",
                (status, completed, error, manifest_key, calibration_id),
            )

    def get_calibration(self, calibration_id: str) -> CalibrationRecord | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM calibrations WHERE calibration_id=?", (calibration_id,)
            ).fetchone()
        return _row_to_calibration(row) if row else None

    def list_calibrations(
        self, *, limit: int = 50, offset: int = 0
    ) -> list[CalibrationRecord]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM calibrations ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [_row_to_calibration(r) for r in rows]


def _row_to_opt(row: sqlite3.Row) -> OptimizationRecord:
    return OptimizationRecord(
        optimization_id=row["optimization_id"],
        dataset_id=row["dataset_id"],
        config_id=row["config_id"],
        calibration_id=row["calibration_id"],
        mode=row["mode"],
        kpi=row["kpi"],
        n_alloc=row["n_alloc"],
        total_budget=row["total_budget"],
        status=row["status"],
        created_at=datetime.fromisoformat(row["created_at"]),
        completed_at=datetime.fromisoformat(row["completed_at"]) if row["completed_at"] else None,
        error=row["error"],
        manifest_key=row["manifest_key"],
        allocation_key=row["allocation_key"],
        worst_case_bound_key=row["worst_case_bound_key"],
    )


def _row_to_scenario(row: sqlite3.Row) -> ScenarioRecord:
    return ScenarioRecord(
        scenario_id=row["scenario_id"],
        description=row["description"],
        spend_multipliers=json.loads(row["spend_multipliers_json"]),
        acknowledged_extrapolation=bool(row["acknowledged_extrapolation"]),
        support_class=row["support_class"],
        created_at=datetime.fromisoformat(row["created_at"]),
    )


def _row_to_study(row: sqlite3.Row) -> StudyRecord:
    return StudyRecord(
        study_id=row["study_id"],
        kind=row["kind"],
        calibration_id=row["calibration_id"],
        n_samples=row["n_samples"],
        status=row["status"],
        created_at=datetime.fromisoformat(row["created_at"]),
        completed_at=datetime.fromisoformat(row["completed_at"]) if row["completed_at"] else None,
        error=row["error"],
        manifest_key=row["manifest_key"],
    )


def _row_to_calibration(row: sqlite3.Row) -> CalibrationRecord:
    return CalibrationRecord(
        calibration_id=row["calibration_id"],
        dataset_id=row["dataset_id"],
        config_id=row["config_id"],
        n_waves=row["n_waves"],
        status=row["status"],
        created_at=datetime.fromisoformat(row["created_at"]),
        completed_at=datetime.fromisoformat(row["completed_at"]) if row["completed_at"] else None,
        error=row["error"],
        manifest_key=row["manifest_key"],
    )


__all__ = [
    "CalibrationRecord",
    "ConfigRecord",
    "DatasetRecord",
    "MetadataStore",
    "OptimizationRecord",
    "RunRecord",
    "ScenarioRecord",
    "StudyRecord",
]
