"""Experiment tracking: every run is logged with what produced it.

The local tracker is one SQLite file: runs with their parameters (target, judge, dataset
fingerprint, git commit, config) and metrics, and per-case scores, so any two runs can be
compared later case by case. Optionally the same run is logged to MLflow, the common
choice when a team already has a tracking server.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from docvault_evals.runner import Run

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    name TEXT NOT NULL,
    target TEXT NOT NULL,
    judge TEXT,
    dataset TEXT NOT NULL,
    dataset_fingerprint TEXT NOT NULL,
    git_sha TEXT,
    config TEXT NOT NULL,
    metrics TEXT NOT NULL,
    path TEXT
);
CREATE TABLE IF NOT EXISTS case_scores (
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    case_id TEXT NOT NULL,
    metric TEXT NOT NULL,
    value REAL NOT NULL,
    PRIMARY KEY (run_id, case_id, metric)
);
"""


class Tracker:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    def log(self, run: Run, *, path: str | Path | None = None) -> None:
        m = run.meta
        summary = run.summary()
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    m.run_id,
                    m.created_at,
                    m.name,
                    m.target,
                    m.judge,
                    m.dataset,
                    m.dataset_fingerprint,
                    m.git_sha,
                    json.dumps(m.config),
                    json.dumps(
                        summary["metrics"]
                        | {
                            "cost_usd": summary["cost_usd"],
                            "latency_ms_p50": summary["latency_ms_p50"],
                        }
                    ),
                    str(path) if path else None,
                ),
            )
            self.db.executemany(
                "INSERT OR REPLACE INTO case_scores VALUES (?,?,?,?)",
                [(m.run_id, r.case_id, s.name, s.value) for r in run.records for s in r.scores],
            )

    def runs(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.db.execute(
            "SELECT run_id, created_at, name, target, judge, dataset_fingerprint, git_sha, metrics"
            " FROM runs ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        keys = ["run_id", "created_at", "name", "target", "judge", "fingerprint", "git_sha"]
        return [dict(zip(keys, r[:-1], strict=True)) | {"metrics": json.loads(r[-1])} for r in rows]

    def case_values(self, run_id: str, metric: str) -> dict[str, float]:
        rows = self.db.execute(
            "SELECT case_id, value FROM case_scores WHERE run_id = ? AND metric = ?",
            (run_id, metric),
        ).fetchall()
        return dict(rows)


def log_mlflow(run: Run, run_dir: str | Path, *, experiment: str = "docvault-evals") -> str:
    """Log a run to MLflow (MLFLOW_TRACKING_URI, default ./mlruns). Needs the `mlflow` extra."""
    import mlflow

    summary = run.summary()
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run.meta.name) as active:
        mlflow.log_params(
            {
                "target": run.meta.target,
                "judge": run.meta.judge or "none",
                "dataset": run.meta.dataset,
                "dataset_fingerprint": run.meta.dataset_fingerprint,
                "git_sha": run.meta.git_sha or "unknown",
                **{f"config.{k}": v for k, v in run.meta.config.items()},
            }
        )
        metrics = {k.replace("@", "_at_"): v for k, v in summary["metrics"].items()}
        metrics |= {f"category.{k}": v for k, v in summary["by_category"].items()}
        metrics["cost_usd"] = summary["cost_usd"]
        mlflow.log_metrics(metrics)
        mlflow.log_artifacts(str(run_dir), artifact_path="run")
        return active.info.run_id
