"""Fit and evaluate frozen models, then publish a complete local run."""

import hashlib
import json
import os
import platform
import shlex
import tempfile
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from .data import HORIZON, LOOKBACK, OBS_END, OUTREACH, START, TEST, TRAIN, generate, read_inputs, snapshot
from .models import (
    SEGMENT_COUNT, SEGMENT_SEEDS, budget_size, churn_scores, evaluate, fit_behavior, fit_segments,
    profile_segments, rank, recency_baseline,
)
from .report import render_report

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_table(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, float_format="%.17g")


def provenance(customers: pd.DataFrame, purchases: pd.DataFrame, path: Path, seed: int) -> dict:
    return {
        "origin": "Synthetic only; no external data or personal identifiers.",
        "seed": seed,
        "generator": {
            "acquisition": "Uniform whole seconds from start inclusive to observation end exclusive.",
            "latent_group_weights": [0.25, 0.35, 0.25, 0.15],
            "mean_interval_days_by_group": [12, 30, 58, 95],
            "customer_interval_log_sigma": 0.4,
            "first_order_interval_multiplier": 0.65,
            "mean_exit_days_by_group": [570, 450, 380, 260],
            "median_order_usd_by_group": [38, 74, 45, 133],
            "order_value_log_sigma": 0.55,
            "never_activates_probability": 0.12,
            "notes": "Purchase gaps and exit times are exponential; positive order values are rounded to cents.",
        },
        "time_bounds_utc": {"start_inclusive": START.isoformat(), "observation_end_inclusive": OBS_END.isoformat()},
        "inputs": {
            "customers.csv": {
                "rows": len(customers), "sha256": digest(path / "customers.csv"),
                "schema": {"customer_id": "positive integer primary key", "acquired_at": "UTC timestamp"},
            },
            "transactions.csv": {
                "rows": len(purchases), "sha256": digest(path / "transactions.csv"),
                "schema": {
                    "transaction_id": "positive integer primary key", "customer_id": "customer foreign key",
                    "purchased_at": "UTC timestamp", "amount_cents": "positive integer USD cents",
                },
            },
        },
    }


def build_run(path: Path, count: int, seed: int, budget: int) -> dict:
    if max(TRAIN) + HORIZON >= TEST or TEST + HORIZON >= OUTREACH:
        raise ValueError("snapshot schedule requires a gap after label maturity")
    generate(path, count, seed)
    customers, purchases = read_inputs(path)
    training_frames = [snapshot(customers, purchases, at) for at in TRAIN]
    training = pd.concat(training_frames, ignore_index=True)
    holdout = snapshot(customers, purchases, TEST)
    outreach = snapshot(customers, purchases, OUTREACH, labeled=False)
    if training.churn.nunique() < 2:
        raise ValueError("training data needs both churn outcomes; increase --customers or change --seed")

    segment_training = training_frames[-1]
    segments, stability = fit_segments(segment_training)
    profiles = profile_segments(segment_training.assign(segment=segments.assign(segment_training)))
    baseline = recency_baseline(training)
    behavior = fit_behavior(training, segments)
    holdout["segment"] = segments.assign(holdout)
    holdout["cohort"] = holdout.customer_id.isin(training.customer_id).map({True: "returning", False: "new"})
    holdout["recency_baseline"] = churn_scores(baseline, holdout[["recency_days"]])
    holdout["behavioral_logistic"] = churn_scores(behavior, holdout)

    metrics = {}
    for label, group in [("all", holdout), ("returning", holdout[holdout.cohort == "returning"]),
                         ("new", holdout[holdout.cohort == "new"])]:
        metrics[label] = {
            name: evaluate(group, group[name].to_numpy(), budget)
            for name in ("recency_baseline", "behavioral_logistic")
        }
    associations = holdout.groupby("segment", as_index=False).agg(
        test_customers=("customer_id", "size"), test_churners=("churn", "sum")
    )
    profiles = profiles.merge(associations, on="segment", how="left")
    for column in ("test_customers", "test_churners"):
        profiles[column] = profiles[column].fillna(0).astype(int)

    outreach["segment"] = segments.assign(outreach)
    queue = rank(outreach, churn_scores(behavior, outreach))
    queue.insert(0, "rank", range(1, len(queue) + 1))
    contacts = budget_size(len(queue), budget)
    queue["selected"] = queue["rank"] <= contacts
    result = {
        "holdout": metrics,
        "segment_stability": stability,
        "segment_profiles": profiles.to_dict("records"),
        "training": {
            "snapshot_rows": {at.isoformat(): len(frame) for at, frame in zip(TRAIN, training_frames)},
            "rows": len(training), "unique_customers": int(training.customer_id.nunique()),
            "churn_rows": int(training.churn.sum()),
        },
        "outreach": {
            "customers": len(queue), "contact_budget": contacts, "budget_percent": budget,
            "ranking_model": "behavioral_logistic",
            "selected_by_segment": queue.loc[queue.selected].groupby("segment").size().to_dict(),
        },
    }
    write_table(profiles, path / "segment_profiles.csv")
    write_table(holdout, path / "holdout_scores.csv")
    write_table(queue, path / "outreach_ranking.csv")
    write_json(path / "metrics.json", result)
    write_json(path / "dataset.json", provenance(customers, purchases, path, seed))
    render_report(path, result, queue)
    return result


def run(output: Path, count: int, seed: int, budget: int) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    sources = sorted([*ROOT.joinpath("customeriq").glob("*.py"), *ROOT.joinpath("customeriq").glob("*.html"),
                      ROOT / "requirements.lock", ROOT / "Makefile"])
    source_files = {str(path.relative_to(ROOT)): digest(path) for path in sources}
    source_hash = hashlib.sha256(json.dumps(source_files, sort_keys=True).encode()).hexdigest()
    command = shlex.join(["python", "-m", "customeriq", "--customers", str(count), "--seed", str(seed),
                          "--budget-percent", str(budget), "--output", "<output-dir>"])
    locked_names = [line.split("==")[0] for line in (ROOT / "requirements.lock").read_text().splitlines()]
    config = {
        "customers": count, "seed": seed, "budget_percent": budget, "cluster_count": SEGMENT_COUNT,
        "cluster_seeds": SEGMENT_SEEDS, "kmeans_restarts": 10,
        "training_snapshots": [at.isoformat() for at in TRAIN], "holdout_snapshot": TEST.isoformat(),
        "outreach_snapshot": OUTREACH.isoformat(), "observation_end": OBS_END.isoformat(),
        "label_horizon_days": HORIZON.days, "rfm_lookback_days": LOOKBACK.days, "compute_threads": 1,
    }
    identity = {
        "source_sha256": source_hash,
        "command": command,
        "configuration": config,
        "runtime": {
            "python": platform.python_version(), "platform": platform.platform(),
            "architecture": platform.machine(), "dependencies": {name: version(name) for name in locked_names},
        },
    }
    run_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    destination = output / run_id
    with tempfile.TemporaryDirectory(prefix=".build-", dir=output) as temp:
        stage = Path(temp) / "run"
        stage.mkdir()
        result = build_run(stage, count, seed, budget)
        manifest = {
            "run_id": run_id, **identity, "source_files": source_files,
            "baseline": "Logistic regression on train-scaled log1p(recency_days).",
            "candidate": "Logistic regression on train-scaled log1p RFM and tenure, never-purchased flag, and frozen K-means segment.",
            "artifacts": {path.name: digest(path) for path in sorted(stage.iterdir())},
            "observed_results": result,
        }
        write_json(stage / "manifest.json", manifest)
        try:
            stage.rename(destination)
        except OSError:
            if not destination.is_dir():
                raise
            names = set(manifest["artifacts"]) | {"manifest.json"}
            if names != {path.name for path in destination.iterdir()} or any(
                digest(stage / name) != digest(destination / name) for name in names
            ):
                raise RuntimeError(f"existing run differs from the rebuild: {destination}") from None
        # A failed rebuild leaves the previous current link available.
        link = Path(temp) / "current"
        link.symlink_to(run_id, target_is_directory=True)
        os.replace(link, output / "current")
    return output / "current"
