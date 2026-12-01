"""Rebuild the default fixture twice and audit the resulting release artifacts."""

import csv
import json
import math
import subprocess
import sys
import tempfile
from itertools import groupby
from pathlib import Path

from .workflow import digest


def check(condition: bool, description: str) -> None:
    if not condition:
        raise SystemExit(f"Acceptance failed: {description}")


def table(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def audit_metrics(path: Path, manifest: dict) -> None:
    result = json.loads((path / "metrics.json").read_text())
    check(manifest["observed_results"] == result, "manifest metrics match metrics.json")
    budget_percent = manifest["configuration"]["budget_percent"]
    holdout = table(path / "holdout_scores.csv")
    check(len({row["customer_id"] for row in holdout}) == len(holdout), "unique holdout customers")
    check({row["cohort"] for row in holdout} == {"new", "returning"}, "both holdout cohorts exist")
    for cohort, models in result["holdout"].items():
        rows = [row for row in holdout if cohort == "all" or row["cohort"] == cohort]
        positives = sum(int(row["churn"]) for row in rows)
        for score, metrics in models.items():
            ranked = sorted(rows, key=lambda row: (-float(row[score]), int(row["customer_id"])))
            budget = (len(rows) * budget_percent + 99) // 100
            found = sum(int(row["churn"]) for row in ranked[:budget])
            check(0 < positives < len(rows), f"both outcomes occur in {cohort}")
            seen = found_so_far = 0
            ap = 0.0
            for _, tied in groupby(ranked, key=lambda row: float(row[score])):
                group = list(tied)
                seen += len(group)
                gained = sum(int(row["churn"]) for row in group)
                found_so_far += gained
                ap += (gained / positives) * (found_so_far / seen)
            expected = {
                "customers": len(rows),
                "churners": positives,
                "contact_budget": budget,
                "churners_in_budget": found,
                "prevalence": positives / len(rows),
                "precision_at_budget": found / budget,
                "lift_at_budget": (found / budget) / (positives / len(rows)),
                "average_precision": ap,
            }
            for metric, value in expected.items():
                check(math.isclose(metrics[metric], value, rel_tol=1e-12, abs_tol=1e-12),
                      f"{cohort} {score} {metric} agrees with score CSV")

    ranking = table(path / "outreach_ranking.csv")
    check("churn" not in ranking[0], "outreach does not carry immature labels")
    order = [(-float(row["churn_score"]), int(row["customer_id"])) for row in ranking]
    check(order == sorted(order) and len({customer for _, customer in order}) == len(ranking),
          "outreach order and uniqueness")
    budget = (len(ranking) * budget_percent + 99) // 100
    check(result["outreach"]["contact_budget"] == budget and result["outreach"]["customers"] == len(ranking),
          "outreach denominators")
    for i, row in enumerate(ranking, 1):
        check(int(row["rank"]) == i and row["selected"] == str(i <= budget), "exact budget selection")
    stability = result["segment_stability"]
    check(len(stability["pairs"]) == 10, "ten seed-pair comparisons")
    profiles = table(path / "segment_profiles.csv")
    check(sum(int(row["customers"]) for row in profiles) == stability["training_customers"],
          "segment training denominator")
    check(sum(int(row["test_customers"]) for row in profiles) == len(holdout), "holdout segment coverage")
    check(sum(int(row["test_churners"]) for row in profiles) == sum(int(row["churn"]) for row in holdout),
          "holdout segment churn denominator")


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="customeriq-acceptance-") as temp:
        outputs = [Path(temp) / run for run in ("default-a", "default-b")]
        for output in outputs:
            subprocess.run([sys.executable, "-m", "customeriq", "--output", str(output)], check=True)
        first, second = (output / "current" for output in outputs)
        manifest = json.loads((first / "manifest.json").read_text())
        dataset = json.loads((first / "dataset.json").read_text())
        hashes = manifest["artifacts"]
        expected = set(hashes) | {"manifest.json"}
        for path in (first, second):
            check({file.name for file in path.iterdir()} == expected, "complete output set")
        for name in expected:
            check(digest(first / name) == digest(second / name), f"byte-identical {name}")
        for name, value in hashes.items():
            check(digest(first / name) == value, f"manifest hash for {name}")
        for name, entry in dataset["inputs"].items():
            check(entry["sha256"] == hashes[name] and len(table(first / name)) == entry["rows"],
                  f"dataset count and hash for {name}")
        check(dataset["inputs"]["customers.csv"]["rows"] == 5000, "default workload")
        audit_metrics(first, manifest)
        print(f"Release audit passed: {len(expected)} byte-identical outputs; provenance, metrics and ranking verified.")


if __name__ == "__main__":
    main()
