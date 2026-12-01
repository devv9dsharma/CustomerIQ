import json
import subprocess
import sys

import pandas as pd
import pytest


def test_tiny_cli_and_safe_rerun(tmp_path):
    command = [sys.executable, "-m", "customeriq", "--customers", "160", "--output", str(tmp_path)]
    subprocess.run(command, check=True)
    current = tmp_path / "current"
    metrics = json.loads((current / "metrics.json").read_text())
    baseline = metrics["holdout"]["all"]["recency_baseline"]
    assert (baseline["customers"], baseline["churners"]) == (120, 60)
    assert baseline["average_precision"] == pytest.approx(0.8720618010795875, abs=1e-12)
    assert baseline["churners_in_budget"] == baseline["contact_budget"] == 12

    ranking = pd.read_csv(current / "outreach_ranking.csv")
    assert "churn" not in ranking
    assert list(ranking["rank"]) == list(range(1, len(ranking) + 1))
    assert ranking.churn_score.is_monotonic_decreasing
    assert ranking.selected.sum() == metrics["outreach"]["contact_budget"]
    assert (current / "index.html").is_file()
    before = current.resolve()
    subprocess.run(command, check=True)
    assert current.resolve() == before
    assert len(list(tmp_path.iterdir())) == 2

    # A conflicting stored artifact must fail loudly and leave the pointer intact.
    original = (current / "metrics.json").read_bytes()
    (current / "metrics.json").write_bytes(b"{}")
    failed = subprocess.run(command, capture_output=True, text=True)
    assert failed.returncode == 1
    assert "existing run differs" in failed.stderr
    assert current.resolve() == before
    assert (current / "metrics.json").read_bytes() == b"{}"
    (current / "metrics.json").write_bytes(original)


@pytest.mark.parametrize(("option", "value"), [("--customers", "0"), ("--seed", "-1"), ("--budget-percent", "101")])
def test_cli_rejects_invalid_options(tmp_path, option, value):
    result = subprocess.run(
        [sys.executable, "-m", "customeriq", "--output", str(tmp_path), option, value],
        capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert "require customers" in result.stderr
    assert not list(tmp_path.iterdir())
