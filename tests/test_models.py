import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from customeriq.models import budget_size, churn_scores, evaluate, fit_behavior, fit_segments


def test_frozen_transforms_are_batch_invariant():
    training = pd.DataFrame({
        "recency_days": [4, 18, 34, 110, 210, 0, 5, 28],
        "orders_90d": [9, 2, 1, 0, 0, 14, 1, 1],
        "spend_90d_usd": [350, 100, 30, 0, 0, 400, 30, 90],
        "tenure_days": [80, 50, 80, 110, 212, 40, 21, 87],
        "never_purchased": [False, False, False, False, True, False, False, False],
        "churn": [0, 1, 0, 1, 1, 0, 1, 0],
    })
    first = training.iloc[[0]]
    extreme = training.iloc[[1]].assign(spend_90d_usd=1e9, orders_90d=100_000)
    batch = pd.concat([extreme, first], ignore_index=True)
    with threadpool_limits(limits=1):
        segments, stability = fit_segments(training)
        model = fit_behavior(training, segments)
        original_center = segments.model.cluster_centers_.copy()
        assert segments.assign(first)[0] == segments.assign(batch)[1]
        expected = churn_scores(model, first.assign(segment=segments.assign(first)))
        actual = churn_scores(model, batch.assign(segment=segments.assign(batch)))
        np.testing.assert_allclose(expected, actual[1:], rtol=0, atol=1e-14)
        np.testing.assert_array_equal(segments.model.cluster_centers_, original_center)
    assert len(stability["pairs"]) == 10


def test_budget_rounding_tie_breaker_and_degenerate_metrics():
    assert budget_size(100, 7) == 7
    assert budget_size(101, 7) == 8
    frame = pd.DataFrame({"customer_id": [2, 1, 3], "churn": [0, 1, 0]})
    metrics = evaluate(frame, np.array([0.8, 0.8, 0.1]), 10)
    assert metrics["average_precision"] == pytest.approx(0.5)
    assert metrics["churners_in_budget"] == 1
    assert metrics["lift_at_budget"] == pytest.approx(3)
    assert evaluate(frame.iloc[:0], np.array([]), 10)["lift_at_budget"] is None
    assert evaluate(frame.assign(churn=0), np.array([0.8, 0.8, 0.1]), 10)["average_precision"] is None
    assert evaluate(frame.assign(churn=1), np.array([0.8, 0.8, 0.1]), 10)["lift_at_budget"] == 1
