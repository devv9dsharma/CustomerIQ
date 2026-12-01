"""Train-only estimators and deterministic contact-budget evaluation."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, average_precision_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .data import RFM

SEGMENT_SEEDS = (11, 23, 37, 51, 71)
SEGMENT_COUNT = 4
BEHAVIOR = [*RFM, "tenure_days"]


def numeric_pipeline():
    return make_pipeline(FunctionTransformer(np.log1p), StandardScaler())


def recency_baseline(training: pd.DataFrame):
    return make_pipeline(numeric_pipeline(), LogisticRegression(max_iter=1000)).fit(
        training[["recency_days"]], training.churn
    )


def rank(frame: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    return frame.assign(churn_score=scores).sort_values(
        ["churn_score", "customer_id"], ascending=[False, True], ignore_index=True
    )


def budget_size(count: int, percent: int) -> int:
    return (count * percent + 99) // 100


def evaluate(frame: pd.DataFrame, scores: np.ndarray, percent: int) -> dict:
    population = len(frame)
    churners = int(frame.churn.sum())
    budget = budget_size(population, percent)
    contacted_churners = int(rank(frame, scores).head(budget).churn.sum())
    prevalence = churners / population if population else None
    precision = contacted_churners / budget if budget else None
    return {
        "customers": population,
        "churners": churners,
        "prevalence": prevalence,
        "average_precision": float(average_precision_score(frame.churn, scores))
        if 0 < churners < population else None,
        "contact_budget": budget,
        "churners_in_budget": contacted_churners,
        "precision_at_budget": precision,
        "lift_at_budget": precision / prevalence if prevalence and budget else None,
    }


@dataclass(frozen=True)
class Segments:
    model: KMeans
    transform: Pipeline
    names: np.ndarray

    def assign(self, frame: pd.DataFrame) -> np.ndarray:
        return self.names[self.model.predict(self.transform.transform(frame[RFM]))]


def fit_segments(training: pd.DataFrame) -> tuple[Segments, dict]:
    transform = numeric_pipeline()
    scaled = transform.fit_transform(training[RFM])
    if len(np.unique(scaled, axis=0)) < SEGMENT_COUNT:
        raise ValueError("segment training requires at least four distinct RFM profiles")
    candidates = [
        KMeans(n_clusters=SEGMENT_COUNT, random_state=seed, n_init=10).fit(scaled)
        for seed in SEGMENT_SEEDS
    ]
    primary = candidates[0]
    ordered = sorted(range(SEGMENT_COUNT), key=lambda i: tuple(primary.cluster_centers_[i]))
    names = np.empty(SEGMENT_COUNT, dtype="<U10")
    for number, index in enumerate(ordered, start=1):
        names[index] = f"Segment {number}"
    pairs = [
        {"seed_a": seed_a, "seed_b": seed_b, "ari": float(adjusted_rand_score(a.labels_, b.labels_))}
        for (seed_a, a), (seed_b, b) in combinations(zip(SEGMENT_SEEDS, candidates), 2)
    ]
    stability = {
        "training_customers": len(training),
        "pairs": pairs,
        "mean_ari": float(np.mean([pair["ari"] for pair in pairs])),
        "min_ari": min(pair["ari"] for pair in pairs),
    }
    return Segments(primary, transform, names), stability


def fit_behavior(training: pd.DataFrame, segments: Segments):
    columns = ColumnTransformer([
        ("numeric", numeric_pipeline(), BEHAVIOR),
        ("segment", OneHotEncoder(handle_unknown="error"), ["segment"]),
        ("never", "passthrough", ["never_purchased"]),
    ])
    return make_pipeline(columns, LogisticRegression(max_iter=1000)).fit(
        training.assign(segment=segments.assign(training)), training.churn
    )


def churn_scores(model, frame: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(frame)[:, 1]


def profile_segments(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.groupby("segment", as_index=False).agg(
        customers=("customer_id", "size"),
        median_recency_days=("recency_days", "median"),
        median_orders_90d=("orders_90d", "median"),
        median_spend_90d_usd=("spend_90d_usd", "median"),
        never_purchased_pct=("never_purchased", "mean"),
    ).assign(never_purchased_pct=lambda rows: 100 * rows.never_purchased_pct)
