"""Seeded transaction data and point-in-time feature construction."""

import csv
from pathlib import Path

import numpy as np
import pandas as pd

DAY = pd.Timedelta(days=1)
START = pd.Timestamp("2024-02-01", tz="UTC")
TRAIN = tuple(pd.Timestamp(day, tz="UTC") for day in ("2024-06-01", "2024-09-01", "2024-12-01"))
TEST = pd.Timestamp("2025-03-01", tz="UTC")
OUTREACH = pd.Timestamp("2025-06-01", tz="UTC")
OBS_END = pd.Timestamp("2025-06-30", tz="UTC")
HORIZON = 60 * DAY
LOOKBACK = 90 * DAY
RFM = ["recency_days", "orders_90d", "spend_90d_usd"]
CUSTOMER_COLUMNS = ["customer_id", "acquired_at"]
PURCHASE_COLUMNS = ["transaction_id", "customer_id", "purchased_at", "amount_cents"]


def generate(path: Path, count: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    end_seconds = int((OBS_END - START).total_seconds())
    acquisition = rng.integers(0, end_seconds, size=count)
    groups = rng.choice(4, size=count, p=[0.25, 0.35, 0.25, 0.15])
    interval = np.array([12, 30, 58, 95])[groups] * rng.lognormal(0, 0.4, count)
    order_value = np.array([38, 74, 45, 133])[groups]
    exit_at = acquisition + rng.exponential(np.array([570, 450, 380, 260])[groups]) * 86400
    activated = rng.random(count) >= 0.12
    customers = [(i + 1, START + pd.Timedelta(seconds=int(at))) for i, at in enumerate(acquisition)]
    purchases = []
    for i, at in enumerate(acquisition):
        if not activated[i]:
            continue
        current = float(at) + rng.exponential(interval[i] * 0.65) * 86400
        limit = min(exit_at[i], end_seconds)
        while current < limit:
            amount = max(1, round(rng.lognormal(np.log(order_value[i]), 0.55) * 100))
            purchases.append((len(purchases) + 1, i + 1, START + pd.Timedelta(seconds=int(current)), amount))
            current += rng.exponential(interval[i]) * 86400

    for name, rows, columns in (
        ("customers.csv", customers, CUSTOMER_COLUMNS),
        ("transactions.csv", purchases, PURCHASE_COLUMNS),
    ):
        pd.DataFrame(rows, columns=columns).to_csv(
            path / name, index=False, date_format="%Y-%m-%dT%H:%M:%SZ"
        )


def read_inputs(path: Path, observation_end: pd.Timestamp = OBS_END) -> tuple[pd.DataFrame, pd.DataFrame]:
    customers = _read(path / "customers.csv", CUSTOMER_COLUMNS, "acquired_at")
    purchases = _read(path / "transactions.csv", PURCHASE_COLUMNS, "purchased_at")
    if customers.empty or customers.customer_id.duplicated().any():
        raise ValueError("customers.csv requires nonempty, unique customer IDs")
    if purchases.transaction_id.duplicated().any():
        raise ValueError("transactions.csv requires unique transaction IDs")
    acquired = purchases.customer_id.map(customers.set_index("customer_id").acquired_at)
    if acquired.isna().any() or (purchases.purchased_at < acquired).any():
        raise ValueError("purchases require known customers and must occur on or after acquisition")
    if (customers.acquired_at > observation_end).any() or (purchases.purchased_at > observation_end).any():
        raise ValueError("input timestamp exceeds the observation end")
    return customers, purchases


def _read(path: Path, columns: list[str], timestamp: str) -> pd.DataFrame:
    with path.open(encoding="utf-8", newline="") as stream:
        records = csv.reader(stream, strict=True)
        try:
            if next(records, None) != columns:
                raise ValueError(f"{path.name} requires columns {', '.join(columns)}")
            rows = list(records)
        except csv.Error as error:
            raise ValueError(f"{path.name} contains malformed CSV: {error}") from error
    if any(len(row) != len(columns) for row in rows):
        raise ValueError(f"{path.name} has a row with an unexpected number of fields")
    frame = pd.DataFrame(rows, columns=columns, dtype=str)
    for column in columns:
        values = frame[column]
        if column == timestamp:
            if not values.str.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z").all():
                raise ValueError(f"{column} requires UTC ISO 8601 timestamps ending in Z")
            frame[column] = pd.to_datetime(values, format="%Y-%m-%dT%H:%M:%SZ", utc=True)
        else:
            if not values.str.fullmatch(r"[1-9][0-9]{0,11}").all():
                raise ValueError(f"{column} requires positive integers of at most 12 digits")
            frame[column] = values.astype("int64")
    return frame


def snapshot(
    customers: pd.DataFrame,
    purchases: pd.DataFrame,
    at: pd.Timestamp,
    observation_end: pd.Timestamp = OBS_END,
    *,
    labeled: bool = True,
) -> pd.DataFrame:
    if at > observation_end:
        raise ValueError("snapshot exceeds the observation end")
    if labeled and at + HORIZON > observation_end:
        raise ValueError("churn label is immature at this snapshot")

    eligible = customers.loc[customers.acquired_at <= at, ["customer_id", "acquired_at"]]
    frame = eligible.set_index("customer_id").sort_index()
    past = purchases.loc[purchases.purchased_at <= at]
    recent = past.loc[past.purchased_at > at - LOOKBACK]
    last_purchase = past.groupby("customer_id").purchased_at.max().reindex(frame.index)
    tenure = (at - frame.acquired_at) / DAY
    frame["tenure_days"] = tenure
    frame["never_purchased"] = last_purchase.isna()
    frame["recency_days"] = ((at - last_purchase) / DAY).fillna(tenure + 1)
    frame["orders_90d"] = recent.groupby("customer_id").size().reindex(frame.index, fill_value=0)
    frame["spend_90d_usd"] = (
        recent.groupby("customer_id").amount_cents.sum().reindex(frame.index, fill_value=0) / 100
    )
    frame["snapshot_at"] = at
    if labeled:
        future = purchases.purchased_at.gt(at) & purchases.purchased_at.le(at + HORIZON)
        frame["churn"] = (~frame.index.isin(purchases.loc[future, "customer_id"])).astype("int8")
    return frame.reset_index()
