import pandas as pd
import pytest

from customeriq.data import HORIZON, LOOKBACK, read_inputs, snapshot

AT = pd.Timestamp("2025-03-01", tz="UTC")
END = AT + HORIZON
SECOND = pd.Timedelta(seconds=1)


def boundary_inputs():
    customers = pd.DataFrame({
        "customer_id": [1, 2, 3, 4, 5],
        "acquired_at": [AT - LOOKBACK, AT - LOOKBACK, AT, AT - LOOKBACK, AT + SECOND],
    })
    orders = pd.DataFrame({
        "customer_id": [1, 1, 1, 2, 2, 4],
        "purchased_at": [AT - LOOKBACK, AT, END, AT - LOOKBACK + SECOND, AT + SECOND, END + SECOND],
        "amount_cents": [100, 250, 300, 400, 500, 200],
    })
    return customers, orders


def test_point_in_time_and_label_boundaries():
    customers, orders = boundary_inputs()
    rows = snapshot(customers, orders, AT, END).set_index("customer_id")
    assert list(rows.index) == [1, 2, 3, 4]
    assert list(rows.orders_90d) == [1, 1, 0, 0]
    assert list(rows.spend_90d_usd) == [2.5, 4, 0, 0]
    assert rows.loc[1, "recency_days"] == 0
    assert rows.loc[3, "never_purchased"]
    assert rows.loc[3, "recency_days"] == 1
    assert rows.loc[4, "recency_days"] == 91
    assert list(rows.churn) == [0, 0, 1, 1]


def test_snapshot_purchase_is_not_in_future_label():
    customers, orders = boundary_inputs()
    rows = snapshot(customers, orders[orders.purchased_at == AT], AT, END)
    assert rows.loc[rows.customer_id == 1, "churn"].item() == 1


def test_immature_labels_and_future_events_do_not_change_features():
    customers, orders = boundary_inputs()
    with pytest.raises(ValueError, match="immature"):
        snapshot(customers, orders, AT, END - SECOND)
    with pytest.raises(ValueError, match="exceeds"):
        snapshot(customers, orders, AT, AT - SECOND, labeled=False)
    actual = snapshot(customers, orders, AT, END - SECOND, labeled=False)
    expected = snapshot(customers, orders[orders.purchased_at <= AT], AT, END - SECOND, labeled=False)
    assert "churn" not in actual
    pd.testing.assert_frame_equal(actual, expected)


CUSTOMERS = "customer_id,acquired_at\n1,2025-02-01T00:00:00Z\n"
TRANSACTIONS = "transaction_id,customer_id,purchased_at,amount_cents\n"


@pytest.mark.parametrize(("customer_suffix", "order", "message"), [
    ("1,2025-02-02T00:00:00Z\n", "", "unique"),
    ("", "1,2,2025-02-01T00:00:00Z,1\n", "known customers"),
    ("", "1,1,2025-01-31T23:59:59Z,1\n", "on or after acquisition"),
    ("", "1,1,2025-05-01T00:00:01Z,1\n", "exceeds"),
    ("", "1,1,2025-02-01T00:00:00Z,1,extra\n", "unexpected number"),
    ("", "1,1,2025-02-01T00:00:00Z,0\n", "positive integers"),
    ("", "1,1,2025-02-01T00:00:00,1\n", "UTC ISO 8601"),
    ("", "1,1,2025-02-01T00:00:00Z,1\n1,1,2025-02-01T00:00:01Z,1\n", "unique transaction"),
])
def test_rejects_invalid_input(tmp_path, customer_suffix, order, message):
    (tmp_path / "customers.csv").write_text(CUSTOMERS + customer_suffix)
    (tmp_path / "transactions.csv").write_text(TRANSACTIONS + order)
    with pytest.raises(ValueError, match=message):
        read_inputs(tmp_path, END)


def test_empty_purchase_file_is_supported(tmp_path):
    (tmp_path / "customers.csv").write_text(CUSTOMERS)
    (tmp_path / "transactions.csv").write_text(TRANSACTIONS)
    rows = snapshot(*read_inputs(tmp_path, END), AT, END)
    assert rows.never_purchased.item()
    assert rows.orders_90d.item() == 0
    assert rows.churn.item() == 1
