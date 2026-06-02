"""Unit tests for analytics/spreads.py — uses synthetic data only."""

import pandas as pd
import numpy as np
import pytest
from datetime import date

from analytics.spreads import compute_spreads, rolling_spread_metrics, node_spread_summary


def _make_lmp(market_type: str, nodes: list, hours: list, values: list, d: date = date(2024, 1, 1)):
    rows = []
    for node in nodes:
        for i, he in enumerate(hours):
            rows.append(
                {
                    "node_id": node,
                    "interval_date": d,
                    "hour_ending": he,
                    "lmp": values[i % len(values)],
                    "mcc": 0.0,
                    "mlc": 0.0,
                    "market_type": market_type,
                }
            )
    return pd.DataFrame(rows)


class TestComputeSpreads:
    def test_basic_spread(self):
        da = _make_lmp("DA", ["NODE_A"], list(range(1, 25)), [30.0] * 24)
        rt = _make_lmp("RT", ["NODE_A"], list(range(1, 25)), [25.0] * 24)
        result = compute_spreads(da, rt)
        assert len(result) == 24
        assert (result["spread"] == 5.0).all()  # DA(30) - RT(25) = +5
        assert (result["da_lt_rt"] == False).all()
        assert (result["scarcity_flag"] == False).all()

    def test_negative_spread_signal(self):
        """DA < RT should be the primary signal."""
        da = _make_lmp("DA", ["NODE_A"], [1], [20.0])
        rt = _make_lmp("RT", ["NODE_A"], [1], [35.0])
        result = compute_spreads(da, rt)
        assert result.iloc[0]["spread"] == pytest.approx(-15.0)
        assert result.iloc[0]["da_lt_rt"] == True

    def test_scarcity_flag_set(self):
        da = _make_lmp("DA", ["NODE_A"], [1, 2], [30.0, 30.0])
        rt = _make_lmp("RT", ["NODE_A"], [1, 2], [600.0, 25.0])
        result = compute_spreads(da, rt, scarcity_threshold=500.0)
        assert result[result["hour_ending"] == 1]["scarcity_flag"].iloc[0] == True
        assert result[result["hour_ending"] == 2]["scarcity_flag"].iloc[0] == False

    def test_empty_inputs(self):
        empty = pd.DataFrame()
        result = compute_spreads(empty, empty)
        assert result.empty

    def test_no_matching_nodes(self):
        da = _make_lmp("DA", ["NODE_A"], [1], [30.0])
        rt = _make_lmp("RT", ["NODE_B"], [1], [25.0])
        result = compute_spreads(da, rt)
        assert result.empty

    def test_multiple_nodes(self):
        da = _make_lmp("DA", ["NODE_A", "NODE_B"], list(range(1, 25)), [30.0] * 24)
        rt = _make_lmp("RT", ["NODE_A", "NODE_B"], list(range(1, 25)), [25.0] * 24)
        result = compute_spreads(da, rt)
        assert len(result) == 48  # 2 nodes × 24 hours

    def test_abs_spread_is_nonnegative(self):
        da = _make_lmp("DA", ["NODE_A"], list(range(1, 25)),
                       [30.0 if i % 2 == 0 else 20.0 for i in range(24)])
        rt = _make_lmp("RT", ["NODE_A"], list(range(1, 25)), [25.0] * 24)
        result = compute_spreads(da, rt)
        assert (result["abs_spread"] >= 0).all()

    def test_required_output_columns(self):
        da = _make_lmp("DA", ["NODE_A"], [1], [30.0])
        rt = _make_lmp("RT", ["NODE_A"], [1], [25.0])
        result = compute_spreads(da, rt)
        expected = {
            "node_id", "interval_date", "hour_ending",
            "da_lmp", "rt_lmp", "spread", "abs_spread",
            "da_lt_rt", "scarcity_flag", "make_whole_flag",
        }
        assert expected.issubset(set(result.columns))


class TestRollingMetrics:
    def _multi_day_spreads(self, n_days: int = 60) -> pd.DataFrame:
        rows = []
        base = pd.Timestamp("2024-01-01")
        rng = np.random.default_rng(42)
        for i in range(n_days):
            d = base + pd.Timedelta(days=i)
            for he in range(1, 25):
                spread = rng.normal(-5, 10)
                rows.append(
                    {
                        "node_id": "NODE_A",
                        "interval_date": d,
                        "hour_ending": he,
                        "spread": spread,
                        "da_lt_rt": spread < 0,
                        "scarcity_flag": False,
                    }
                )
        return pd.DataFrame(rows)

    def test_windows_returned(self):
        df = self._multi_day_spreads(90)
        result = rolling_spread_metrics(df, windows=[30, 60, 90])
        assert set(result["window_days"].unique()) == {30, 60, 90}

    def test_n_obs_consistent(self):
        df = self._multi_day_spreads(30)
        result = rolling_spread_metrics(df, windows=[30])
        assert result["n_obs"].iloc[0] == pytest.approx(30 * 24, abs=24)


class TestNodeSpreadSummary:
    def test_output_columns(self):
        da = _make_lmp("DA", ["NODE_A"], list(range(1, 25)), [30.0] * 24)
        rt = _make_lmp("RT", ["NODE_A"], list(range(1, 25)), [25.0] * 24)
        spreads = compute_spreads(da, rt)
        summary = node_spread_summary(spreads)
        assert "sign_rate" in summary.columns
        assert "mean_spread" in summary.columns
        assert summary.iloc[0]["n_obs"] == 24
