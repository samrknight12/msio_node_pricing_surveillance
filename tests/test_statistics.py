"""Unit tests for analytics/statistics.py — uses synthetic data only."""

import numpy as np
import pandas as pd
import pytest

from analytics.statistics import (
    sign_rate,
    wilcoxon_test,
    rolling_zscore,
    consistency_score,
    constraint_correlation,
    compute_node_stats,
)


class TestSignRate:
    def test_all_negative(self):
        spreads = pd.Series([-1.0, -2.0, -3.0] * 10)
        assert sign_rate(spreads) == pytest.approx(1.0)

    def test_all_positive(self):
        spreads = pd.Series([1.0, 2.0, 3.0] * 10)
        assert sign_rate(spreads) == pytest.approx(0.0)

    def test_half(self):
        spreads = pd.Series([-1.0, 1.0] * 10)
        assert sign_rate(spreads) == pytest.approx(0.5)

    def test_below_minimum_returns_none(self):
        spreads = pd.Series([-1.0] * 5)  # less than default min of 20
        assert sign_rate(spreads, min_obs=20) is None

    def test_exactly_at_minimum(self):
        spreads = pd.Series([-1.0] * 20)
        assert sign_rate(spreads, min_obs=20) == pytest.approx(1.0)

    def test_nan_excluded(self):
        spreads = pd.Series([-1.0, np.nan, -1.0] * 10)
        result = sign_rate(spreads, min_obs=20)
        assert result == pytest.approx(1.0)

    def test_custom_minimum(self):
        spreads = pd.Series([-1.0] * 10)
        assert sign_rate(spreads, min_obs=10) == pytest.approx(1.0)
        assert sign_rate(spreads, min_obs=11) is None


class TestWilcoxon:
    def test_strong_signal(self):
        rng = np.random.default_rng(42)
        spreads = pd.Series(rng.normal(-10, 2, 100))
        result = wilcoxon_test(spreads)
        assert result["p_value"] < 0.01
        assert result["significant_01"] == True
        assert result["n_obs"] == 100

    def test_no_signal(self):
        rng = np.random.default_rng(42)
        spreads = pd.Series(rng.normal(0, 5, 100))
        result = wilcoxon_test(spreads)
        assert result["p_value"] is not None
        assert result["n_obs"] == 100

    def test_below_minimum(self):
        spreads = pd.Series([-1.0] * 10)
        result = wilcoxon_test(spreads, min_obs=30)
        assert result["stat"] is None
        assert result["p_value"] is None

    def test_all_zero_spreads(self):
        spreads = pd.Series([0.0] * 50)
        result = wilcoxon_test(spreads)
        assert result["p_value"] == pytest.approx(1.0)
        assert result["significant_05"] == False

    def test_p_value_range(self):
        rng = np.random.default_rng(0)
        spreads = pd.Series(rng.normal(-5, 3, 50))
        result = wilcoxon_test(spreads)
        if result["p_value"] is not None:
            assert 0.0 <= result["p_value"] <= 1.0


class TestRollingZScore:
    def test_strongly_negative(self):
        # Series with non-zero variance; current value far below the mean
        spreads = pd.Series([0.0, 1.0, -1.0] * 33 + [0.0])  # 100 values, mean~0, std~0.82
        z = rolling_zscore(spreads, current_spread=-100.0)
        assert z is not None
        assert z < -5

    def test_none_on_zero_variance(self):
        spreads = pd.Series([5.0] * 50)
        z = rolling_zscore(spreads, current_spread=5.0)
        assert z is None  # zero std

    def test_none_below_minimum(self):
        spreads = pd.Series([-1.0] * 10)
        z = rolling_zscore(spreads)
        assert z is None


class TestConsistencyScore:
    def _build_spreads(self, n_weeks: int, biased: bool) -> pd.DataFrame:
        rows = []
        base = pd.Timestamp("2024-01-01")
        rng = np.random.default_rng(42)
        for week in range(n_weeks):
            for day in range(7):
                d = base + pd.Timedelta(weeks=week, days=day)
                for he in range(1, 9):
                    spread = rng.normal(-5, 2) if biased else rng.normal(0, 5)
                    rows.append(
                        {"interval_date": d, "spread": spread, "scarcity_flag": False}
                    )
        return pd.DataFrame(rows)

    def test_high_consistency_when_biased(self):
        df = self._build_spreads(12, biased=True)
        score = consistency_score(df, trailing_weeks=12, min_weeks=8)
        assert score is not None
        assert score > 0.7

    def test_low_consistency_when_unbiased(self):
        df = self._build_spreads(12, biased=False)
        score = consistency_score(df, trailing_weeks=12, min_weeks=8)
        # With random 0-mean spreads, score should be low
        if score is not None:
            assert score < 0.8  # not reliably high

    def test_returns_none_below_min_weeks(self):
        df = self._build_spreads(5, biased=True)
        score = consistency_score(df, trailing_weeks=12, min_weeks=8)
        assert score is None

    def test_empty_returns_none(self):
        assert consistency_score(pd.DataFrame()) is None


class TestConstraintCorrelation:
    def test_positive_correlation(self):
        rng = np.random.default_rng(42)
        flags = pd.Series(rng.integers(0, 2, 100).astype(float))
        spreads = flags * -10 + rng.normal(0, 1, 100)
        r = constraint_correlation(spreads, flags)
        assert r is not None
        assert r > 0.5

    def test_none_on_zero_variance_flags(self):
        spreads = pd.Series([5.0] * 50)
        flags = pd.Series([0.0] * 50)
        r = constraint_correlation(spreads, flags)
        assert r is None

    def test_none_below_minimum(self):
        spreads = pd.Series([1.0] * 10)
        flags = pd.Series([0.0, 1.0] * 5)
        r = constraint_correlation(spreads, flags)
        assert r is None


class TestComputeNodeStats:
    def _synthetic_spreads(self, n: int = 100, biased: bool = True) -> pd.DataFrame:
        rng = np.random.default_rng(7)
        d = pd.date_range("2024-01-01", periods=n, freq="h")
        spreads = rng.normal(-8, 4, n) if biased else rng.normal(0, 5, n)
        return pd.DataFrame(
            {
                "interval_date": d.date,
                "hour_ending": [i % 24 + 1 for i in range(n)],
                "spread": spreads,
                "da_lt_rt": spreads < 0,
                "scarcity_flag": [False] * n,
            }
        )

    def test_biased_node_stats(self):
        df = self._synthetic_spreads(biased=True)
        stats = compute_node_stats(df)
        assert stats["sign_rate"] is not None
        assert stats["sign_rate"] > 0.5
        assert stats["n_obs"] >= 100

    def test_all_keys_present(self):
        df = self._synthetic_spreads()
        stats = compute_node_stats(df)
        for key in ("sign_rate", "wilcoxon_p", "mean_spread", "n_obs",
                    "consistency_score", "constraint_corr"):
            assert key in stats
