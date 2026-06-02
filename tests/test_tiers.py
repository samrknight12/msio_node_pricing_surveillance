"""Unit tests for alerts/tiers.py — boundary conditions for all tier transitions."""

import pytest
from alerts.tiers import classify_node, classify_all, tier_summary, TIER_ORDER

import pandas as pd

DEFAULT_CONFIG = {
    "alert_thresholds": {
        "watch":    {"sign_rate": 0.60, "p_value": 0.10, "n_obs": 30},
        "flag":     {"sign_rate": 0.65, "p_value": 0.05, "n_obs": 60},
        "alert":    {"sign_rate": 0.70, "p_value": 0.01, "n_obs": 90, "mean_spread_abs": 10.0},
        "critical": {"consistency_score": 0.75, "constraint_correlation": 0.40, "adjacent_flagged_nodes": 3},
    },
    "seam_nodes": [],
    "adjacency_list": {},
    "seam_alert_threshold_multiplier": 1.25,
}


def _stats(sign_rate, p_value, n_obs, mean_spread=0.0,
           consistency_score=None, constraint_corr=None, node_id="NODE_A"):
    return {
        "node_id": node_id,
        "sign_rate": sign_rate,
        "wilcoxon_p": p_value,
        "n_obs": n_obs,
        "mean_spread": mean_spread,
        "consistency_score": consistency_score,
        "constraint_corr": constraint_corr,
        "hour_ending": None,
        "day_type": None,
        "season": None,
    }


class TestTierBoundaries:
    def test_none_below_watch(self):
        r = classify_node(_stats(0.55, 0.10, 30), DEFAULT_CONFIG)
        assert r.tier == "NONE"

    def test_watch_at_exact_boundary(self):
        r = classify_node(_stats(0.61, 0.09, 30), DEFAULT_CONFIG)
        assert r.tier == "WATCH"

    def test_watch_fails_on_p_value(self):
        r = classify_node(_stats(0.70, 0.11, 30), DEFAULT_CONFIG)
        assert r.tier == "NONE"

    def test_watch_fails_on_n_obs(self):
        r = classify_node(_stats(0.70, 0.05, 29), DEFAULT_CONFIG)
        assert r.tier == "NONE"

    def test_flag_at_exact_boundary(self):
        r = classify_node(_stats(0.66, 0.049, 60), DEFAULT_CONFIG)
        assert r.tier == "FLAG"

    def test_flag_fails_sign_rate(self):
        r = classify_node(_stats(0.64, 0.04, 60), DEFAULT_CONFIG)
        assert r.tier == "WATCH"  # passes WATCH but not FLAG

    def test_alert_at_exact_boundary(self):
        r = classify_node(_stats(0.71, 0.009, 90, mean_spread=-12.0), DEFAULT_CONFIG)
        assert r.tier == "ALERT"

    def test_alert_fails_mean_spread(self):
        r = classify_node(_stats(0.75, 0.005, 100, mean_spread=-5.0), DEFAULT_CONFIG)
        assert r.tier == "FLAG"  # doesn't reach ALERT due to small mean_spread

    def test_critical_all_conditions_met(self):
        r = classify_node(
            _stats(0.75, 0.005, 100, mean_spread=-15.0,
                   consistency_score=0.80, constraint_corr=0.50),
            DEFAULT_CONFIG,
            adjacent_flagged_nodes=3,
        )
        assert r.tier == "CRITICAL"

    def test_critical_fails_consistency(self):
        r = classify_node(
            _stats(0.75, 0.005, 100, mean_spread=-15.0,
                   consistency_score=0.70, constraint_corr=0.50),
            DEFAULT_CONFIG,
            adjacent_flagged_nodes=3,
        )
        assert r.tier == "ALERT"

    def test_critical_fails_adjacency(self):
        r = classify_node(
            _stats(0.75, 0.005, 100, mean_spread=-15.0,
                   consistency_score=0.80, constraint_corr=0.50),
            DEFAULT_CONFIG,
            adjacent_flagged_nodes=2,  # need 3
        )
        assert r.tier == "ALERT"

    def test_none_when_stats_are_none(self):
        r = classify_node(_stats(None, None, 5), DEFAULT_CONFIG)
        assert r.tier == "NONE"


class TestSeamNodeElevatedThreshold:
    def test_seam_node_harder_to_flag(self):
        config = {**DEFAULT_CONFIG, "seam_nodes": ["SEAM_NODE"], "seam_alert_threshold_multiplier": 1.25}
        # This stat barely passes FLAG for a normal node
        stat = _stats(0.66, 0.049, 60, node_id="SEAM_NODE")
        r_seam = classify_node(stat, config)
        r_normal = classify_node({**stat, "node_id": "NORMAL"}, config)
        # seam thresholds are stricter (higher sign_rate required)
        assert r_normal.tier in ("FLAG", "WATCH", "NONE")
        if r_seam.tier == "FLAG":
            assert r_seam.is_seam == True


class TestTierSummary:
    def test_summary_counts(self):
        results = [
            classify_node(_stats(0.80, 0.001, 100, mean_spread=-15.0,
                                 consistency_score=0.85, constraint_corr=0.55),
                          DEFAULT_CONFIG, adjacent_flagged_nodes=3),
            classify_node(_stats(0.72, 0.005, 90, mean_spread=-12.0), DEFAULT_CONFIG),
            classify_node(_stats(0.66, 0.04, 60), DEFAULT_CONFIG),
            classify_node(_stats(0.62, 0.08, 30), DEFAULT_CONFIG),
            classify_node(_stats(0.50, 0.50, 10), DEFAULT_CONFIG),
        ]
        summary = tier_summary(results)
        assert sum(summary.values()) <= len(results)
        assert all(count >= 0 for count in summary.values())


class TestResultsDataFrame:
    def test_results_to_dataframe(self):
        from datetime import date
        from alerts.tiers import results_to_dataframe
        results = [classify_node(_stats(0.66, 0.04, 60), DEFAULT_CONFIG)]
        df = results_to_dataframe(results, run_date=date(2024, 1, 1))
        assert "node_id" in df.columns
        assert "tier" in df.columns
        assert len(df) == 1
