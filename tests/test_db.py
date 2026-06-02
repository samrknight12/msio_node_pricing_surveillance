"""Unit tests for data/storage/db.py — idempotency and upsert correctness."""

import pytest
import pandas as pd
from datetime import date
from pathlib import Path

from data.storage.db import Database


@pytest.fixture
def db(tmp_path):
    db_path = tmp_path / "test.duckdb"
    with Database(db_path) as d:
        yield d


def _lmp_row(node_id: str, d: date, he: int, lmp: float, market_type: str) -> dict:
    return {
        "node_id": node_id,
        "interval_date": d,
        "hour_ending": he,
        "lmp": lmp,
        "mcc": 0.1,
        "mlc": -0.1,
        "market_type": market_type,
    }


def _make_lmp_df(nodes, d, market_type, lmp_value=30.0):
    rows = [_lmp_row(n, d, he, lmp_value, market_type)
            for n in nodes for he in range(1, 25)]
    return pd.DataFrame(rows)


class TestUpsertLmp:
    def test_rows_inserted(self, db):
        df = _make_lmp_df(["NODE_A"], date(2024, 1, 1), "DA")
        n = db.upsert_lmp(df)
        assert n == 24

    def test_idempotent_double_insert(self, db):
        df = _make_lmp_df(["NODE_A"], date(2024, 1, 1), "DA")
        db.upsert_lmp(df)
        db.upsert_lmp(df)  # second insert should not duplicate
        result = db.get_lmp("DA", nodes=["NODE_A"])
        assert len(result) == 24  # still only 24 rows

    def test_idempotent_with_same_key_different_value(self, db):
        df1 = _make_lmp_df(["NODE_A"], date(2024, 1, 1), "DA", lmp_value=30.0)
        df2 = _make_lmp_df(["NODE_A"], date(2024, 1, 1), "DA", lmp_value=35.0)
        db.upsert_lmp(df1)
        db.upsert_lmp(df2)
        result = db.get_lmp("DA", nodes=["NODE_A"])
        assert len(result) == 24
        assert (result["lmp"] == 35.0).all()  # latest value wins

    def test_different_market_types_coexist(self, db):
        da = _make_lmp_df(["NODE_A"], date(2024, 1, 1), "DA")
        rt = _make_lmp_df(["NODE_A"], date(2024, 1, 1), "RT")
        db.upsert_lmp(da)
        db.upsert_lmp(rt)
        all_rows = db.get_lmp("DA", nodes=["NODE_A"])
        rt_rows = db.get_lmp("RT", nodes=["NODE_A"])
        assert len(all_rows) == 24
        assert len(rt_rows) == 24

    def test_missing_columns_raises(self, db):
        bad_df = pd.DataFrame([{"node_id": "A", "interval_date": date(2024, 1, 1)}])
        with pytest.raises(ValueError):
            db.upsert_lmp(bad_df)

    def test_multiple_nodes(self, db):
        df = _make_lmp_df(["NODE_A", "NODE_B"], date(2024, 1, 1), "DA")
        n = db.upsert_lmp(df)
        assert n == 48
        result = db.get_lmp("DA")
        assert len(result) == 48


class TestUpsertSpreads:
    def _spread_df(self, nodes, d):
        rows = []
        for node in nodes:
            for he in range(1, 25):
                rows.append(
                    {
                        "node_id": node,
                        "interval_date": d,
                        "hour_ending": he,
                        "da_lmp": 30.0,
                        "rt_lmp": 25.0,
                        "spread": 5.0,
                        "abs_spread": 5.0,
                        "da_lt_rt": False,
                        "scarcity_flag": False,
                        "make_whole_flag": False,
                    }
                )
        return pd.DataFrame(rows)

    def test_upsert_and_retrieve(self, db):
        df = self._spread_df(["NODE_A"], date(2024, 1, 1))
        db.upsert_spreads(df)
        result = db.get_spreads(nodes=["NODE_A"])
        assert len(result) == 24

    def test_idempotent(self, db):
        df = self._spread_df(["NODE_A"], date(2024, 1, 1))
        db.upsert_spreads(df)
        db.upsert_spreads(df)
        result = db.get_spreads(nodes=["NODE_A"])
        assert len(result) == 24


class TestDateIsComplete:
    def test_complete_when_all_nodes_loaded(self, db):
        nodes = ["NODE_A", "NODE_B"]
        for mtype in ("DA", "RT"):
            db.upsert_lmp(_make_lmp_df(nodes, date(2024, 1, 1), mtype))
        assert db.date_is_complete(date(2024, 1, 1), nodes)

    def test_incomplete_when_only_da(self, db):
        nodes = ["NODE_A"]
        db.upsert_lmp(_make_lmp_df(nodes, date(2024, 1, 1), "DA"))
        assert not db.date_is_complete(date(2024, 1, 1), nodes)

    def test_incomplete_empty_db(self, db):
        assert not db.date_is_complete(date(2024, 1, 1), ["NODE_A"])


class TestAlertHistory:
    def test_append_and_retrieve(self, db):
        df = pd.DataFrame(
            [
                {
                    "node_id": "NODE_A",
                    "run_date": date(2024, 1, 1),
                    "tier": "FLAG",
                    "sign_rate": 0.67,
                    "p_value": 0.03,
                    "n_obs": 70,
                    "mean_spread": -8.0,
                    "top_constraint": None,
                    "stratum_desc": "aggregate",
                    "hour_ending": None,
                    "day_type": None,
                    "season": None,
                    "entered_tier": True,
                    "exited_tier": False,
                }
            ]
        )
        db.append_alerts(df)
        result = db.get_alert_history(days=9999)
        assert len(result) == 1
        assert result.iloc[0]["tier"] == "FLAG"

    def test_sequential_ids(self, db):
        df = pd.DataFrame(
            [
                {
                    "node_id": f"NODE_{i}",
                    "run_date": date(2024, 1, 1),
                    "tier": "WATCH",
                    "sign_rate": 0.61,
                    "p_value": 0.08,
                    "n_obs": 35,
                    "mean_spread": -3.0,
                    "top_constraint": None,
                    "stratum_desc": "aggregate",
                    "hour_ending": None,
                    "day_type": None,
                    "season": None,
                    "entered_tier": True,
                    "exited_tier": False,
                }
                for i in range(3)
            ]
        )
        db.append_alerts(df)
        result = db.get_alert_history(days=9999)
        assert result["id"].nunique() == 3
