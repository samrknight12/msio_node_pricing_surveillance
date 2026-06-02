"""
DuckDB storage layer.

All writes are upserts — running the pipeline twice for the same date
produces identical database state (idempotency guarantee).

Tables
------
lmp_hourly        : raw DA and RT LMP per node/date/hour
da_rt_spreads     : computed spreads (DA - RT) with filter flags
node_statistics   : rolling stats per node/stratum
alert_history     : tier classifications over time
"""

import logging
from datetime import date
from pathlib import Path
from typing import Optional

import duckdb
import pandas as pd

logger = logging.getLogger(__name__)

# Sentinel values used in composite PKs where NULL is not allowed
_NULL_INT = -1
_NULL_STR = ""

_DDL = """
CREATE TABLE IF NOT EXISTS lmp_hourly (
    node_id      VARCHAR   NOT NULL,
    interval_date DATE     NOT NULL,
    hour_ending  INTEGER   NOT NULL,
    lmp          DOUBLE,
    mcc          DOUBLE,
    mlc          DOUBLE,
    market_type  VARCHAR   NOT NULL,
    PRIMARY KEY (node_id, interval_date, hour_ending, market_type)
);

CREATE TABLE IF NOT EXISTS da_rt_spreads (
    node_id       VARCHAR  NOT NULL,
    interval_date DATE     NOT NULL,
    hour_ending   INTEGER  NOT NULL,
    da_lmp        DOUBLE,
    rt_lmp        DOUBLE,
    spread        DOUBLE,
    abs_spread    DOUBLE,
    da_lt_rt      BOOLEAN,
    scarcity_flag BOOLEAN  DEFAULT FALSE,
    make_whole_flag BOOLEAN DEFAULT FALSE,
    PRIMARY KEY (node_id, interval_date, hour_ending)
);

CREATE TABLE IF NOT EXISTS node_statistics (
    node_id             VARCHAR NOT NULL,
    hour_ending         INTEGER NOT NULL DEFAULT -1,
    day_type            VARCHAR NOT NULL DEFAULT '',
    season              VARCHAR NOT NULL DEFAULT '',
    run_date            DATE    NOT NULL,
    n_obs               INTEGER,
    sign_rate           DOUBLE,
    wilcoxon_stat       DOUBLE,
    wilcoxon_p          DOUBLE,
    mean_spread         DOUBLE,
    median_spread       DOUBLE,
    p75_spread          DOUBLE,
    p90_spread          DOUBLE,
    z_score             DOUBLE,
    consistency_score   DOUBLE,
    constraint_corr     DOUBLE,
    PRIMARY KEY (node_id, hour_ending, day_type, season, run_date)
);

CREATE TABLE IF NOT EXISTS alert_history (
    id            INTEGER PRIMARY KEY,
    node_id       VARCHAR NOT NULL,
    run_date      DATE    NOT NULL,
    tier          VARCHAR NOT NULL,
    sign_rate     DOUBLE,
    p_value       DOUBLE,
    n_obs         INTEGER,
    mean_spread   DOUBLE,
    top_constraint VARCHAR,
    stratum_desc  VARCHAR,
    hour_ending   INTEGER,
    day_type      VARCHAR,
    season        VARCHAR,
    entered_tier  BOOLEAN DEFAULT TRUE,
    exited_tier   BOOLEAN DEFAULT FALSE
);

CREATE SEQUENCE IF NOT EXISTS alert_history_seq START 1;
"""


class Database:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: Optional[duckdb.DuckDBPyConnection] = None

    # ─── Connection lifecycle ─────────────────────────────────────────────────

    def connect(self) -> "Database":
        self._conn = duckdb.connect(str(self.db_path))
        self._conn.execute(_DDL)
        return self

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "Database":
        return self.connect()

    def __exit__(self, *_) -> None:
        self.close()

    @property
    def conn(self) -> duckdb.DuckDBPyConnection:
        if self._conn is None:
            raise RuntimeError("Database not connected — use `with Database(...) as db:`")
        return self._conn

    # ─── Upsert helpers ───────────────────────────────────────────────────────

    def upsert_lmp(self, df: pd.DataFrame) -> int:
        """
        Upsert lmp_hourly rows from df.
        Duplicate (node_id, interval_date, hour_ending, market_type) tuples are
        overwritten, guaranteeing idempotency.
        """
        if df.empty:
            return 0

        required = ["node_id", "interval_date", "hour_ending", "lmp", "mcc", "mlc", "market_type"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"upsert_lmp: missing columns {missing}")

        df = df[required].copy()
        df["interval_date"] = pd.to_datetime(df["interval_date"]).dt.date
        df["hour_ending"] = df["hour_ending"].astype(int)

        self.conn.register("_lmp_staging", df)
        self.conn.execute("""
            INSERT INTO lmp_hourly
                SELECT node_id, interval_date, hour_ending, lmp, mcc, mlc, market_type
                FROM _lmp_staging
            ON CONFLICT (node_id, interval_date, hour_ending, market_type)
            DO UPDATE SET lmp = excluded.lmp, mcc = excluded.mcc, mlc = excluded.mlc
        """)
        n = len(df)
        logger.debug("upsert_lmp: %d rows", n)
        return n

    def upsert_spreads(self, df: pd.DataFrame) -> int:
        """Upsert da_rt_spreads. df must contain all spread columns."""
        if df.empty:
            return 0

        required = [
            "node_id", "interval_date", "hour_ending",
            "da_lmp", "rt_lmp", "spread", "abs_spread", "da_lt_rt",
            "scarcity_flag", "make_whole_flag",
        ]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"upsert_spreads: missing columns {missing}")

        df = df[required].copy()
        df["interval_date"] = pd.to_datetime(df["interval_date"]).dt.date

        self.conn.register("_spread_staging", df)
        self.conn.execute("""
            INSERT INTO da_rt_spreads
                SELECT * FROM _spread_staging
            ON CONFLICT (node_id, interval_date, hour_ending)
            DO UPDATE SET
                da_lmp = excluded.da_lmp,
                rt_lmp = excluded.rt_lmp,
                spread = excluded.spread,
                abs_spread = excluded.abs_spread,
                da_lt_rt = excluded.da_lt_rt,
                scarcity_flag = excluded.scarcity_flag,
                make_whole_flag = excluded.make_whole_flag
        """)
        return len(df)

    def upsert_statistics(self, df: pd.DataFrame) -> int:
        """Upsert node_statistics. NULL stratum dimensions use sentinel values."""
        if df.empty:
            return 0

        # Fill sentinels for NULL stratum keys
        df = df.copy()
        df["hour_ending"] = df.get("hour_ending", _NULL_INT).fillna(_NULL_INT).astype(int)
        df["day_type"] = df.get("day_type", _NULL_STR).fillna(_NULL_STR).astype(str)
        df["season"] = df.get("season", _NULL_STR).fillna(_NULL_STR).astype(str)
        df["run_date"] = pd.to_datetime(df["run_date"]).dt.date

        self.conn.register("_stats_staging", df)
        cols = [
            "node_id", "hour_ending", "day_type", "season", "run_date",
            "n_obs", "sign_rate", "wilcoxon_stat", "wilcoxon_p",
            "mean_spread", "median_spread", "p75_spread", "p90_spread",
            "z_score", "consistency_score", "constraint_corr",
        ]
        present = [c for c in cols if c in df.columns]
        col_list = ", ".join(present)
        update_set = ", ".join(
            f"{c} = excluded.{c}" for c in present
            if c not in ("node_id", "hour_ending", "day_type", "season", "run_date")
        )
        self.conn.execute(f"""
            INSERT INTO node_statistics ({col_list})
                SELECT {col_list} FROM _stats_staging
            ON CONFLICT (node_id, hour_ending, day_type, season, run_date)
            DO UPDATE SET {update_set}
        """)
        return len(df)

    def append_alerts(self, df: pd.DataFrame) -> int:
        """Insert new alert_history rows (never updates — history is append-only)."""
        if df.empty:
            return 0
        df = df.copy()
        df["run_date"] = pd.to_datetime(df["run_date"]).dt.date
        # Assign sequential IDs
        max_id = self.conn.execute(
            "SELECT COALESCE(MAX(id), 0) FROM alert_history"
        ).fetchone()[0]
        df.insert(0, "id", range(max_id + 1, max_id + 1 + len(df)))
        self.conn.register("_alert_staging", df)
        self.conn.execute("INSERT INTO alert_history SELECT * FROM _alert_staging")
        return len(df)

    # ─── Query helpers ────────────────────────────────────────────────────────

    def get_spreads(
        self,
        nodes: Optional[list[str]] = None,
        start: Optional[date] = None,
        end: Optional[date] = None,
        exclude_scarcity: bool = True,
    ) -> pd.DataFrame:
        """Return da_rt_spreads filtered by optional node list and date range."""
        clauses = []
        if exclude_scarcity:
            clauses.append("scarcity_flag = FALSE")
        if nodes:
            placeholders = ", ".join(f"'{n}'" for n in nodes)
            clauses.append(f"node_id IN ({placeholders})")
        if start:
            clauses.append(f"interval_date >= '{start}'")
        if end:
            clauses.append(f"interval_date <= '{end}'")
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        return self.conn.execute(
            f"SELECT * FROM da_rt_spreads {where} ORDER BY node_id, interval_date, hour_ending"
        ).df()

    def get_lmp(
        self,
        market_type: str,
        nodes: Optional[list[str]] = None,
        start: Optional[date] = None,
        end: Optional[date] = None,
    ) -> pd.DataFrame:
        clauses = [f"market_type = '{market_type}'"]
        if nodes:
            placeholders = ", ".join(f"'{n}'" for n in nodes)
            clauses.append(f"node_id IN ({placeholders})")
        if start:
            clauses.append(f"interval_date >= '{start}'")
        if end:
            clauses.append(f"interval_date <= '{end}'")
        where = "WHERE " + " AND ".join(clauses)
        return self.conn.execute(
            f"SELECT * FROM lmp_hourly {where} ORDER BY node_id, interval_date, hour_ending"
        ).df()

    def get_statistics(
        self,
        run_date: Optional[date] = None,
        nodes: Optional[list[str]] = None,
    ) -> pd.DataFrame:
        clauses = []
        if run_date:
            clauses.append(f"run_date = '{run_date}'")
        if nodes:
            placeholders = ", ".join(f"'{n}'" for n in nodes)
            clauses.append(f"node_id IN ({placeholders})")
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        df = self.conn.execute(f"SELECT * FROM node_statistics {where}").df()
        # Restore sentinels to None for downstream code
        df["hour_ending"] = df["hour_ending"].replace(_NULL_INT, None)
        df["day_type"] = df["day_type"].replace(_NULL_STR, None)
        df["season"] = df["season"].replace(_NULL_STR, None)
        return df

    def get_alert_history(self, days: int = 30) -> pd.DataFrame:
        return self.conn.execute(f"""
            SELECT * FROM alert_history
            WHERE run_date >= CURRENT_DATE - INTERVAL '{days} days'
            ORDER BY run_date DESC, tier, node_id
        """).df()

    def get_nodes_at_tier(self, tier: str, run_date: Optional[date] = None) -> pd.DataFrame:
        date_clause = f"AND run_date = '{run_date}'" if run_date else ""
        return self.conn.execute(f"""
            SELECT DISTINCT node_id, tier, sign_rate, p_value, n_obs, mean_spread
            FROM alert_history
            WHERE tier = '{tier}' {date_clause}
            ORDER BY sign_rate DESC
        """).df()

    def date_is_complete(self, target_date: date, nodes: list[str]) -> bool:
        """True if all nodes have both DA and RT data for target_date."""
        if not nodes:
            return False
        n_expected = len(nodes) * 24 * 2  # 24 hours × DA + RT
        result = self.conn.execute(f"""
            SELECT COUNT(*) FROM lmp_hourly
            WHERE interval_date = '{target_date}'
            AND node_id IN ({', '.join(f"'{n}'" for n in nodes)})
        """).fetchone()[0]
        return result >= n_expected

    def node_spread_history(self, node_id: str) -> pd.DataFrame:
        """Full spread history for a single node, scarcity excluded."""
        return self.conn.execute(f"""
            SELECT * FROM da_rt_spreads
            WHERE node_id = '{node_id}' AND scarcity_flag = FALSE
            ORDER BY interval_date, hour_ending
        """).df()
