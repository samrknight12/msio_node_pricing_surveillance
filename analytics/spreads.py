"""
DA-RT spread computation.

spread = DA_LMP - RT_LMP  (negative → DA underpriced relative to RT = primary signal)

Key outputs
-----------
- per-hour spread, abs_spread, directional flag (da_lt_rt)
- scarcity_flag: RT > $500 (quarantine — not a model error)
- rolling 30/60/90-day aggregates per node
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_spreads(
    da: pd.DataFrame,
    rt: pd.DataFrame,
    scarcity_threshold: float = 500.0,
) -> pd.DataFrame:
    """
    Join DA and RT DataFrames on (node_id, interval_date, hour_ending) and
    compute spread metrics. Returns a DataFrame suitable for upsert_spreads().

    Parameters
    ----------
    da, rt : DataFrames with columns [node_id, interval_date, hour_ending, lmp, ...]
    scarcity_threshold : RT LMP above this value flags the hour as a scarcity event.
    """
    if da.empty or rt.empty:
        logger.warning("compute_spreads: empty DA or RT input")
        return pd.DataFrame()

    da_clean = da[["node_id", "interval_date", "hour_ending", "lmp"]].copy()
    rt_clean = rt[["node_id", "interval_date", "hour_ending", "lmp"]].copy()
    da_clean = da_clean.rename(columns={"lmp": "da_lmp"})
    rt_clean = rt_clean.rename(columns={"lmp": "rt_lmp"})

    merged = pd.merge(
        da_clean, rt_clean,
        on=["node_id", "interval_date", "hour_ending"],
        how="inner",
    )
    if merged.empty:
        logger.warning(
            "compute_spreads: DA/RT join produced no rows — check node_id and date alignment"
        )
        return pd.DataFrame()

    merged["spread"] = merged["da_lmp"] - merged["rt_lmp"]
    merged["abs_spread"] = merged["spread"].abs()
    merged["da_lt_rt"] = merged["spread"] < 0
    merged["scarcity_flag"] = merged["rt_lmp"] > scarcity_threshold
    merged["make_whole_flag"] = False  # populated by make_whole module when available

    n_scarcity = merged["scarcity_flag"].sum()
    if n_scarcity:
        logger.info(
            "compute_spreads: %d scarcity hours quarantined (RT > $%.0f)",
            n_scarcity, scarcity_threshold,
        )

    return merged[
        [
            "node_id", "interval_date", "hour_ending",
            "da_lmp", "rt_lmp", "spread", "abs_spread",
            "da_lt_rt", "scarcity_flag", "make_whole_flag",
        ]
    ].reset_index(drop=True)


def rolling_spread_metrics(
    spreads: pd.DataFrame,
    windows: list[int],
    as_of: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """
    Compute rolling mean/std/sign_rate for each node over each window (days).

    Returns a DataFrame indexed by [node_id, window_days] with columns:
    mean_spread, std_spread, sign_rate, n_obs, window_start, window_end.
    """
    if spreads.empty:
        return pd.DataFrame()

    spreads = spreads.copy()
    spreads["interval_date"] = pd.to_datetime(spreads["interval_date"])
    spreads = spreads[~spreads["scarcity_flag"]]  # exclude scarcity events

    if as_of is None:
        as_of = spreads["interval_date"].max()
    else:
        as_of = pd.Timestamp(as_of)

    rows = []
    for window in windows:
        cutoff = as_of - pd.Timedelta(days=window)
        window_data = spreads[spreads["interval_date"] >= cutoff]
        if window_data.empty:
            continue
        grp = window_data.groupby("node_id")["spread"]
        agg = pd.DataFrame(
            {
                "mean_spread": grp.mean(),
                "std_spread": grp.std(),
                "n_obs": grp.count(),
            }
        )
        agg["sign_rate"] = (
            window_data[window_data["da_lt_rt"]].groupby("node_id").size()
            / agg["n_obs"]
        ).fillna(0.0)
        agg["window_days"] = window
        agg["window_start"] = cutoff.date()
        agg["window_end"] = as_of.date()
        rows.append(agg.reset_index())

    if not rows:
        return pd.DataFrame()

    return pd.concat(rows, ignore_index=True)


def node_spread_summary(spreads: pd.DataFrame) -> pd.DataFrame:
    """
    Per-node overall spread summary (unfiltered by window).
    Returns [node_id, n_obs, mean_spread, median_spread, p75_spread, p90_spread, sign_rate].
    """
    if spreads.empty:
        return pd.DataFrame()

    clean = spreads[~spreads["scarcity_flag"]]

    def _summarize(g: pd.DataFrame) -> pd.Series:
        return pd.Series(
            {
                "n_obs": len(g),
                "mean_spread": g["spread"].mean(),
                "median_spread": g["spread"].median(),
                "p75_spread": g["spread"].quantile(0.75),
                "p90_spread": g["spread"].quantile(0.90),
                "sign_rate": (g["da_lt_rt"].sum() / len(g)) if len(g) else np.nan,
            }
        )

    return clean.groupby("node_id").apply(_summarize, include_groups=False).reset_index()
