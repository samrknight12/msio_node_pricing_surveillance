"""
Stratification module.

Slices spread data into independent strata before statistics are computed.
A node that looks unbiased in aggregate may be highly biased during peak hours
on summer weekdays — pooling hides this signal.

Strata dimensions
-----------------
hour_ending : each of HE1–HE24, plus "peak" (HE7-HE22) and "offpeak"
day_type    : weekday / weekend / holiday
season      : summer (Jun-Aug), winter (Dec-Feb), shoulder (Mar-May, Sep-Nov)
"""

import logging
from datetime import date
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

PEAK_HOURS = list(range(7, 23))  # HE7 through HE22 inclusive
OFFPEAK_HOURS = [h for h in range(1, 25) if h not in PEAK_HOURS]

SEASON_MAP = {
    1: "winter", 2: "winter",
    3: "shoulder", 4: "shoulder", 5: "shoulder",
    6: "summer", 7: "summer", 8: "summer",
    9: "shoulder", 10: "shoulder", 11: "shoulder",
    12: "winter",
}


def assign_strata(
    spreads: pd.DataFrame,
    nerc_holidays: Optional[list[str]] = None,
    peak_hours: Optional[list[int]] = None,
) -> pd.DataFrame:
    """
    Annotate spreads DataFrame with stratum columns:
      day_type  : "weekday" | "weekend" | "holiday"
      season    : "summer" | "winter" | "shoulder"
      is_peak   : bool

    Parameters
    ----------
    spreads : must contain [interval_date, hour_ending]
    nerc_holidays : list of YYYY-MM-DD strings to mark as holidays
    peak_hours : list of HE values considered peak (default HE7-HE22)
    """
    if spreads.empty:
        return spreads.copy()

    peak = set(peak_hours or PEAK_HOURS)
    holidays: set[date] = set()
    if nerc_holidays:
        for h in nerc_holidays:
            try:
                holidays.add(pd.Timestamp(h).date())
            except Exception:
                logger.warning("Invalid holiday date: %s", h)

    df = spreads.copy()
    df["interval_date"] = pd.to_datetime(df["interval_date"])

    dow = df["interval_date"].dt.dayofweek  # 0=Mon … 6=Sun
    cal_date = df["interval_date"].dt.date

    df["is_peak"] = df["hour_ending"].isin(peak)
    df["season"] = df["interval_date"].dt.month.map(SEASON_MAP)

    # day_type: holiday takes precedence over weekend/weekday
    def _day_type(row) -> str:
        if row["cal_date"] in holidays:
            return "holiday"
        if row["dow"] >= 5:
            return "weekend"
        return "weekday"

    df["cal_date"] = cal_date
    df["dow"] = dow
    df["day_type"] = df.apply(_day_type, axis=1)
    df = df.drop(columns=["cal_date", "dow"])
    return df


def iter_strata(
    spreads: pd.DataFrame,
    include_aggregate: bool = True,
) -> list[tuple[dict, pd.DataFrame]]:
    """
    Yield (stratum_key, stratum_df) pairs for all non-empty strata.

    stratum_key : dict with keys 'hour_ending', 'day_type', 'season'
                  (None = aggregate over that dimension)

    If include_aggregate is True, the first item is the full dataset with
    all stratum keys = None (used to store aggregate statistics).
    """
    if spreads.empty:
        return []

    required = {"interval_date", "hour_ending", "spread", "scarcity_flag", "season", "day_type"}
    missing = required - set(spreads.columns)
    if missing:
        raise ValueError(f"iter_strata: spreads missing columns {missing}")

    results = []

    if include_aggregate:
        results.append(
            ({"hour_ending": None, "day_type": None, "season": None}, spreads)
        )

    # Hour-level (within each season × day_type)
    seasons = spreads["season"].dropna().unique()
    day_types = spreads["day_type"].dropna().unique()
    hours = sorted(spreads["hour_ending"].dropna().unique())

    for season in seasons:
        for day_type in day_types:
            base = spreads[
                (spreads["season"] == season) & (spreads["day_type"] == day_type)
            ]
            if base.empty:
                continue

            # Stratum: all hours in this season × day_type
            results.append(
                (
                    {"hour_ending": None, "day_type": day_type, "season": season},
                    base,
                )
            )

            # Per-hour strata
            for he in hours:
                hour_slice = base[base["hour_ending"] == he]
                if not hour_slice.empty:
                    results.append(
                        (
                            {"hour_ending": int(he), "day_type": day_type, "season": season},
                            hour_slice,
                        )
                    )

    # Peak / off-peak aggregate across all day_types and seasons
    peak_df = spreads[spreads.get("is_peak", False) == True] if "is_peak" in spreads.columns else pd.DataFrame()
    offpeak_df = spreads[spreads.get("is_peak", False) == False] if "is_peak" in spreads.columns else pd.DataFrame()

    if not peak_df.empty:
        results.append(
            ({"hour_ending": -99, "day_type": "all", "season": "all_peak"}, peak_df)
        )
    if not offpeak_df.empty:
        results.append(
            ({"hour_ending": -98, "day_type": "all", "season": "all_offpeak"}, offpeak_df)
        )

    return results


def build_statistics_table(
    node_id: str,
    spreads: pd.DataFrame,
    run_date: date,
    compute_fn,
    nerc_holidays: Optional[list[str]] = None,
    min_obs_cfg: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Run compute_fn (from statistics.py) across all strata for node_id.
    Returns a DataFrame of stat rows ready for db.upsert_statistics().

    compute_fn signature: (spreads_df, min_obs_cfg) -> dict
    """
    if spreads.empty:
        return pd.DataFrame()

    annotated = assign_strata(spreads, nerc_holidays=nerc_holidays)
    rows = []

    for stratum_key, stratum_df in iter_strata(annotated, include_aggregate=True):
        stat = compute_fn(stratum_df, min_obs_cfg=min_obs_cfg)
        row = {
            "node_id": node_id,
            "hour_ending": stratum_key.get("hour_ending"),
            "day_type": stratum_key.get("day_type"),
            "season": stratum_key.get("season"),
            "run_date": run_date,
        }
        row.update(stat)
        rows.append(row)

    return pd.DataFrame(rows)
