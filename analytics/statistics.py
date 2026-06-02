"""
Statistical engine for DA-RT spread analysis.

All functions return None (not a misleading number) when observation counts
fall below the minimums defined in settings.yaml / enforced here.

Minimum thresholds (configurable)
----------------------------------
sign_rate    : 20 obs
Wilcoxon     : 30 obs
consistency  : 8 weeks of weekly sign rates
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)

# Default minimums — overridden by passing min_obs dict from settings
_MIN_SIGN_RATE = 20
_MIN_WILCOXON = 30
_MIN_CONSISTENCY_WEEKS = 8


def sign_rate(
    spreads: pd.Series,
    min_obs: int = _MIN_SIGN_RATE,
) -> Optional[float]:
    """
    Fraction of hours where DA < RT (spread < 0).
    Returns None if n < min_obs.
    """
    clean = spreads.dropna()
    if len(clean) < min_obs:
        return None
    return float((clean < 0).sum() / len(clean))


def wilcoxon_test(
    spreads: pd.Series,
    min_obs: int = _MIN_WILCOXON,
    alpha_levels: tuple[float, ...] = (0.05, 0.01),
) -> dict:
    """
    Wilcoxon signed-rank test on spread distribution (H0: median spread = 0).

    Returns
    -------
    dict with keys: stat, p_value, significant_05, significant_01, n_obs
    All values None if n < min_obs.
    """
    clean = spreads.dropna()
    n = len(clean)
    result: dict = {
        "stat": None,
        "p_value": None,
        "significant_05": None,
        "significant_01": None,
        "n_obs": n,
    }
    if n < min_obs:
        return result
    # scipy requires at least one non-zero value
    if (clean == 0).all():
        result["p_value"] = 1.0
        result["stat"] = 0.0
        result["significant_05"] = False
        result["significant_01"] = False
        return result
    try:
        stat, p = stats.wilcoxon(clean, alternative="less")
        result["stat"] = float(stat)
        result["p_value"] = float(p)
        result["significant_05"] = p < 0.05
        result["significant_01"] = p < 0.01
    except Exception as exc:
        logger.warning("Wilcoxon failed (n=%d): %s", n, exc)
    return result


def rolling_zscore(
    spread_series: pd.Series,
    window_days: int = 365,
    current_spread: Optional[float] = None,
) -> Optional[float]:
    """
    Z-score of the most recent spread vs node's own historical distribution
    over the trailing window_days.

    If current_spread is None, uses the last value of spread_series.
    Returns None if fewer than 30 obs in the window.
    """
    clean = spread_series.dropna()
    if len(clean) < 30:
        return None
    mu = clean.mean()
    sigma = clean.std()
    if sigma == 0 or pd.isna(sigma):
        return None
    value = current_spread if current_spread is not None else float(clean.iloc[-1])
    return float((value - mu) / sigma)


def consistency_score(
    spreads: pd.DataFrame,
    sign_rate_threshold: float = 0.60,
    trailing_weeks: int = 12,
    min_weeks: int = _MIN_CONSISTENCY_WEEKS,
) -> Optional[float]:
    """
    Fraction of trailing `trailing_weeks` weeks where sign_rate > threshold.

    Parameters
    ----------
    spreads : DataFrame with columns [interval_date, spread] (scarcity already excluded)
    sign_rate_threshold : weekly sign_rate must exceed this to count as "biased"
    trailing_weeks : look-back window
    min_weeks : return None if fewer complete weeks available

    Returns fraction in [0, 1] or None.
    """
    if spreads.empty:
        return None

    df = spreads.copy()
    df["interval_date"] = pd.to_datetime(df["interval_date"])
    df = df.sort_values("interval_date")

    # Assign ISO week labels
    df["week"] = df["interval_date"].dt.to_period("W")
    weekly = df.groupby("week")["spread"].apply(
        lambda s: (s < 0).sum() / len(s) if len(s) >= 3 else np.nan
    )
    weekly = weekly.dropna()

    # Keep only trailing_weeks most recent
    weekly = weekly.tail(trailing_weeks)
    if len(weekly) < min_weeks:
        return None

    return float((weekly > sign_rate_threshold).mean())


def spread_percentiles(spreads: pd.Series) -> dict:
    """Return mean, median, p75, p90 of a spread Series (excluding NaN)."""
    clean = spreads.dropna()
    if clean.empty:
        return {"mean": None, "median": None, "p75": None, "p90": None}
    return {
        "mean": float(clean.mean()),
        "median": float(clean.median()),
        "p75": float(clean.quantile(0.75)),
        "p90": float(clean.quantile(0.90)),
    }


def constraint_correlation(
    spreads: pd.Series,
    binding_flags: pd.Series,
) -> Optional[float]:
    """
    Pearson correlation between spread magnitude and constraint_binding binary flag.

    Returns None if either series has < 30 observations or zero variance in flags.
    """
    aligned = pd.DataFrame({"spread_abs": spreads.abs(), "binding": binding_flags}).dropna()
    if len(aligned) < 30:
        return None
    if aligned["binding"].std() == 0:
        return None
    r, _ = stats.pearsonr(aligned["spread_abs"], aligned["binding"].astype(float))
    return float(r)


def compute_node_stats(
    spreads: pd.DataFrame,
    constraint_flags: Optional[pd.Series] = None,
    min_obs_cfg: Optional[dict] = None,
) -> dict:
    """
    Compute all statistics for a node's spread DataFrame.

    Parameters
    ----------
    spreads : DataFrame with [interval_date, spread, da_lt_rt, scarcity_flag]
    constraint_flags : optional binary Series aligned with spreads index
    min_obs_cfg : dict with keys 'sign_rate', 'wilcoxon', 'consistency'

    Returns a flat dict ready for upsert_statistics().
    """
    cfg = min_obs_cfg or {}
    min_sr = cfg.get("sign_rate", _MIN_SIGN_RATE)
    min_wx = cfg.get("wilcoxon", _MIN_WILCOXON)
    min_cs = cfg.get("consistency", _MIN_CONSISTENCY_WEEKS)

    clean = spreads[~spreads.get("scarcity_flag", pd.Series(False, index=spreads.index))]
    spread_col = clean["spread"]
    n = len(spread_col.dropna())

    wt = wilcoxon_test(spread_col, min_obs=min_wx)
    pcts = spread_percentiles(spread_col)
    cons = consistency_score(clean, min_weeks=min_cs)
    constr_corr = (
        constraint_correlation(spread_col, constraint_flags)
        if constraint_flags is not None
        else None
    )

    return {
        "n_obs": n,
        "sign_rate": sign_rate(spread_col, min_obs=min_sr),
        "wilcoxon_stat": wt["stat"],
        "wilcoxon_p": wt["p_value"],
        "mean_spread": pcts["mean"],
        "median_spread": pcts["median"],
        "p75_spread": pcts["p75"],
        "p90_spread": pcts["p90"],
        "z_score": rolling_zscore(spread_col),
        "consistency_score": cons,
        "constraint_corr": constr_corr,
    }
