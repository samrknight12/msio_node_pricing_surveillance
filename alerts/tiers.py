"""
Alert tier classification.

Tiers (WATCH → FLAG → ALERT → CRITICAL) are evaluated in sequence.
A node must satisfy ALL conditions for its tier. Thresholds are read from
settings.yaml and never hardcoded here.

Seam nodes use elevated thresholds (multiplied by seam_alert_threshold_multiplier)
because M2M redispatch at MISO/PJM interfaces can cause RT deviation that is NOT
a MISO model error.
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

TIER_ORDER = ["CRITICAL", "ALERT", "FLAG", "WATCH", "NONE"]


@dataclass
class AlertResult:
    node_id: str
    tier: str  # WATCH / FLAG / ALERT / CRITICAL / NONE
    sign_rate: Optional[float]
    p_value: Optional[float]
    n_obs: Optional[int]
    mean_spread: Optional[float]
    consistency_score: Optional[float]
    constraint_corr: Optional[float]
    top_constraint: Optional[str]
    hour_ending: Optional[int]
    day_type: Optional[str]
    season: Optional[str]
    adjacent_flagged: int = 0
    is_seam: bool = False
    reasons: list[str] = field(default_factory=list)

    @property
    def tier_rank(self) -> int:
        return TIER_ORDER.index(self.tier) if self.tier in TIER_ORDER else len(TIER_ORDER)


def _thresholds(config: dict, is_seam: bool) -> dict:
    """Return alert threshold dict, applying seam multiplier if needed."""
    thr = config.get("alert_thresholds", {})
    multiplier = config.get("seam_alert_threshold_multiplier", 1.0) if is_seam else 1.0

    def _tier(name: str) -> dict:
        t = thr.get(name, {})
        adjusted = {}
        for k, v in t.items():
            # Apply multiplier to sign_rate threshold and invert for p_value
            if k == "sign_rate":
                adjusted[k] = min(v * multiplier, 0.99)
            elif k == "p_value":
                # Tighter threshold = smaller p_value; divide for seam nodes
                adjusted[k] = v / multiplier
            else:
                adjusted[k] = v
        return adjusted

    return {
        "watch": _tier("watch"),
        "flag": _tier("flag"),
        "alert": _tier("alert"),
        "critical": thr.get("critical", {}),
    }


def classify_node(
    stats: dict,
    config: dict,
    adjacent_flagged_nodes: int = 0,
    top_constraint: Optional[str] = None,
    seam_nodes: Optional[list[str]] = None,
) -> AlertResult:
    """
    Classify a single node/stratum stat dict into a tier.

    Parameters
    ----------
    stats : dict from statistics.compute_node_stats() with keys:
            node_id, hour_ending, day_type, season, n_obs, sign_rate,
            wilcoxon_p, mean_spread, consistency_score, constraint_corr
    config : full settings dict
    adjacent_flagged_nodes : count of FLAG+ neighbors (for CRITICAL)
    top_constraint : name of the most correlated constraint (for CRITICAL payload)
    seam_nodes : list of seam node IDs
    """
    node_id = stats.get("node_id", "")
    effective_seam = seam_nodes if seam_nodes is not None else config.get("seam_nodes", [])
    is_seam = node_id in effective_seam
    thr = _thresholds(config, is_seam)

    sr = stats.get("sign_rate")
    p = stats.get("wilcoxon_p")
    n = stats.get("n_obs") or 0
    mean_abs = abs(stats.get("mean_spread") or 0.0)
    cons = stats.get("consistency_score")
    corr = stats.get("constraint_corr")

    result = AlertResult(
        node_id=node_id,
        tier="NONE",
        sign_rate=sr,
        p_value=p,
        n_obs=n,
        mean_spread=stats.get("mean_spread"),
        consistency_score=cons,
        constraint_corr=corr,
        top_constraint=top_constraint,
        hour_ending=stats.get("hour_ending"),
        day_type=stats.get("day_type"),
        season=stats.get("season"),
        adjacent_flagged=adjacent_flagged_nodes,
        is_seam=is_seam,
    )

    if sr is None or p is None:
        result.reasons.append("Insufficient observations for stats")
        return result

    # ── WATCH ──────────────────────────────────────────────────────────────
    wt = thr["watch"]
    if sr > wt.get("sign_rate", 0.60) and p < wt.get("p_value", 0.10) and n >= wt.get("n_obs", 30):
        result.tier = "WATCH"
    else:
        if sr <= wt.get("sign_rate", 0.60):
            result.reasons.append(f"sign_rate {sr:.3f} ≤ {wt.get('sign_rate', 0.60)}")
        if p >= wt.get("p_value", 0.10):
            result.reasons.append(f"p_value {p:.4f} ≥ {wt.get('p_value', 0.10)}")
        if n < wt.get("n_obs", 30):
            result.reasons.append(f"n_obs {n} < {wt.get('n_obs', 30)}")
        return result

    # ── FLAG ───────────────────────────────────────────────────────────────
    fl = thr["flag"]
    if sr > fl.get("sign_rate", 0.65) and p < fl.get("p_value", 0.05) and n >= fl.get("n_obs", 60):
        result.tier = "FLAG"
    else:
        return result

    # ── ALERT ──────────────────────────────────────────────────────────────
    al = thr["alert"]
    if (
        sr > al.get("sign_rate", 0.70)
        and p < al.get("p_value", 0.01)
        and n >= al.get("n_obs", 90)
        and mean_abs > al.get("mean_spread_abs", 10.0)
    ):
        result.tier = "ALERT"
    else:
        return result

    # ── CRITICAL ───────────────────────────────────────────────────────────
    cr = thr["critical"]
    if (
        cons is not None
        and cons > cr.get("consistency_score", 0.75)
        and corr is not None
        and corr > cr.get("constraint_correlation", 0.40)
        and adjacent_flagged_nodes >= cr.get("adjacent_flagged_nodes", 3)
    ):
        result.tier = "CRITICAL"

    return result


def classify_all(
    statistics_df: pd.DataFrame,
    config: dict,
    constraint_module=None,
) -> list[AlertResult]:
    """
    Classify every row in statistics_df and return a list of AlertResult objects.

    For CRITICAL evaluation, cluster detection is run across FLAG+ nodes to
    count adjacent flagged neighbors.

    Parameters
    ----------
    statistics_df : output of db.get_statistics() (all nodes, current run_date)
    config : full settings dict
    constraint_module : ConstraintModule instance (for adjacency + top constraint)
    """
    seam_nodes = config.get("seam_nodes", [])
    adjacency = config.get("adjacency_list", {})
    results: list[AlertResult] = []

    # First pass: classify without adjacency count
    first_pass: list[AlertResult] = []
    for _, row in statistics_df.iterrows():
        r = classify_node(row.to_dict(), config, seam_nodes=seam_nodes)
        first_pass.append(r)

    # Determine which nodes are at FLAG or above (for cluster detection)
    flagged_nodes = {
        r.node_id
        for r in first_pass
        if r.tier in ("FLAG", "ALERT", "CRITICAL")
    }

    # Second pass: re-classify ALERT nodes with adjacency count for CRITICAL
    for r in first_pass:
        if r.tier == "ALERT":
            neighbors = adjacency.get(r.node_id, [])
            if constraint_module:
                neighbors = constraint_module.adjacent_nodes(r.node_id)
            adjacent_flagged = len([n for n in neighbors if n in flagged_nodes])
            top_constraint = None
            if constraint_module:
                corr_matrix = constraint_module.get_constraint_correlation_matrix(
                    r.node_id, pd.DataFrame()
                )
                if not corr_matrix.empty:
                    top_constraint = str(corr_matrix.iloc[0]["constraint_name"])

            re_classified = classify_node(
                r.__dict__,
                config,
                adjacent_flagged_nodes=adjacent_flagged,
                top_constraint=top_constraint,
                seam_nodes=seam_nodes,
            )
            results.append(re_classified)
        else:
            results.append(r)

    return results


def results_to_dataframe(
    results: list[AlertResult], run_date
) -> pd.DataFrame:
    """Convert list[AlertResult] to a DataFrame for db.append_alerts()."""
    rows = []
    for r in results:
        rows.append(
            {
                "node_id": r.node_id,
                "run_date": run_date,
                "tier": r.tier,
                "sign_rate": r.sign_rate,
                "p_value": r.p_value,
                "n_obs": r.n_obs,
                "mean_spread": r.mean_spread,
                "top_constraint": r.top_constraint,
                "stratum_desc": _stratum_label(r),
                "hour_ending": r.hour_ending,
                "day_type": r.day_type,
                "season": r.season,
                "entered_tier": True,
                "exited_tier": False,
            }
        )
    return pd.DataFrame(rows)


def _stratum_label(r: AlertResult) -> str:
    parts = []
    if r.hour_ending is not None and r.hour_ending >= 0:
        parts.append(f"HE{r.hour_ending}")
    if r.day_type:
        parts.append(r.day_type)
    if r.season:
        parts.append(r.season)
    return "/".join(parts) if parts else "aggregate"


def tier_summary(results: list[AlertResult]) -> dict[str, int]:
    """Count nodes at each tier (NONE excluded)."""
    counts: dict[str, int] = {t: 0 for t in TIER_ORDER if t != "NONE"}
    for r in results:
        if r.tier != "NONE":
            counts[r.tier] = counts.get(r.tier, 0) + 1
    return counts
