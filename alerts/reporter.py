"""
Report generation.

Outputs per run:
  reports/YYYYMMDD_run_report.md   — markdown summary
  reports/YYYYMMDD_run_report.csv  — node_statistics export
"""

import csv
import logging
from datetime import date, datetime
from pathlib import Path
from typing import Optional

import pandas as pd

from alerts.tiers import AlertResult, TIER_ORDER, tier_summary

logger = logging.getLogger(__name__)

TIER_EMOJI = {
    "CRITICAL": "🔴",
    "ALERT":    "🟠",
    "FLAG":     "🟡",
    "WATCH":    "🔵",
    "NONE":     "⚪",
}


def _fmt(val, precision: int = 3, pct: bool = False) -> str:
    if val is None:
        return "—"
    if pct:
        return f"{val*100:.1f}%"
    if isinstance(val, float):
        return f"{val:.{precision}f}"
    return str(val)


class Reporter:
    def __init__(self, reports_dir: Path):
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    # ─── Markdown report ──────────────────────────────────────────────────────

    def write_markdown(
        self,
        run_date: date,
        results: list[AlertResult],
        statistics_df: pd.DataFrame,
        date_range: tuple[date, date],
        previous_tiers: Optional[dict[str, str]] = None,
    ) -> Path:
        """
        Generate the markdown run report.

        Parameters
        ----------
        run_date : date this pipeline ran
        results : list[AlertResult] from tiers.classify_all()
        statistics_df : full node_statistics table for this run
        date_range : (start, end) of analysis window
        previous_tiers : {node_id: tier} from last run for delta tracking
        """
        path = self.reports_dir / f"{run_date.strftime('%Y%m%d')}_run_report.md"
        lines = self._build_markdown(run_date, results, statistics_df, date_range, previous_tiers)
        path.write_text("\n".join(lines), encoding="utf-8")
        logger.info("Markdown report → %s", path)
        return path

    def _build_markdown(
        self,
        run_date: date,
        results: list[AlertResult],
        statistics_df: pd.DataFrame,
        date_range: tuple[date, date],
        previous_tiers: Optional[dict[str, str]],
    ) -> list[str]:
        start, end = date_range
        summary = tier_summary(results)
        prev = previous_tiers or {}

        lines = [
            f"# MISO DA/RT Pricing Surveillance — Run Report",
            f"",
            f"**Run date:** {run_date}  ",
            f"**Analysis window:** {start} → {end}  ",
            f"**Generated:** {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}  ",
            f"",
            f"---",
            f"",
            f"## Tier Summary",
            f"",
            f"| Tier | Count |",
            f"|------|-------|",
        ]
        for tier in ("CRITICAL", "ALERT", "FLAG", "WATCH"):
            count = summary.get(tier, 0)
            lines.append(f"| {TIER_EMOJI.get(tier, '')} {tier} | {count} |")

        lines += [
            f"",
            f"---",
            f"",
            f"## Flagged Nodes (FLAG and above)",
            f"",
        ]

        flagged = sorted(
            [r for r in results if r.tier in ("FLAG", "ALERT", "CRITICAL")],
            key=lambda r: TIER_ORDER.index(r.tier),
        )

        if flagged:
            lines += [
                "| Node | Tier | Sign Rate | p-value | n_obs | Mean Spread | Stratum | Top Constraint |",
                "|------|------|-----------|---------|-------|-------------|---------|----------------|",
            ]
            for r in flagged:
                tier_str = f"{TIER_EMOJI.get(r.tier, '')} {r.tier}"
                stratum = _stratum_label_md(r)
                lines.append(
                    f"| `{r.node_id}` | {tier_str} | {_fmt(r.sign_rate, pct=True)} | "
                    f"{_fmt(r.p_value, 4)} | {r.n_obs or '—'} | "
                    f"${_fmt(r.mean_spread, 2)} | {stratum} | {r.top_constraint or '—'} |"
                )
        else:
            lines.append("_No nodes at FLAG or above for this run._")

        # CRITICAL section with cluster map
        critical = [r for r in results if r.tier == "CRITICAL"]
        if critical:
            lines += [
                f"",
                f"---",
                f"",
                f"## CRITICAL Alerts",
                f"",
            ]
            for r in critical:
                lines += [
                    f"### `{r.node_id}`",
                    f"",
                    f"- **Sign rate:** {_fmt(r.sign_rate, pct=True)}  ",
                    f"- **p-value:** {_fmt(r.p_value, 4)}  ",
                    f"- **Consistency score:** {_fmt(r.consistency_score, pct=True)}  ",
                    f"- **Constraint correlation:** {_fmt(r.constraint_corr, 3)}  ",
                    f"- **Top constraint:** {r.top_constraint or '—'}  ",
                    f"- **Adjacent flagged nodes:** {r.adjacent_flagged}  ",
                    f"- **Stratum:** {_stratum_label_md(r)}  ",
                    f"",
                ]

        # Delta tracking
        entries, exits = _delta_changes(results, prev)
        lines += ["", "---", "", "## Tier Changes Since Last Run", ""]
        if entries:
            lines.append("**Newly entered tier:**")
            for node_id, tier in entries:
                lines.append(f"- `{node_id}` → {TIER_EMOJI.get(tier, '')} {tier}")
        if exits:
            lines.append("")
            lines.append("**Exited tier:**")
            for node_id, prev_tier in exits:
                lines.append(f"- `{node_id}` left {TIER_EMOJI.get(prev_tier, '')} {prev_tier}")
        if not entries and not exits:
            lines.append("_No tier changes from previous run._")

        lines += [
            "",
            "---",
            "",
            f"*Report generated by MISO Node Pricing Surveillance*",
        ]
        return lines

    # ─── CSV export ───────────────────────────────────────────────────────────

    def write_csv(self, run_date: date, statistics_df: pd.DataFrame) -> Path:
        path = self.reports_dir / f"{run_date.strftime('%Y%m%d')}_run_report.csv"
        statistics_df.to_csv(path, index=False)
        logger.info("CSV report → %s", path)
        return path

    # ─── Node detail ──────────────────────────────────────────────────────────

    def node_detail_text(
        self, node_id: str, stats_df: pd.DataFrame
    ) -> str:
        """Rich-friendly text block showing per-stratum stats for a single node."""
        from rich.table import Table
        from rich.console import Console
        from io import StringIO

        node_rows = stats_df[stats_df["node_id"] == node_id].copy()
        if node_rows.empty:
            return f"No statistics found for node {node_id}"

        console = Console(file=StringIO(), width=120)
        table = Table(title=f"Node: {node_id}", show_lines=True)
        cols = [
            "hour_ending", "day_type", "season", "n_obs",
            "sign_rate", "wilcoxon_p", "mean_spread", "consistency_score",
        ]
        for c in cols:
            table.add_column(c, no_wrap=True)
        for _, row in node_rows.iterrows():
            table.add_row(*[_fmt(row.get(c)) for c in cols])

        console.print(table)
        return console.file.getvalue()


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _stratum_label_md(r: AlertResult) -> str:
    parts = []
    if r.hour_ending is not None and r.hour_ending >= 0:
        parts.append(f"HE{r.hour_ending}")
    if r.day_type:
        parts.append(r.day_type)
    if r.season:
        parts.append(r.season)
    return "/".join(parts) if parts else "aggregate"


def _delta_changes(
    results: list[AlertResult],
    previous_tiers: dict[str, str],
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """
    Returns (entries, exits):
      entries : list of (node_id, new_tier) that weren't flagged before
      exits   : list of (node_id, old_tier) that were flagged and now are NONE/WATCH
    """
    current_map = {r.node_id: r.tier for r in results}
    entries, exits = [], []

    for node_id, new_tier in current_map.items():
        old_tier = previous_tiers.get(node_id, "NONE")
        if new_tier not in ("NONE", "WATCH") and old_tier in ("NONE", "WATCH"):
            entries.append((node_id, new_tier))

    for node_id, old_tier in previous_tiers.items():
        if old_tier not in ("NONE", "WATCH"):
            new_tier = current_map.get(node_id, "NONE")
            if new_tier in ("NONE", "WATCH"):
                exits.append((node_id, old_tier))

    return entries, exits
