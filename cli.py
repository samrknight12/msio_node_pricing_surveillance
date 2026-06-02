"""
MISO Node Pricing Surveillance — CLI entrypoint.

Usage
-----
  python cli.py run                          # yesterday's data
  python cli.py run --date 2024-06-15        # specific date
  python cli.py run --offline                # use cache, no API calls
  python cli.py backfill --start 2023-01-01 --end 2024-12-31
  python cli.py report                       # regenerate latest report
  python cli.py nodes --tier FLAG            # list nodes at a tier
  python cli.py node ALTW.345KV             # full stat breakdown
  python cli.py alerts --days 30             # alert history
"""

import logging
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

import click
import yaml
from rich.console import Console
from rich.table import Table
from rich import box

console = Console()

# ─── Config & logging setup ───────────────────────────────────────────────────

def _load_config(config_path: str = "config/settings.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def _setup_logging(config: dict) -> None:
    log_dir = Path(config.get("paths", {}).get("logs", "logs"))
    log_dir.mkdir(parents=True, exist_ok=True)
    run_ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"{run_ts}_run.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout),
        ],
    )


def _make_db(config: dict):
    from data.storage.db import Database
    return Database(config["database"]["path"])


def _make_client(config: dict, offline: bool):
    from data.ingestion.miso_client import MISOClient
    cache_dir = Path(config.get("paths", {}).get("raw_cache", "data/raw"))
    return MISOClient(config, cache_dir, offline=offline)


# ─── Shared pipeline logic ────────────────────────────────────────────────────

def _run_analytics(db, config: dict, run_date: date) -> tuple:
    """
    Compute spreads, statistics, run tier classification, and persist results.
    Returns (results, statistics_df, date_range).
    """
    from analytics.spreads import compute_spreads
    from analytics.stratification import build_statistics_table
    from analytics.statistics import compute_node_stats
    from analytics.constraints import ConstraintModule
    from alerts.tiers import classify_all, results_to_dataframe

    nodes = config.get("node_list", [])
    nerc_holidays = config.get("nerc_holidays", [])
    rolling_windows = config.get("rolling_windows", [30, 60, 90])
    scarcity_thr = config.get("scarcity_filter_threshold", 500.0)
    min_obs_cfg = config.get("min_obs", {})
    cache_dir = Path(config.get("paths", {}).get("raw_cache", "data/raw"))

    # --- Spreads ---
    console.print("[dim]Computing spreads...[/dim]")
    da = db.get_lmp("DA", nodes=nodes)
    rt = db.get_lmp("RT", nodes=nodes)
    spreads = compute_spreads(da, rt, scarcity_threshold=scarcity_thr)
    if not spreads.empty:
        db.upsert_spreads(spreads)

    # --- Statistics per node ---
    console.print("[dim]Running statistics...[/dim]")
    constraint_mod = ConstraintModule(config, cache_dir=cache_dir)
    all_stats_rows = []

    for node_id in nodes:
        node_spreads = spreads[spreads["node_id"] == node_id] if not spreads.empty else spreads
        if node_spreads.empty:
            continue
        stat_df = build_statistics_table(
            node_id,
            node_spreads,
            run_date,
            compute_fn=lambda df, min_obs_cfg=None: compute_node_stats(
                df,
                min_obs_cfg=min_obs_cfg,
            ),
            nerc_holidays=nerc_holidays,
            min_obs_cfg=min_obs_cfg,
        )
        if not stat_df.empty:
            all_stats_rows.append(stat_df)

    statistics_df = (
        __import__("pandas").concat(all_stats_rows, ignore_index=True)
        if all_stats_rows
        else __import__("pandas").DataFrame()
    )
    if not statistics_df.empty:
        db.upsert_statistics(statistics_df)

    # --- Tier classification ---
    console.print("[dim]Classifying tiers...[/dim]")
    results = classify_all(statistics_df, config, constraint_module=constraint_mod)

    # Only persist WATCH+ results to alert_history
    alert_rows = results_to_dataframe(
        [r for r in results if r.tier != "NONE"], run_date
    )
    if not alert_rows.empty:
        db.append_alerts(alert_rows)

    start_date = (
        spreads["interval_date"].min()
        if not spreads.empty
        else run_date
    )
    end_date = (
        spreads["interval_date"].max()
        if not spreads.empty
        else run_date
    )

    return results, statistics_df, (start_date, end_date)


# ─── CLI ──────────────────────────────────────────────────────────────────────

@click.group()
@click.option("--config", default="config/settings.yaml", help="Path to settings.yaml")
@click.pass_context
def cli(ctx, config):
    ctx.ensure_object(dict)
    cfg = _load_config(config)
    _setup_logging(cfg)
    ctx.obj["config"] = cfg


@cli.command()
@click.option("--date", "run_date", default=None, help="YYYY-MM-DD (default: yesterday)")
@click.option("--offline", is_flag=True, default=False, help="Use cached data only")
@click.pass_context
def run(ctx, run_date, offline):
    """Run the full pipeline for one date."""
    config = ctx.obj["config"]
    target = (
        datetime.strptime(run_date, "%Y-%m-%d").date()
        if run_date
        else date.today() - timedelta(days=1)
    )

    console.rule(f"[bold]MISO Surveillance — {target}")

    from data.ingestion.scheduler import Scheduler

    with _make_db(config) as db:
        client = _make_client(config, offline)
        scheduler = Scheduler(config, db, client=client, offline=offline)
        summary = scheduler.run_date(target)

        if summary["errors"]:
            for err in summary["errors"]:
                console.print(f"[red]Fetch error: {err}[/red]")
            if not summary["da_rows"] and not summary["rt_rows"]:
                console.print("[red]No data loaded — aborting analytics.[/red]")
                return

        console.print(
            f"Loaded: [green]{summary['da_rows']}[/green] DA rows, "
            f"[green]{summary['rt_rows']}[/green] RT rows"
        )

        results, statistics_df, date_range = _run_analytics(db, config, target)

    _print_tier_summary(results)

    from alerts.reporter import Reporter
    reporter = Reporter(Path(config.get("paths", {}).get("reports", "reports")))
    md_path = reporter.write_markdown(target, results, statistics_df, date_range)
    csv_path = reporter.write_csv(target, statistics_df)
    console.print(f"\nReports: {md_path}  |  {csv_path}")


@cli.command()
@click.option("--start", required=True, help="YYYY-MM-DD start date")
@click.option("--end", required=True, help="YYYY-MM-DD end date")
@click.option("--nodes", default=None, help="Comma-separated node IDs (default: all in config)")
@click.option("--offline", is_flag=True, default=False)
@click.pass_context
def backfill(ctx, start, end, nodes, offline):
    """Backfill LMP data for a date range (STEP 3 in build order)."""
    config = ctx.obj["config"]
    start_dt = datetime.strptime(start, "%Y-%m-%d").date()
    end_dt = datetime.strptime(end, "%Y-%m-%d").date()
    node_list = nodes.split(",") if nodes else None

    total_days = (end_dt - start_dt).days + 1
    console.rule(f"[bold]Backfill {start} → {end}  ({total_days} days)")

    from data.ingestion.scheduler import Scheduler

    with _make_db(config) as db:
        client = _make_client(config, offline)
        scheduler = Scheduler(config, db, client=client, offline=offline)
        summaries = scheduler.run_range(start_dt, end_dt, nodes=node_list, skip_existing=True)

    total_da = sum(s["da_rows"] for s in summaries)
    total_rt = sum(s["rt_rows"] for s in summaries)
    errors = sum(len(s["errors"]) for s in summaries)
    console.print(
        f"\nBackfill complete: [green]{total_da}[/green] DA rows, "
        f"[green]{total_rt}[/green] RT rows, "
        f"[{'red' if errors else 'green'}]{errors}[/{'red' if errors else 'green'}] errors"
    )


@cli.command()
@click.option("--date", "run_date", default=None, help="YYYY-MM-DD (default: today)")
@click.pass_context
def report(ctx, run_date):
    """Regenerate report from existing DB data without re-pulling."""
    config = ctx.obj["config"]
    target = (
        datetime.strptime(run_date, "%Y-%m-%d").date()
        if run_date
        else date.today()
    )

    with _make_db(config) as db:
        statistics_df = db.get_statistics(run_date=target)
        if statistics_df.empty:
            console.print(f"[yellow]No statistics in DB for {target}. Run `cli.py run` first.[/yellow]")
            return

        from analytics.constraints import ConstraintModule
        from alerts.tiers import classify_all, results_to_dataframe
        cache_dir = Path(config.get("paths", {}).get("raw_cache", "data/raw"))
        constraint_mod = ConstraintModule(config, cache_dir=cache_dir)
        results = classify_all(statistics_df, config, constraint_module=constraint_mod)

    _print_tier_summary(results)

    from alerts.reporter import Reporter
    reporter = Reporter(Path(config.get("paths", {}).get("reports", "reports")))
    reporter.write_markdown(target, results, statistics_df, (target, target))
    reporter.write_csv(target, statistics_df)


@cli.command()
@click.option(
    "--tier",
    default="FLAG",
    type=click.Choice(["WATCH", "FLAG", "ALERT", "CRITICAL"]),
    help="Tier to filter by",
)
@click.option("--date", "run_date", default=None, help="YYYY-MM-DD (default: latest)")
@click.pass_context
def nodes(ctx, tier, run_date):
    """List all nodes at a given alert tier."""
    config = ctx.obj["config"]
    target = (
        datetime.strptime(run_date, "%Y-%m-%d").date() if run_date else None
    )

    with _make_db(config) as db:
        df = db.get_nodes_at_tier(tier, run_date=target)

    if df.empty:
        console.print(f"No nodes at {tier}" + (f" on {target}" if target else ""))
        return

    table = Table(title=f"Nodes at {tier}", box=box.SIMPLE)
    for col in df.columns:
        table.add_column(col)
    for _, row in df.iterrows():
        table.add_row(*[str(v) if v is not None else "—" for v in row])
    console.print(table)


@cli.command()
@click.argument("node_id")
@click.pass_context
def node(ctx, node_id):
    """Show full statistical breakdown for a single node."""
    config = ctx.obj["config"]

    with _make_db(config) as db:
        stats_df = db.get_statistics(nodes=[node_id])

    if stats_df.empty:
        console.print(f"[yellow]No statistics found for {node_id}.[/yellow]")
        return

    from alerts.reporter import Reporter
    reporter = Reporter(Path(config.get("paths", {}).get("reports", "reports")))
    detail = reporter.node_detail_text(node_id, stats_df)
    console.print(detail)

    # Also show current tier
    from analytics.constraints import ConstraintModule
    from alerts.tiers import classify_all
    cache_dir = Path(config.get("paths", {}).get("raw_cache", "data/raw"))
    constraint_mod = ConstraintModule(config, cache_dir=cache_dir)
    results = classify_all(stats_df, config, constraint_module=constraint_mod)
    node_results = [r for r in results if r.node_id == node_id]
    if node_results:
        best = min(node_results, key=lambda r: r.tier_rank)
        console.print(
            f"\nHighest tier: [bold]{best.tier}[/bold]  "
            f"sign_rate={best.sign_rate:.3f}  "
            f"p={best.p_value:.4f}  "
            f"n={best.n_obs}"
        )


@cli.command()
@click.option("--days", default=30, help="Look-back window in days")
@click.pass_context
def alerts(ctx, days):
    """Show alert history for the last N days."""
    config = ctx.obj["config"]

    with _make_db(config) as db:
        df = db.get_alert_history(days=days)

    if df.empty:
        console.print(f"No alerts in the last {days} days.")
        return

    table = Table(title=f"Alert History — Last {days} Days", box=box.SIMPLE)
    display_cols = ["run_date", "node_id", "tier", "sign_rate", "p_value", "n_obs", "mean_spread", "stratum_desc"]
    actual_cols = [c for c in display_cols if c in df.columns]
    for col in actual_cols:
        table.add_column(col)
    for _, row in df.iterrows():
        table.add_row(*[
            f"{row[c]:.3f}" if isinstance(row[c], float) else str(row[c])
            for c in actual_cols
        ])
    console.print(table)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _print_tier_summary(results) -> None:
    from alerts.tiers import tier_summary
    summary = tier_summary(results)
    table = Table(title="Tier Summary", box=box.SIMPLE)
    table.add_column("Tier")
    table.add_column("Count", justify="right")
    for tier in ("CRITICAL", "ALERT", "FLAG", "WATCH"):
        count = summary.get(tier, 0)
        color = {"CRITICAL": "red", "ALERT": "orange3", "FLAG": "yellow", "WATCH": "blue"}[tier]
        table.add_row(f"[{color}]{tier}[/{color}]", str(count))
    console.print(table)


if __name__ == "__main__":
    cli()
