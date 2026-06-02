# MISO Node Pricing Surveillance — CLAUDE.md

## Project Purpose

This system detects systematic DA vs RT LMP pricing errors at MISO nodes. A
"systematic error" is not a single miss — it is a statistically significant,
persistent directional bias at a specific node/hour/season stratum. Every
design decision should serve that goal.

## Build Order — Enforce This

Do not proceed to the next step until the current one is verified working:

1. miso_client.py — print raw API responses before writing any parsers
2. db.py — confirm rows land correctly for a single day
3. backfill — run 2023-01-01 to 2024-12-31 before touching analytics
4. spreads.py + statistics.py — unit test with synthetic data first
5. constraints.py — stub if format is unreliable, do not block on it
6. tiers.py + reporter.py + cli.py
7. Sanity check on a known congested node (e.g. ALTW.345KV)

## Architecture Principles

- **Raw data is sacred.** Cache every API response to /data/raw/ before
  parsing. If a parser breaks, reprocessing must not require re-hitting the API.
- **Idempotency.** Running the pipeline twice for the same date must produce
  identical database state. All writes are upserts.
- **Stub, don't block.** If a data source is unreliable (especially constraints),
  stub it with a configurable fallback, log a WARNING, add a TODO, and move on.
- **Statistics need volume.** Never compute a sign rate on fewer than 20
  observations or Wilcoxon on fewer than 30. Return None, not a misleading number.
- **Stratification is not optional.** A node that looks unbiased in aggregate
  may be highly biased during peak hours on summer weekdays. All statistics
  must be computed per stratum, not pooled.

## Key Domain Rules

- spread = DA_LMP - RT_LMP. Negative spread (DA < RT) is the primary signal.
- Scarcity filter: quarantine any hour where RT > $500. These are not model
  errors — they are scarcity events and will inflate apparent bias.
- Seam nodes (MISO/PJM interface): apply elevated alert thresholds. RT
  deviation at these nodes can be caused by PJM M2M redispatch that MISO's
  DA model could not have anticipated. This is NOT a MISO pricing error.
- Make-whole payments: flag hours where MISO issued make-whole at a node.
  These distort the apparent DA/RT spread and should be treated cautiously.
- Timestamps: store UTC, display CPT. Never mix these.

## Alert Tier Criteria (All Conditions Must Be Met)

WATCH:    sign_rate > 0.60, p_value < 0.10, n_obs >= 30
FLAG:     sign_rate > 0.65, p_value < 0.05, n_obs >= 60
ALERT:    sign_rate > 0.70, p_value < 0.01, n_obs >= 90, mean_spread_abs > $10
CRITICAL: ALERT + consistency_score > 0.75 + constraint_correlation > 0.40
          + 3 or more adjacent nodes at FLAG or above

Thresholds are overridable in config/settings.yaml. Never hardcode them.

## What a Correct System Looks Like

Run `python cli.py node ALTW.345KV` after backfill. A well-functioning system
on a known congested seam node should show:
- Non-trivial sign rates (not ~50%) in peak hours
- At least some strata with p < 0.05
- Spread magnitudes that vary meaningfully by season and hour-ending
- Constraint correlations that point to recognizable MISO flowgates

If all sign rates are near 50% and all p-values are > 0.20 across every node,
something is wrong with the spread computation or stratification — debug before
proceeding.

## Constraint Module

This is the hardest part of the system. MISO's constraint publication format
has changed historically. If the real data proves unreliable:
- Return constraint_binding = False for all hours
- Log WARNING: "Constraint module is stubbed — adjacency list in use"
- Record which flowgates would have been checked in a dry_run log
- Add TODO with the expected OASIS report name and format description
- The statistical engine and alert tiers are fully valuable without this module

## File Layout

miso-monitor/
├── config/settings.yaml       # all thresholds, node lists, adjacency — no hardcoding
├── data/
│   ├── raw/                   # cached API responses, never deleted
│   ├── ingestion/
│   └── storage/
├── analytics/
├── alerts/
├── reports/                   # YYYYMMDD_run_report.md + .csv
├── logs/                      # one log file per run
├── cli.py
├── requirements.txt
├── CLAUDE.md                  # this file
└── README.md

## Common Failure Modes to Watch For

- **MISO OASIS endpoint changes:** Always print raw response on first run.
  If status 200 but empty or malformed content, the endpoint path has likely
  changed. Check https://www.misoenergy.org/markets-and-operations/real-time--market-data/
  for current report names.
- **RT 5-min to hourly averaging:** Confirm the averaging logic — simple mean
  of 12 intervals per hour. Do not use the published hourly RT if it differs
  from this, as consistency with the DA (which is also hourly) is what matters.
- **Duplicate rows after backfill:** If upsert logic is wrong, re-runs create
  duplicates that inflate n_obs counts and make tier criteria meaningless. The
  idempotency test in pytest must pass before backfill is run at scale.
- **Pooled statistics:** If the stratification step is skipped or broken,
  peak and off-peak hours are pooled and biases cancel out. The sign rate
  will converge toward 50% and nothing will alert. Always verify stratum
  row counts look correct before interpreting statistics.
- **M2M contamination:** If seam nodes are not identified in settings.yaml,
  they will generate false CRITICAL alerts. Populate seam_nodes before
  running the alert tier evaluation.

## Adding New Nodes

Add node IDs to config/settings.yaml under node_list. Then run:
  python cli.py backfill --start 2023-01-01 --end 2024-12-31 --nodes NEW_NODE_ID

New nodes will not have enough history for Wilcoxon or consistency scores
until sufficient observations accumulate. This is expected — the minimum
observation guards in statistics.py will return None until thresholds are met.

## Dependencies and Environment

Python 3.11+. Install with:
  pip install -r requirements.txt

Key packages: pandas, numpy, scipy, duckdb, httpx, click, pyyaml, rich, schedule

Do not add new dependencies without updating requirements.txt with pinned versions.
DuckDB is the only database — do not introduce SQLite, Postgres, or any ORM.