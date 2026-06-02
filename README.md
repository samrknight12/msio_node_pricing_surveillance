# MISO Node Pricing Surveillance

Statistical monitoring tool that detects systematic Day-Ahead vs Real-Time LMP
pricing errors at MISO nodes. A "systematic error" is a statistically significant,
persistent directional bias at a specific node/hour/season stratum — not a single miss.

---

## Quick Start

```bash
pip install -r requirements.txt

# STEP 1: Verify the API response schema before building anything else
python -c "
import yaml; from pathlib import Path
from data.ingestion.miso_client import MISOClient
from datetime import date
config = yaml.safe_load(open('config/settings.yaml'))
config['api']['print_raw_on_first_fetch'] = True
client = MISOClient(config, Path('data/raw'))
client.get_da_lmp(date(2024, 1, 15), nodes=['ILLINOIS.HUB'])
"
# Read the printed raw response and verify the column names match the parser.
# If columns differ from expectations, update _normalize_lmp_df() in miso_client.py.

# STEP 2: Backfill (run before touching analytics — takes hours)
python cli.py backfill --start 2023-01-01 --end 2024-12-31

# STEP 3: Run the full pipeline for yesterday
python cli.py run

# STEP 4: Sanity check a known congested node
python cli.py node ALTW.345KV
```

---

## Build Order

Follow this order exactly. Do not skip steps.

| Step | Command | Done when |
|------|---------|-----------|
| 1 | Print raw API response (see Quick Start above) | Column names visible, parser matches |
| 2 | `python cli.py backfill --start 2023-01-01 --end 2024-12-31` | All dates load without errors |
| 3 | `pytest tests/` | All tests pass |
| 4 | `python cli.py run` | Report generated in `reports/` |
| 5 | `python cli.py node ALTW.345KV` | Non-trivial sign rates visible |

---

## CLI Reference

```
python cli.py run                          # full pipeline for yesterday
python cli.py run --date 2024-06-15        # specific date
python cli.py run --offline                # use cached /data/raw/ only
python cli.py backfill --start 2023-01-01 --end 2024-12-31
python cli.py backfill --nodes ALTW.345KV,ILLINOIS.HUB --start ...
python cli.py report                       # regenerate report without re-pulling
python cli.py nodes --tier FLAG            # list nodes at FLAG or above
python cli.py node ALTW.345KV             # per-stratum stats for one node
python cli.py alerts --days 30            # alert history
```

---

## Alert Tier Interpretation

| Tier | Sign Rate | p-value | n_obs | Additional |
|------|-----------|---------|-------|------------|
| WATCH | > 60% | < 0.10 | ≥ 30 | — |
| FLAG | > 65% | < 0.05 | ≥ 60 | — |
| ALERT | > 70% | < 0.01 | ≥ 90 | Mean spread > $10 |
| CRITICAL | > 70% | < 0.01 | ≥ 90 | + consistency > 75% + constraint corr > 0.40 + 3 adjacent flagged nodes |

**All conditions must be met simultaneously.**

A node reaches CRITICAL only when the systematic bias is:
1. Statistically significant (low p-value, high sign rate)
2. Persistent (consistency score over trailing 12 weeks)
3. Causally linked (constraint correlation)
4. Geographically clustered (adjacent nodes also flagged)

### Seam nodes

Nodes in `config/settings.yaml → seam_nodes` are MISO/PJM interface points.
PJM M2M redispatch can cause RT deviation that MISO's DA model could not
anticipate. Alert thresholds are automatically elevated for these nodes by
`seam_alert_threshold_multiplier`. Do not act on seam CRITICAL alerts without
verifying the constraint correlation points to a non-M2M flowgate.

---

## Key Domain Rules

- `spread = DA_LMP - RT_LMP`. Negative spread (DA < RT) is the primary signal.
- Hours where `RT > $500` are quarantined as scarcity events and excluded from all statistics.
- Statistics are always stratified by `[hour_ending, day_type, season]` — never pooled.
- Minimum observations: sign_rate ≥ 20, Wilcoxon ≥ 30, consistency score ≥ 8 weeks.

---

## Sanity Check

After backfill, run:

```
python cli.py node ALTW.345KV
```

A well-functioning system on a known congested seam node should show:

- Non-trivial sign rates (not ~50%) in peak hours
- At least some strata with p < 0.05
- Spread magnitudes that vary meaningfully by season and hour-ending
- Constraint correlations pointing to recognizable MISO flowgates

**If all sign rates are near 50% and all p-values are > 0.20:** something is
wrong with the spread computation or stratification. Debug before trusting alerts.

Common causes:
1. DA and RT node IDs don't match (check `node_id` values in both tables)
2. RT averaging bug (check that exactly 12 five-minute intervals per hour were averaged)
3. Stratification step not running (look for stratum row counts in stats table)
4. Pooled statistics (confirm `hour_ending`, `day_type`, `season` columns are non-null in node_statistics)

---

## Offline Mode / Reprocessing

Every raw API response is cached to `data/raw/` before parsing. To reprocess
historical data after a parser change, run:

```bash
python cli.py backfill --start 2023-01-01 --end 2024-12-31 --offline
```

This reads from cache and never calls the MISO API.

---

## Constraint Module

The constraint binding module (`analytics/constraints.py`) is **stubbed by default**.

```yaml
# config/settings.yaml
constraints:
  stub_constraints: true  # flip to false once pipeline is validated
```

When stubbed:
- `constraint_binding = False` for all hours
- A WARNING is logged on every run
- The statistical engine and alert tiers work fully without constraint data
- CRITICAL tier will not be reached (constraint_corr is None → fails the criterion)

To enable real constraint data:
1. Download a sample `{YYYYMMDD}_rt_bc_FINAL.zip` from MISO
2. Inspect the CSV column names
3. Map them in `_fetch_constraints()` in `constraints.py`
4. Set `stub_constraints: false` in settings.yaml
5. Run `pytest tests/` and `python cli.py node ALTW.345KV` to verify

See the TODO comment in `analytics/constraints.py` for the expected column structure.

---

## Adding New Nodes

```bash
# Add node IDs to config/settings.yaml → node_list, then backfill
python cli.py backfill --start 2023-01-01 --end 2024-12-31 --nodes NEW_NODE_ID
```

New nodes will not produce meaningful statistics until sufficient history
accumulates (minimum 90 observations for ALERT tier). This is expected.

---

## File Layout

```
├── config/settings.yaml       # all thresholds, node lists, adjacency — no hardcoding
├── data/
│   ├── raw/                   # cached API responses — never deleted
│   ├── ingestion/
│   │   ├── miso_client.py     # MISO OASIS API client
│   │   └── scheduler.py       # daily pull orchestration
│   └── storage/
│       └── db.py              # DuckDB storage layer
├── analytics/
│   ├── spreads.py             # DA-RT spread computation
│   ├── statistics.py          # sign tests, Wilcoxon, z-scores
│   ├── stratification.py      # hour/season/daytype slicing
│   └── constraints.py         # constraint binding (stubbed by default)
├── alerts/
│   ├── tiers.py               # WATCH/FLAG/ALERT/CRITICAL logic
│   └── reporter.py            # markdown + CSV report generation
├── cli.py                     # Click CLI entrypoint
├── reports/                   # YYYYMMDD_run_report.md + .csv
├── logs/                      # one log file per run
└── tests/
```

---

## Timestamps

- **Stored:** UTC
- **Displayed:** CPT (MISO's local time, Central Prevailing Time)
- Never mix these. All API responses from MISO use CPT; the client converts to UTC before storing.

---

## Dependencies

```
pandas       scipy        duckdb       httpx
numpy        click        pyyaml       rich
schedule     pytest       pytest-mock
```

Install: `pip install -r requirements.txt`

DuckDB is the only database. Do not introduce SQLite, Postgres, or any ORM.
