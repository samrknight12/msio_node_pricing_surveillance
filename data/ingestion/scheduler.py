"""
Daily pull orchestration.

Coordinates fetching DA and RT LMP for a list of dates/nodes and writing
results to the database. Used by both `cli.py run` and the optional daemon
mode powered by the `schedule` library.
"""

import logging
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd

from data.ingestion.miso_client import MISOClient
from data.storage.db import Database

logger = logging.getLogger(__name__)


class Scheduler:
    def __init__(
        self,
        config: dict,
        db: Database,
        client: Optional[MISOClient] = None,
        offline: bool = False,
    ):
        self.config = config
        self.db = db
        self.nodes: list[str] = config.get("node_list", [])
        cache_dir = Path(config.get("paths", {}).get("raw_cache", "data/raw"))
        self.client = client or MISOClient(config, cache_dir, offline=offline)

    def run_date(self, target_date: date, nodes: Optional[list[str]] = None) -> dict:
        """
        Pull DA and RT LMP for target_date, upsert to DB.
        Returns a summary dict with row counts and any errors.
        """
        nodes = nodes or self.nodes
        summary = {"date": target_date, "da_rows": 0, "rt_rows": 0, "errors": []}

        # ── Day-Ahead LMP ────────────────────────────────────────────────────
        try:
            da = self.client.get_da_lmp(target_date, nodes=nodes)
            if len(da):
                self.db.upsert_lmp(da)
                summary["da_rows"] = len(da)
                logger.info("%s DA LMP: %d rows upserted", target_date, len(da))
            else:
                logger.warning("%s DA LMP: no rows returned (check node IDs)", target_date)
        except Exception as exc:
            logger.error("%s DA LMP fetch failed: %s", target_date, exc)
            summary["errors"].append(f"DA_LMP: {exc}")

        # ── Real-Time LMP ────────────────────────────────────────────────────
        try:
            rt = self.client.get_rt_lmp(target_date, nodes=nodes, final=True)
            if len(rt):
                self.db.upsert_lmp(rt)
                summary["rt_rows"] = len(rt)
                logger.info("%s RT LMP: %d rows upserted", target_date, len(rt))
            else:
                logger.warning(
                    "%s RT LMP FINAL empty — trying PRELIM", target_date
                )
                rt = self.client.get_rt_lmp(target_date, nodes=nodes, final=False)
                if len(rt):
                    self.db.upsert_lmp(rt)
                    summary["rt_rows"] = len(rt)
                    logger.info(
                        "%s RT LMP PRELIM: %d rows upserted", target_date, len(rt)
                    )
        except Exception as exc:
            logger.error("%s RT LMP fetch failed: %s", target_date, exc)
            summary["errors"].append(f"RT_LMP: {exc}")

        return summary

    def run_range(
        self,
        start: date,
        end: date,
        nodes: Optional[list[str]] = None,
        skip_existing: bool = True,
    ) -> list[dict]:
        """
        Pull all dates in [start, end] inclusive.
        If skip_existing=True, skips dates already fully present in the DB.
        """
        summaries = []
        current = start
        total = (end - start).days + 1
        done = 0

        while current <= end:
            if skip_existing and self.db.date_is_complete(current, nodes or self.nodes):
                logger.debug("Skipping %s — already in DB", current)
                current += timedelta(days=1)
                done += 1
                continue

            logger.info(
                "Pulling %s  [%d/%d]", current, done + 1, total
            )
            summary = self.run_date(current, nodes=nodes)
            summaries.append(summary)
            current += timedelta(days=1)
            done += 1

        return summaries
