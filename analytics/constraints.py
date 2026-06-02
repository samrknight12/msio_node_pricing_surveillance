"""
Constraint binding detection module.

MISO publishes RT binding constraint data on OASIS. This module attempts to
fetch and join that data to spread observations.

Stub mode (default)
-------------------
If config.constraints.stub_constraints = true (or real data fails to parse),
this module returns constraint_binding = False for all hours and logs a WARNING.
The statistical engine and alert tiers remain fully functional without this module.

TODO: Wire in real constraint data once the OASIS report format is verified.
      Expected report: RT_BC_TOTALS (or RT_BC per MISO's current naming).
      Check: https://docs.misoenergy.org/marketreports/ for {YYYYMMDD}_rt_bc_FINAL.zip
      Columns expected: ConstraintName, HourEnding, ShadowPrice, binding (bool)
"""

import logging
from datetime import date
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


class ConstraintModule:
    def __init__(self, config: dict, cache_dir: Optional[Path] = None):
        cfg = config.get("constraints", {})
        self.stubbed: bool = cfg.get("stub_constraints", True)
        self.adjacency: dict = config.get("adjacency_list", {})
        self.m2m_flowgates: list[str] = config.get("m2m_flowgates", [])
        self.base_url: str = config.get("api", {}).get(
            "base_url", "https://docs.misoenergy.org/marketreports"
        )
        self.url_pattern: str = cfg.get(
            "url_pattern", "{base_url}/{date}_rt_bc_FINAL.zip"
        )
        self.cache_dir = cache_dir

        if self.stubbed:
            logger.warning(
                "Constraint module is stubbed — adjacency list in use. "
                "constraint_binding will be False for all hours. "
                "TODO: Set config.constraints.stub_constraints=false once "
                "RT_BC_TOTALS parsing is validated."
            )

    # ─── Real data path (TODO: validate and enable) ───────────────────────────

    def _fetch_constraints(self, target_date: date) -> Optional[pd.DataFrame]:
        """
        Download and parse MISO RT binding constraints for target_date.
        Returns None if download/parse fails (falls through to stub).

        TODO: This function is a template. Verify column names against the
        actual MISO RT_BC_TOTALS CSV before setting stub_constraints=false.
        """
        import zipfile, io, httpx

        date_str = target_date.strftime("%Y%m%d")
        url = self.url_pattern.format(base_url=self.base_url, date=date_str)

        # Check cache first
        if self.cache_dir:
            cache_path = self.cache_dir / "RT_BC" / f"{date_str}.zip"
            if cache_path.exists():
                raw = cache_path.read_bytes()
            else:
                try:
                    with httpx.Client(timeout=30, follow_redirects=True) as c:
                        resp = c.get(url)
                    if resp.status_code != 200:
                        logger.warning(
                            "Constraint data not available (%d): %s",
                            resp.status_code, url,
                        )
                        return None
                    raw = resp.content
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_bytes(raw)
                except Exception as exc:
                    logger.warning("Constraint fetch failed: %s", exc)
                    return None
        else:
            return None  # no cache configured, don't fetch

        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                csvs = [n for n in zf.namelist() if n.lower().endswith(".csv")]
                if not csvs:
                    return None
                with zf.open(csvs[0]) as f:
                    df = pd.read_csv(f, low_memory=False)
        except Exception as exc:
            logger.warning("Constraint parse failed: %s", exc)
            return None

        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
        logger.info(
            "Constraint columns for %s: %s (DRY RUN log only)", target_date, list(df.columns)
        )
        # TODO: map real columns to [constraint_name, hour_ending, shadow_price, binding]
        return None  # until column mapping is validated

    # ─── Public interface ──────────────────────────────────────────────────────

    def get_binding_flags(
        self, target_date: date, hour_ending: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Return a DataFrame with columns [interval_date, hour_ending, constraint_binding]
        for target_date. If stub_constraints=true, all flags are False.
        """
        hours = [hour_ending] if hour_ending else list(range(1, 25))
        df = pd.DataFrame(
            {
                "interval_date": pd.Timestamp(target_date),
                "hour_ending": hours,
                "constraint_binding": False,
                "constraint_name": None,
                "shadow_price": None,
            }
        )

        if self.stubbed:
            return df

        real = self._fetch_constraints(target_date)
        if real is not None:
            # TODO: merge real constraint data into df
            pass

        return df

    def get_constraint_correlation_matrix(
        self,
        node_id: str,
        spreads: pd.DataFrame,
        top_n: int = 10,
    ) -> pd.DataFrame:
        """
        Returns top N constraints most correlated with large DA<RT spreads at node_id.
        Stub: returns empty DataFrame with a note.
        """
        if self.stubbed:
            logger.debug(
                "constraint_correlation_matrix stubbed for %s — returning empty", node_id
            )
            return pd.DataFrame(
                columns=["constraint_name", "correlation", "n_obs", "is_m2m"]
            )

        # TODO: real implementation once constraint data pipeline is validated
        return pd.DataFrame(columns=["constraint_name", "correlation", "n_obs", "is_m2m"])

    def is_m2m_flowgate(self, constraint_name: str) -> bool:
        """True if the constraint name is a known MISO/PJM M2M flowgate."""
        name_up = constraint_name.upper()
        return any(fg.upper() in name_up for fg in self.m2m_flowgates)

    def adjacent_nodes(self, node_id: str) -> list[str]:
        """Return nodes adjacent to node_id from the adjacency_list config."""
        return self.adjacency.get(node_id, [])
