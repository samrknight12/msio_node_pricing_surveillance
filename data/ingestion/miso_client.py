"""
MISO OASIS API client.

Primary data source: https://docs.misoenergy.org/marketreports/
Secondary:          https://api.misoenergy.org/MISORTWDDataBroker/

STEP 1 (CLAUDE.md): On first run set print_raw=True (or via settings.yaml
print_raw_on_first_fetch) to see raw API responses before trusting any parser.
MISO changes endpoint naming periodically — treat the raw response as ground truth.

Cache policy: every response is written to data/raw/<REPORT_TYPE>/<YYYYMMDD>.zip
before parsing. The --offline CLI flag reads from this cache with no network calls.
"""

import httpx
import time
import zipfile
import io
import logging
from datetime import date
from pathlib import Path
from typing import Optional
import pandas as pd

logger = logging.getLogger(__name__)

# URL patterns tried in order for each report type.
# MISO has changed naming conventions; all known variants are listed.
REPORT_URL_PATTERNS: dict[str, list[str]] = {
    "DA_LMP": [
        "{base_url}/{date}_da_lmp_FINAL.zip",
        "{base_url}/{date}_da_lmp_final.zip",
        "{base_url}/{date}_dalmp_FINAL.zip",
    ],
    "RT_LMP_FINAL": [
        "{base_url}/{date}_rt_lmp_FINAL.zip",
        "{base_url}/{date}_rt_lmp_final.zip",
        "{base_url}/{date}_rt_lmp5min_FINAL.zip",
        "{base_url}/{date}_rt_lmp5min_final.zip",
        "{base_url}/{date}_5MIN_LMP.zip",
    ],
    "RT_LMP_PRELIM": [
        "{base_url}/{date}_rt_lmp_prelim.zip",
        "{base_url}/{date}_rt_lmp5min_prelim.zip",
        "{base_url}/{date}_rt_lmp_PRELIM.zip",
    ],
}


class MISOClient:
    """Fetches, caches, and parses MISO market report ZIP files."""

    def __init__(self, config: dict, cache_dir: Path, offline: bool = False):
        self.config = config
        self.cache_dir = Path(cache_dir)
        self.offline = offline
        api_cfg = config.get("api", {})
        self.base_url: str = api_cfg.get("base_url", "https://docs.misoenergy.org/marketreports")
        self.rate_limit: float = api_cfg.get("rate_limit_seconds", 1.0)
        self.max_retries: int = api_cfg.get("max_retries", 5)
        self.timeout: float = api_cfg.get("timeout_seconds", 60)
        self.print_raw_on_first: bool = api_cfg.get("print_raw_on_first_fetch", False)
        self._last_request_time: float = 0.0
        self._raw_printed: set[str] = set()

    # ─── Caching helpers ──────────────────────────────────────────────────────

    def _cache_path(self, report_type: str, target_date: date) -> Path:
        return self.cache_dir / report_type / f"{target_date.strftime('%Y%m%d')}.zip"

    def _is_cached(self, report_type: str, target_date: date) -> bool:
        return self._cache_path(report_type, target_date).exists()

    # ─── Network layer ────────────────────────────────────────────────────────

    def _rate_limit_wait(self) -> None:
        elapsed = time.time() - self._last_request_time
        wait = self.rate_limit - elapsed
        if wait > 0:
            time.sleep(wait)
        self._last_request_time = time.time()

    def _fetch_url(self, url: str) -> bytes:
        """Single HTTP GET with exponential backoff retry. Returns raw bytes."""
        for attempt in range(self.max_retries):
            try:
                self._rate_limit_wait()
                logger.info("GET %s (attempt %d/%d)", url, attempt + 1, self.max_retries)
                with httpx.Client(timeout=self.timeout, follow_redirects=True) as client:
                    resp = client.get(url)
                if resp.status_code == 200:
                    return resp.content
                if resp.status_code == 404:
                    raise FileNotFoundError(f"HTTP 404: {url}")
                resp.raise_for_status()
            except FileNotFoundError:
                raise
            except (httpx.TimeoutException, httpx.ConnectError, httpx.HTTPStatusError) as exc:
                if attempt == self.max_retries - 1:
                    raise
                backoff = 2 ** attempt
                logger.warning("Retry %d/%d in %ds — %s", attempt + 1, self.max_retries, backoff, exc)
                time.sleep(backoff)
        raise RuntimeError(f"Failed after {self.max_retries} attempts: {url}")

    # ─── Report fetching ──────────────────────────────────────────────────────

    def fetch_report(self, report_type: str, target_date: date, print_raw: bool = False) -> bytes:
        """
        Return raw ZIP bytes for report_type on target_date.

        Reads from cache if available; otherwise downloads, prints raw (once per
        report_type if print_raw_on_first_fetch is set), and writes to cache.
        Raises FileNotFoundError if all URL patterns fail.
        """
        cache_path = self._cache_path(report_type, target_date)

        if cache_path.exists():
            logger.debug("Cache hit: %s", cache_path)
            return cache_path.read_bytes()

        if self.offline:
            raise FileNotFoundError(
                f"Offline mode — no cache for {report_type} {target_date}: {cache_path}"
            )

        date_str = target_date.strftime("%Y%m%d")
        patterns = REPORT_URL_PATTERNS.get(report_type, [])
        last_err: Exception = FileNotFoundError(f"No patterns for {report_type}")

        for pattern in patterns:
            url = pattern.format(base_url=self.base_url, date=date_str)
            try:
                data = self._fetch_url(url)
                should_print = print_raw or (
                    self.print_raw_on_first and report_type not in self._raw_printed
                )
                if should_print:
                    self._print_raw_response(data, url, report_type, target_date)
                    self._raw_printed.add(report_type)
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_bytes(data)
                logger.info("Cached %s %s → %s", report_type, target_date, cache_path)
                return data
            except FileNotFoundError as exc:
                logger.debug("Pattern failed (%s): %s", exc, url)
                last_err = exc

        tried = [p.format(base_url=self.base_url, date=date_str) for p in patterns]
        raise FileNotFoundError(
            f"Could not fetch {report_type} for {target_date}.\n"
            f"Tried: {tried}\n"
            f"Check https://docs.misoenergy.org/marketreports/ for current naming."
        ) from last_err

    # ─── Raw response inspector (CLAUDE.md Step 1) ───────────────────────────

    def _print_raw_response(
        self, data: bytes, url: str, report_type: str, target_date: date
    ) -> None:
        """Print raw ZIP/CSV content to stdout for schema verification."""
        sep = "=" * 70
        print(f"\n{sep}")
        print(f"RAW RESPONSE — {report_type}  date={target_date}")
        print(f"URL  : {url}")
        print(f"Size : {len(data):,} bytes")
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                print(f"ZIP  : {zf.namelist()}")
                for name in zf.namelist():
                    if name.lower().endswith(".csv"):
                        with zf.open(name) as f:
                            preview = f.read(3000).decode("utf-8", errors="replace")
                        print(f"\n--- {name} (first 3 000 chars) ---")
                        print(preview)
                        break
        except zipfile.BadZipFile:
            print(f"Not a ZIP. First 500 bytes hex: {data[:500].hex()}")
        print(f"{sep}\n")

    # ─── Parsers ──────────────────────────────────────────────────────────────

    def parse_da_lmp(
        self, data: bytes, target_date: date, node_filter: Optional[list[str]] = None
    ) -> pd.DataFrame:
        """Parse DA LMP ZIP → standard DataFrame."""
        raw_text = self._extract_csv_text(data, f"DA_LMP {target_date}")
        df = self._parse_lmp_csv(raw_text, "DA", target_date)
        if node_filter and len(df):
            df = df[df["node_id"].isin(node_filter)]
        return df.reset_index(drop=True)

    def parse_rt_lmp(
        self, data: bytes, target_date: date, node_filter: Optional[list[str]] = None
    ) -> pd.DataFrame:
        """Parse RT LMP ZIP → hourly-averaged DataFrame."""
        raw_text = self._extract_csv_text(data, f"RT_LMP {target_date}")
        df = self._parse_lmp_csv(raw_text, "RT", target_date)
        if node_filter and len(df):
            df = df[df["node_id"].isin(node_filter)]
        # If data has sub-hourly granularity, collapse to hourly averages
        if len(df) and self._is_subhourly(df):
            df = self._average_to_hourly(df)
        return df.reset_index(drop=True)

    def _extract_csv_text(self, data: bytes, context: str) -> str:
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
                if not csv_names:
                    raise ValueError(f"No CSV found in ZIP for {context}: {zf.namelist()}")
                with zf.open(csv_names[0]) as f:
                    return f.read().decode("utf-8", errors="replace")
        except zipfile.BadZipFile as exc:
            raise ValueError(f"Bad ZIP for {context}") from exc

    def _parse_lmp_csv(self, raw_text: str, market_type: str, target_date: date) -> pd.DataFrame:
        """
        Flexible CSV parser that handles multiple MISO column naming conventions.
        Logs detected columns so schema changes are immediately visible.
        """
        lines = raw_text.strip().splitlines()
        if not lines:
            logger.warning("Empty CSV for %s %s", market_type, target_date)
            return pd.DataFrame()

        # Find the header row — first row containing 'node' or 'lmp' (case-insensitive)
        header_idx = 0
        for i, line in enumerate(lines):
            low = line.lower()
            if any(k in low for k in ("node", "pnode", "lmp", "hourending", "hour_ending")):
                header_idx = i
                break

        try:
            df = pd.read_csv(
                io.StringIO("\n".join(lines[header_idx:])),
                low_memory=False,
                on_bad_lines="warn",
            )
        except Exception as exc:
            logger.error("CSV parse failed for %s %s: %s", market_type, target_date, exc)
            return pd.DataFrame()

        df.columns = [
            c.strip().lower().replace(" ", "_").replace("-", "_").replace("(", "").replace(")", "")
            for c in df.columns
        ]
        logger.debug("%s %s columns detected: %s", market_type, target_date, list(df.columns))
        return self._normalize_lmp_df(df, market_type, target_date)

    def _normalize_lmp_df(
        self, df: pd.DataFrame, market_type: str, target_date: date
    ) -> pd.DataFrame:
        """Map any MISO column variant to our standard schema."""

        def _find(candidates: list[str]) -> Optional[str]:
            for c in candidates:
                if c in df.columns:
                    return c
            # Substring fallback
            for c in candidates:
                for col in df.columns:
                    if c in col:
                        return col
            return None

        node_col = _find(["node", "pnode", "name", "node_name", "pnodename", "nodeid", "nodename"])
        hour_col = _find(
            ["hourending", "hour_ending", "he", "hour", "market_hour", "markethour", "interval"]
        )
        lmp_col = _find(["lmp", "lmp_value", "value", "price", "da_lmp", "rt_lmp"])
        mcc_col = _find(["mcc", "congestion", "mcc_value", "marginal_congestion"])
        mlc_col = _find(["mlc", "loss", "mlc_value", "marginal_loss"])

        if node_col is None or lmp_col is None:
            logger.error(
                "Required columns missing. node_col=%s lmp_col=%s  available=%s",
                node_col,
                lmp_col,
                list(df.columns),
            )
            return pd.DataFrame()

        out = pd.DataFrame()
        out["node_id"] = df[node_col].astype(str).str.strip()
        out["interval_date"] = pd.Timestamp(target_date)
        out["hour_ending"] = (
            pd.to_numeric(df[hour_col], errors="coerce").astype("Int64")
            if hour_col
            else pd.array(range(1, len(df) + 1), dtype="Int64")
        )
        out["lmp"] = pd.to_numeric(df[lmp_col], errors="coerce")
        out["mcc"] = pd.to_numeric(df[mcc_col], errors="coerce") if mcc_col else 0.0
        out["mlc"] = pd.to_numeric(df[mlc_col], errors="coerce") if mlc_col else 0.0
        out["market_type"] = market_type

        out = out[out["node_id"].notna() & (out["node_id"] != "") & (out["node_id"] != "nan")]
        out = out.dropna(subset=["lmp"])
        return out

    def _is_subhourly(self, df: pd.DataFrame) -> bool:
        """Heuristic: if count per node > 24, data is likely sub-hourly."""
        if "node_id" not in df.columns:
            return False
        counts = df.groupby("node_id").size()
        return bool(counts.max() > 24)

    def _average_to_hourly(self, df: pd.DataFrame) -> pd.DataFrame:
        """Collapse sub-hourly intervals to hourly mean (simple average of ≤12 per hour)."""
        # Derive hour_ending from sub-hourly index when it exists
        grp = df.groupby(
            ["node_id", "interval_date", "hour_ending", "market_type"], dropna=False
        )
        result = grp.agg({"lmp": "mean", "mcc": "mean", "mlc": "mean"}).reset_index()
        logger.debug(
            "Averaged %d sub-hourly rows → %d hourly rows", len(df), len(result)
        )
        return result

    # ─── High-level entry points ──────────────────────────────────────────────

    def get_da_lmp(
        self,
        target_date: date,
        nodes: Optional[list[str]] = None,
        print_raw: bool = False,
    ) -> pd.DataFrame:
        data = self.fetch_report("DA_LMP", target_date, print_raw=print_raw)
        return self.parse_da_lmp(data, target_date, node_filter=nodes)

    def get_rt_lmp(
        self,
        target_date: date,
        nodes: Optional[list[str]] = None,
        final: bool = True,
        print_raw: bool = False,
    ) -> pd.DataFrame:
        report_type = "RT_LMP_FINAL" if final else "RT_LMP_PRELIM"
        data = self.fetch_report(report_type, target_date, print_raw=print_raw)
        return self.parse_rt_lmp(data, target_date, node_filter=nodes)
