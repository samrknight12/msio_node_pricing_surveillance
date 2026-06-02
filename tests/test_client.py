"""Unit tests for data/ingestion/miso_client.py — retry logic and parsing."""

import io
import zipfile
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch, call

import httpx
import pandas as pd
import pytest

from data.ingestion.miso_client import MISOClient


MOCK_CONFIG = {
    "api": {
        "base_url": "https://docs.misoenergy.org/marketreports",
        "rate_limit_seconds": 0.0,
        "max_retries": 3,
        "timeout_seconds": 5,
        "print_raw_on_first_fetch": False,
    }
}

_TEST_DATE = date(2024, 1, 15)


def _make_zip(csv_content: str, filename: str = "data.csv") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(filename, csv_content)
    return buf.getvalue()


DA_CSV = (
    "Node,HourEnding,LMP,MCC,MLC\n"
    "NODE_A,1,30.0,0.5,-0.2\n"
    "NODE_A,2,31.0,0.6,-0.3\n"
)

RT_CSV = (
    "Node,HourEnding,LMP,MCC,MLC\n"
    "NODE_A,1,25.0,0.4,-0.1\n"
    "NODE_A,2,27.0,0.5,-0.2\n"
)


@pytest.fixture
def client(tmp_path):
    return MISOClient(MOCK_CONFIG, cache_dir=tmp_path, offline=False)


class TestFetchWithRetry:
    def test_success_on_first_attempt(self, client, tmp_path):
        zip_bytes = _make_zip(DA_CSV)
        with patch("httpx.Client") as mock_cls:
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.content = zip_bytes
            mock_cls.return_value.__enter__.return_value.get.return_value = mock_resp

            data = client.fetch_report("DA_LMP", _TEST_DATE)
        assert data == zip_bytes

    def test_retries_on_timeout(self, client, tmp_path):
        zip_bytes = _make_zip(DA_CSV)
        call_count = {"n": 0}

        def fake_get(url, **kwargs):
            call_count["n"] += 1
            if call_count["n"] < 3:
                raise httpx.TimeoutException("timeout")
            resp = MagicMock()
            resp.status_code = 200
            resp.content = zip_bytes
            return resp

        with patch("httpx.Client") as mock_cls:
            mock_cls.return_value.__enter__.return_value.get.side_effect = fake_get
            data = client.fetch_report("DA_LMP", _TEST_DATE)

        assert call_count["n"] == 3
        assert data == zip_bytes

    def test_raises_after_max_retries(self, client, tmp_path):
        with patch("httpx.Client") as mock_cls:
            mock_cls.return_value.__enter__.return_value.get.side_effect = (
                httpx.TimeoutException("timeout")
            )
            with pytest.raises((httpx.TimeoutException, RuntimeError)):
                client._fetch_url("http://example.com/test.zip")

    def test_404_raises_immediately(self, client, tmp_path):
        with patch("httpx.Client") as mock_cls:
            mock_resp = MagicMock()
            mock_resp.status_code = 404
            mock_cls.return_value.__enter__.return_value.get.return_value = mock_resp
            with pytest.raises(FileNotFoundError):
                client._fetch_url("http://example.com/test.zip")


class TestCaching:
    def test_cache_hit_skips_network(self, client, tmp_path):
        zip_bytes = _make_zip(DA_CSV)
        cache_path = tmp_path / "DA_LMP" / f"{_TEST_DATE.strftime('%Y%m%d')}.zip"
        cache_path.parent.mkdir(parents=True)
        cache_path.write_bytes(zip_bytes)

        with patch("httpx.Client") as mock_cls:
            data = client.fetch_report("DA_LMP", _TEST_DATE)
            mock_cls.assert_not_called()  # no network call made

        assert data == zip_bytes

    def test_offline_mode_no_cache_raises(self, tmp_path):
        offline_client = MISOClient(MOCK_CONFIG, cache_dir=tmp_path, offline=True)
        with pytest.raises(FileNotFoundError):
            offline_client.fetch_report("DA_LMP", _TEST_DATE)

    def test_response_is_cached(self, client, tmp_path):
        zip_bytes = _make_zip(DA_CSV)
        with patch("httpx.Client") as mock_cls:
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.content = zip_bytes
            mock_cls.return_value.__enter__.return_value.get.return_value = mock_resp
            client.fetch_report("DA_LMP", _TEST_DATE)

        cache_path = tmp_path / "DA_LMP" / f"{_TEST_DATE.strftime('%Y%m%d')}.zip"
        assert cache_path.exists()
        assert cache_path.read_bytes() == zip_bytes


class TestParsers:
    def test_parse_da_lmp_columns(self, client):
        df = client.parse_da_lmp(_make_zip(DA_CSV), _TEST_DATE)
        assert set(df.columns) >= {"node_id", "interval_date", "hour_ending", "lmp", "market_type"}
        assert len(df) == 2
        assert df.iloc[0]["market_type"] == "DA"

    def test_parse_rt_lmp_columns(self, client):
        df = client.parse_rt_lmp(_make_zip(RT_CSV), _TEST_DATE)
        assert "lmp" in df.columns
        assert df.iloc[0]["market_type"] == "RT"

    def test_node_filter_applied(self, client):
        csv = DA_CSV + "NODE_B,1,20.0,0.1,-0.1\n"
        df = client.parse_da_lmp(_make_zip(csv), _TEST_DATE, node_filter=["NODE_A"])
        assert all(df["node_id"] == "NODE_A")
        assert len(df) == 2

    def test_lmp_values_correct(self, client):
        df = client.parse_da_lmp(_make_zip(DA_CSV), _TEST_DATE)
        assert df[df["hour_ending"] == 1]["lmp"].iloc[0] == pytest.approx(30.0)
        assert df[df["hour_ending"] == 2]["lmp"].iloc[0] == pytest.approx(31.0)

    def test_subhourly_averaged_to_hourly(self, client):
        # Build 48 5-min rows (2 per HE for 24 hours)
        rows = "\n".join(
            f"NODE_A,{he},{lmp:.1f},0.0,0.0"
            for he in range(1, 25)
            for lmp in [25.0, 27.0]
        )
        csv = "Node,HourEnding,LMP,MCC,MLC\n" + rows
        df = client.parse_rt_lmp(_make_zip(csv), _TEST_DATE)
        # After averaging, should have 24 rows
        assert len(df) == 24
        assert df["lmp"].iloc[0] == pytest.approx(26.0)  # mean of 25 and 27

    def test_bad_zip_raises_value_error(self, client):
        with pytest.raises(ValueError):
            client._extract_csv_text(b"not a zip", "test")
