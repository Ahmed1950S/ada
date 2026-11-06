"""Minimal client for the ECB Data Portal SDMX REST API.

Design choices
--------------
* Every download is saved untouched in data/raw/ecb/ with the download
  timestamp in the file name, and logged in a manifest (URL, time, SHA-256,
  first/last period). Raw files are never edited; all cleaning happens in
  later steps. This lets you prove what you downloaded and when, which
  matters for the pre-registration and the 14 December freeze.
* A series can have several candidate keys. They are tried in order, and the
  key that worked is written to the manifest, so a wrong key fails loudly
  instead of silently returning a different series.
"""
from __future__ import annotations

import hashlib
import io
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://data-api.ecb.europa.eu/service/data"
USER_AGENT = "ecb-rate-forecasting-student-project/0.1"


class ECBRequestError(RuntimeError):
    """Raised when a series cannot be downloaded or parsed."""


def build_url(flow: str, key: str) -> str:
    """An empty key means the whole dataflow."""
    return f"{BASE_URL}/{flow}/{key}" if key else f"{BASE_URL}/{flow}"


def fetch_csv(
    flow: str,
    key: str,
    start: str | None = "1998-01-01",
    end: str | None = None,
    retries: int = 5,
    timeout: int = 120,
    session: requests.Session | None = None,
    sleep=time.sleep,
    extra_params: dict | None = None,
) -> tuple[str, str]:
    """Download one query in the ECB 'csvdata' format.

    Returns (csv_text, full_url). Raises ECBRequestError on failure.
    * 5xx and 429 (server side, often transient): retried with backoff.
    * 404 (no series matches the key, or no data in the window) and other
      4xx (bad request): not retried, since retrying cannot fix the key.
    """
    params = {"format": "csvdata"}
    if start:
        params["startPeriod"] = start
    if end:
        params["endPeriod"] = end
    params.update(extra_params or {})
    sess = session or requests.Session()
    url = build_url(flow, key)
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = sess.get(
                url,
                params=params,
                timeout=timeout,
                headers={"User-Agent": USER_AGENT, "Accept": "text/csv"},
            )
        except requests.RequestException as exc:
            last_error = exc
        else:
            if resp.status_code == 200 and resp.text.strip():
                return resp.text, resp.url
            if resp.status_code == 200:
                # Empty body: the key may be valid but has no observations in
                # the window (e.g. a discontinued series). Not a server error.
                raise ECBRequestError(f"{flow}/{key}: HTTP 200 but no observations in the window.")
            if resp.status_code == 404:
                raise ECBRequestError(
                    f"{flow}/{key}: HTTP 404, no series matches this key "
                    f"(or no data in the window)."
                )
            if resp.status_code >= 500 or resp.status_code == 429:
                last_error = ECBRequestError(
                    f"HTTP {resp.status_code} (ECB server error, usually transient; retry later)"
                )
            else:
                body = resp.text[:200] if "<html" not in resp.text[:200].lower() else "(HTML error page)"
                raise ECBRequestError(f"{flow}/{key}: HTTP {resp.status_code}: {body}")
        if attempt < retries:
            sleep(min(2**attempt, 30))
    raise ECBRequestError(f"{flow}/{key}: failed after {retries} attempts: {last_error}")


def parse_csvdata(text: str) -> pd.DataFrame:
    """Parse ECB csvdata into a long frame: KEY, TIME_PERIOD, OBS_VALUE, TITLE."""
    df = pd.read_csv(io.StringIO(text), dtype=str)
    required = {"KEY", "TIME_PERIOD", "OBS_VALUE"}
    missing = required - set(df.columns)
    if missing:
        raise ECBRequestError(
            f"Unexpected CSV layout: missing {sorted(missing)}; "
            f"first columns are {list(df.columns)[:12]}"
        )
    keep = ["KEY", "TIME_PERIOD", "OBS_VALUE"] + [c for c in ("TITLE",) if c in df.columns]
    out = df[keep].copy()
    out["OBS_VALUE"] = pd.to_numeric(out["OBS_VALUE"], errors="coerce")
    return out


def save_raw(text: str, name: str, url: str, key_used: str, raw_dir: Path) -> dict:
    """Write the raw CSV and append a manifest line. Returns the manifest record."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    path = raw_dir / f"{name}__{stamp}.csv"
    path.write_text(text, encoding="utf-8")
    parsed = parse_csvdata(text)
    record = {
        "name": name,
        "key_used": key_used,
        "url": url,
        "downloaded_utc": now.isoformat(timespec="seconds"),
        "file": path.name,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "n_rows": int(len(parsed)),
        "series": sorted(parsed["KEY"].unique().tolist()),
        "first_period": str(parsed["TIME_PERIOD"].min()),
        "last_period": str(parsed["TIME_PERIOD"].max()),
    }
    with open(raw_dir / "manifest.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    return record


def fetch_first_working(
    name: str,
    candidates: list[tuple[str, str]],
    raw_dir: Path,
    start: str | None = "1998-01-01",
    session: requests.Session | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Try (flow, key) candidates in order; save and parse the first that works."""
    errors = []
    for flow, key in candidates:
        try:
            text, url = fetch_csv(flow, key, start=start, session=session)
        except ECBRequestError as exc:
            errors.append(str(exc))
            continue
        record = save_raw(text, name, url, f"{flow}/{key}", raw_dir)
        return parse_csvdata(text), record
    raise ECBRequestError(f"{name}: no candidate key worked:\n  " + "\n  ".join(errors))


def latest_raw(name: str, raw_dir: Path) -> Path | None:
    """Most recent raw file for a series name (file names sort by timestamp)."""
    files = sorted(raw_dir.glob(f"{name}__*.csv"))
    return files[-1] if files else None
