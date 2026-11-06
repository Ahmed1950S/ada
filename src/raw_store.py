"""Generic HTTP download with retries, and raw-file archiving with a manifest.

Same rules as src/ecb_api.py: raw files are written once and never edited;
every download is logged (URL, UTC time, SHA-256) in <raw_dir>/manifest.jsonl.
"""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

USER_AGENT = "ecb-rate-forecasting-student-project/0.1"


class DownloadError(RuntimeError):
    pass


def http_get(
    url: str,
    params: dict | None = None,
    retries: int = 5,
    timeout: int = 180,
    session: requests.Session | None = None,
    sleep=time.sleep,
) -> requests.Response:
    """GET with retries on network errors, 5xx and 429; fail fast on other 4xx."""
    sess = session or requests.Session()
    last = None
    for attempt in range(1, retries + 1):
        try:
            resp = sess.get(url, params=params, timeout=timeout, headers={"User-Agent": USER_AGENT})
        except requests.RequestException as exc:
            last = exc
        else:
            if resp.status_code == 200 and resp.content:
                return resp
            if resp.status_code >= 500 or resp.status_code == 429:
                last = DownloadError(f"HTTP {resp.status_code} (server side, usually transient)")
            else:
                raise DownloadError(f"{url}: HTTP {resp.status_code}")
        if attempt < retries:
            sleep(min(2**attempt, 30))
    raise DownloadError(f"{url}: failed after {retries} attempts: {last}")


def stamp() -> tuple[str, str]:
    now = datetime.now(timezone.utc)
    return now.strftime("%Y%m%dT%H%M%SZ"), now.isoformat(timespec="seconds")


def save_bytes(
    content: bytes,
    name: str,
    url: str,
    raw_dir: Path,
    ext: str,
    extra: dict | None = None,
    keep_file: bool = True,
) -> dict:
    """Archive one download. With keep_file=False only the manifest line is
    written (used for large AMECO zips, whose extracted rows are kept instead)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    ts, iso = stamp()
    fname = f"{name}__{ts}.{ext}"
    if keep_file:
        (raw_dir / fname).write_bytes(content)
    record = {
        "name": name,
        "url": url,
        "downloaded_utc": iso,
        "file": fname if keep_file else None,
        "bytes": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
        **(extra or {}),
    }
    with open(raw_dir / "manifest.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    return record


def latest(raw_dir: Path, name: str, ext: str) -> Path | None:
    files = sorted(raw_dir.glob(f"{name}__*.{ext}"))
    return files[-1] if files else None
