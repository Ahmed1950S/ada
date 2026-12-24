"""Optional LSEG/Refinitiv series (data/private/G8_Macros.xlsx).

LICENSED DATA. The workbook and anything that would let a reader rebuild it
stay out of the public repository (.gitignore, Requirement 4.15). Everything
in the main results runs without it; it only feeds the Euribor variant of the
market benchmark. The workbook was pulled with the RDP Excel add-in; the RICs
are EURIBOR1MD=, EURIBOR3MD=, EURIBOR6MD= (field CLOSE, daily, from 1999).

The macro sheets are NOT used: they are latest-vintage values stamped with
the reference period (no release dates), and some headings are wrong:
"Core HICP" (EUCPIX=ECI) is a monthly change, and the euro-area
"Unemployment" column (EUEMFY=ECI) is employment growth.

Written with Claude (Anthropic); see docs/ai_use.md.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

SHEET = "Euribor"
COLUMNS = {"e1m": (4, 5), "e3m": (9, 10), "e6m": (13, 14)}  # 0-based (date, value) columns


def load_euribor(path: Path) -> pd.DataFrame | None:
    if not Path(path).exists():
        return None
    raw = pd.read_excel(path, sheet_name=SHEET, header=None)
    out = {}
    for name, (c_date, c_val) in COLUMNS.items():
        ok = raw[c_date].map(lambda x: isinstance(x, datetime))      # skips headings and blanks
        v = pd.to_numeric(raw.loc[ok, c_val], errors="coerce")
        out[name] = pd.Series(v.to_numpy(float), index=pd.DatetimeIndex(raw.loc[ok, c_date])).dropna()
    return pd.DataFrame(out).sort_index()


def euribor_signals(e: pd.DataFrame) -> pd.DataFrame:
    """Forward minus 1-month Euribor (simple-interest approximation).
    No 12-month Euribor in the workbook, so no signal for the 12-month horizon."""
    f13 = (3 * e["e3m"] - 1 * e["e1m"]) / 2      # rate from month 1 to month 3
    f36 = (6 * e["e6m"] - 3 * e["e3m"]) / 3      # rate from month 3 to month 6
    return pd.DataFrame({"eur_next": f13 - e["e1m"], "eur_3m": f36 - e["e1m"], "eur_6m": f36 - e["e1m"]})


def euribor_level_signals(e: pd.DataFrame, overnight: pd.Series) -> pd.DataFrame:
    """Post-hoc correction, same formula as dataset.market_level_signals: expected
    rate minus overnight rate minus its median gap over the past 250 days."""
    d = e.join(overnight.rename("over")).dropna()
    f36 = (6 * d["e6m"] - 3 * d["e3m"]) / 3
    premium = (d["e3m"] - d["over"]).rolling(250, min_periods=60).median()
    gap = {"next": d["e3m"], "3m": f36, "6m": f36}
    return pd.DataFrame({f"eurl_{h}": x - d["over"] - premium for h, x in gap.items()})
