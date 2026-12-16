"""Low-level cleaning helpers for the hand-entered DNTY field sheet."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

_ZERO_WIDTH = r"[\u200b\u200c\u200d\ufeff]"


def clean_text(val) -> str:
    return re.sub(_ZERO_WIDTH, "", str(val)).strip()


def parse_date(val):
    """Parse a field-sheet date. Returns (date, is_excel_1900_typo)."""
    if pd.isna(val):
        return pd.NaT, False
    s = clean_text(val)
    if s == "" or s.lower() in {"nan", "na", "n/a", "none"}:
        return pd.NaT, False
    if re.match(r"^\d{4}-\d{1,2}-\d{1,2}", s):
        dt = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    else:
        dt = pd.to_datetime(s, dayfirst=True, errors="coerce")
    if pd.notna(dt) and dt.year < 2015:
        return pd.NaT, True
    return dt, False


def slice_numbers(arr, start: int, end: int) -> np.ndarray:
    """Numeric values from a row slice (e.g. the 20 sampled plants P#1..P#20), skipping blanks/typos."""
    vals = []
    for v in arr[start:end]:
        if pd.isna(v):
            continue
        txt = clean_text(v)
        if txt != "":
            try:
                vals.append(float(txt))
            except ValueError:
                pass
    return np.asarray(vals, dtype="float64")


def safe_float(v):
    if pd.isna(v):
        return None
    txt = clean_text(v)
    try:
        return float(txt) if txt != "" else None
    except ValueError:
        return None
