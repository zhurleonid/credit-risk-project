"""Loaders for the Freddie Mac Single-Family Loan-Level Dataset (sample files).

Column order follows the General User Guide, Release 48 (October 2026).
The files are pipe-delimited and have no header row.
"""
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ORIG_COLS = [
    "fico", "first_payment", "fthb", "maturity", "msa", "mi_pct", "units",
    "occupancy", "cltv", "dti", "orig_upb", "ltv", "orig_rate", "channel",
    "ppm", "amort_type", "state", "property_type", "zip3", "loan_id",
    "purpose", "orig_term", "num_borrowers", "seller", "super_conforming",
    "pre_harp_id", "program", "harp", "valuation_method", "interest_only",
    "vantage_score",
]

PERF_COLS = [
    "loan_id", "period", "upb", "delq_status", "loan_age", "rem_months",
    "defect_date", "mod_flag", "zb_code", "zb_date", "current_rate",
    "non_int_upb", "ddlpi", "mi_recoveries", "net_sales_proceeds",
    "non_mi_recoveries", "total_expenses", "legal_costs", "maint_costs",
    "taxes_insurance", "misc_expenses", "actual_loss", "cum_mod_cost",
    "step_mod", "payment_deferral", "eltv", "zb_removal_upb",
    "delq_accrued_interest", "disaster_delq", "assistance_plan",
    "cur_mod_cost", "int_bearing_upb", "mi_cancelled", "servicer",
    "bankruptcy_cramdown",
]

ORIG_KEEP = [
    "loan_id", "fico", "first_payment", "fthb", "mi_pct", "units",
    "occupancy", "cltv", "dti", "orig_upb", "ltv", "orig_rate", "channel",
    "state", "property_type", "purpose", "orig_term", "num_borrowers", "harp",
]
ORIG_NUMERIC = [
    "fico", "first_payment", "mi_pct", "units", "cltv", "dti", "orig_upb",
    "ltv", "orig_rate", "orig_term", "num_borrowers",
]
# "Not available" codes from the user guide.
ORIG_MISSING = {
    "fico": 9999, "mi_pct": 999, "units": 99, "cltv": 999, "dti": 999,
    "ltv": 999, "num_borrowers": 99,
}

PERF_KEEP = [
    "loan_id", "period", "upb", "delq_status", "mod_flag", "zb_code",
    "zb_date", "current_rate", "mi_recoveries", "net_sales_proceeds",
    "non_mi_recoveries", "total_expenses", "actual_loss", "cum_mod_cost",
    "zb_removal_upb", "delq_accrued_interest", "disaster_delq",
    "assistance_plan",
]
PERF_TEXT = ["loan_id", "delq_status", "mod_flag", "disaster_delq", "assistance_plan"]


def _read(raw_dir: Path, kind: str, year: int, names: list[str], keep: list[str]) -> pd.DataFrame:
    """Read sample_{kind}_{year}.txt from raw_dir, a subfolder, or sample_{year}.zip."""
    fname = f"sample_{kind}_{year}.txt"
    hits = sorted(Path(raw_dir).rglob(fname))
    if hits:
        data = hits[0].read_bytes()
    else:
        zips = sorted(Path(raw_dir).rglob(f"sample_{year}.zip"))
        if not zips:
            raise FileNotFoundError(f"{fname} or sample_{year}.zip not found under {raw_dir}")
        with zipfile.ZipFile(zips[0]) as z:
            member = next(n for n in z.namelist() if n.endswith(fname))
            data = z.read(member)

    n_fields = data.split(b"\n", 1)[0].count(b"|") + 1
    if n_fields != len(names):
        raise ValueError(
            f"{fname} has {n_fields} columns but the layout in crt/freddie.py expects "
            f"{len(names)}. Compare with the file layout on the Freddie Mac dataset page."
        )
    return pd.read_csv(
        io.BytesIO(data), sep="|", header=None, names=names, usecols=keep,
        dtype=str, keep_default_na=False, na_values=[""],
    )


def load_orig(raw_dir: Path, year: int) -> pd.DataFrame:
    df = _read(raw_dir, "orig", year, ORIG_COLS, ORIG_KEEP)
    for c in ORIG_NUMERIC:
        df[c] = pd.to_numeric(df[c].str.strip(), errors="coerce")
    for c, code in ORIG_MISSING.items():
        df[c] = df[c].where(df[c] != code, np.nan)
    return df


def load_perf(raw_dir: Path, year: int) -> pd.DataFrame:
    df = _read(raw_dir, "perf", year, PERF_COLS, PERF_KEEP)
    for c in PERF_KEEP:
        if c in PERF_TEXT:
            df[c] = df[c].str.strip()
        else:
            df[c] = pd.to_numeric(df[c].str.strip(), errors="coerce")
    return df
