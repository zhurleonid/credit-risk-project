"""Download macro series from FRED and build monthly tables.

Run:  python -m crt.macro

Outputs (data/processed):
  macro_state.parquet     state, period (YYYYMM), hpi, hpi_yoy, unemp, unemp_chg_12m
  macro_national.parquet  period (YYYYMM), mortgage_rate

State "US" holds the national series and is the fallback for territories.
"""
import io
import time
import urllib.request

import numpy as np
import pandas as pd

from . import config

STATES = [
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI",
    "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN",
    "MS", "MO", "MT", "NE", "NV", "NH", "NJ", "NM", "NY", "NC", "ND", "OH",
    "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA",
    "WV", "WI", "WY",
]
START = "1995-01-01"


def fetch_fred(ids: list[str], chunk: int = 10) -> pd.DataFrame:
    """Fetch FRED series as a date-indexed frame, a few series per request."""
    frames = []
    for i in range(0, len(ids), chunk):
        part = ids[i:i + chunk]
        url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=" + ",".join(part)
        # Default urllib User-Agent on purpose: FRED stalls browser-style ones.
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=30) as r:
                    raw = r.read()
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))
        df = pd.read_csv(io.BytesIO(raw), na_values=["."], index_col=0, parse_dates=True)
        missing = set(part) - set(df.columns)
        if missing:
            raise ValueError(f"FRED did not return: {sorted(missing)}")
        frames.append(df)
        time.sleep(0.5)
    return pd.concat(frames, axis=1, sort=True)


def _period(index: pd.DatetimeIndex) -> np.ndarray:
    return (index.year * 100 + index.month).to_numpy()


def build_tables(hpi_q: pd.DataFrame, unemp_m: pd.DataFrame, rate_w: pd.Series):
    """Turn raw FRED frames (columns = state codes) into the two monthly tables."""
    rate = rate_w.resample("MS").mean().dropna()
    months = pd.date_range(START, rate.index.max(), freq="MS")

    # Quarterly HPI: place each value in the middle month of its quarter,
    # interpolate log-linearly, and hold the ends flat.
    hpi = hpi_q.copy()
    hpi.index = hpi.index + pd.DateOffset(months=1)
    hpi = np.exp(np.log(hpi).reindex(months.union(hpi.index)).interpolate("time"))
    hpi = hpi.reindex(months).ffill().bfill()

    unemp = unemp_m.reindex(months).ffill()

    state = pd.DataFrame({
        "hpi": hpi.stack(),
        "hpi_yoy": (hpi / hpi.shift(12) - 1).stack(future_stack=True),
        "unemp": unemp.stack(future_stack=True),
        "unemp_chg_12m": (unemp - unemp.shift(12)).stack(future_stack=True),
    }).reset_index(names=["date", "state"])
    state["period"] = _period(pd.DatetimeIndex(state["date"]))
    state = state.drop(columns="date").sort_values(["state", "period"]).reset_index(drop=True)

    national = pd.DataFrame({"period": _period(rate.index), "mortgage_rate": rate.to_numpy()})
    return state, national


def main():
    codes = STATES + ["US"]
    hpi_ids = [f"{s}STHPI" for s in codes]
    ur_ids = [f"{s}UR" for s in STATES] + ["UNRATE"]

    hpi_q = fetch_fred(hpi_ids)[hpi_ids].set_axis(codes, axis=1).dropna(how="all")
    unemp_m = fetch_fred(ur_ids)[ur_ids].set_axis(codes, axis=1).dropna(how="all")
    rate_w = fetch_fred(["MORTGAGE30US"])["MORTGAGE30US"].dropna()

    config.RAW_MACRO.mkdir(parents=True, exist_ok=True)
    hpi_q.to_csv(config.RAW_MACRO / "hpi_state_quarterly.csv")
    unemp_m.to_csv(config.RAW_MACRO / "unemployment_state_monthly.csv")
    rate_w.to_csv(config.RAW_MACRO / "mortgage30us_weekly.csv")

    state, national = build_tables(hpi_q[hpi_q.index >= "1994-01-01"],
                                   unemp_m[unemp_m.index >= "1994-01-01"], rate_w)
    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    state.to_parquet(config.PROCESSED / "macro_state.parquet", index=False)
    national.to_parquet(config.PROCESSED / "macro_national.parquet", index=False)
    print(f"macro_state: {len(state):,} rows, {state.state.nunique()} states, "
          f"{state.period.min()}-{state.period.max()}")
    print(f"macro_national: {len(national):,} rows, {national.period.min()}-{national.period.max()}")
    print("missing values:", state.drop(columns=["hpi_yoy", "unemp_chg_12m"]).isna().sum().sum())


if __name__ == "__main__":
    main()
