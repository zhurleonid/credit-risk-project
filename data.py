import glob
import os
import re
import sys
import numpy as np
import pandas as pd

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = os.path.join(DATA, "clean")
VINTAGES = [2005, 2006, 2007, 2008, 2012, 2013, 2014, 2015, 2016, 2017]
DEALS = ["2017-DNA1", "2017-DNA2", "2017-DNA3", "2018-DNA1", "2018-DNA2", "2018-DNA3",
         "2019-DNA1", "2019-DNA2", "2019-DNA3", "2019-DNA4"]
DEFAULT_CODES = ["02", "03", "09", "15", "16"]
AGES = [0, 12, 24, 36, 60, 120, 1000]
AGE_COLS = ["age_0_12", "age_13_24", "age_25_36", "age_37_60", "age_61_120", "age_120p"]

SFLLD_ORIG = {0: "fico", 1: "first_pay_date", 5: "mi_pct", 7: "occupancy", 9: "orig_dti", 10: "orig_upb",
              11: "orig_ltv", 12: "orig_rate", 16: "state", 19: "loan_id", 20: "purpose", 22: "num_borrowers"}
SFLLD_PERF = {0: "loan_id", 1: "period", 2: "current_upb", 3: "dlq_status", 4: "loan_age",
              8: "zero_balance_code", 10: "current_rate", 21: "loss"}
STACR = {0: "period", 2: "loan_id", 5: "state", 8: "first_pay_date", 10: "orig_term", 11: "orig_rate",
         12: "orig_upb", 13: "upb_at_issuance", 14: "purpose", 18: "occupancy", 19: "num_borrowers",
         22: "fico", 23: "orig_ltv", 25: "orig_dti", 26: "mi_pct", 33: "loan_age", 36: "dlq_status",
         38: "current_rate", 39: "current_upb", 41: "upb_at_removal", 42: "zero_balance_code",
         43: "zero_balance_date", 50: "net_sales_proceeds", 51: "mi_credit", 52: "taxes_insurance",
         53: "legal_costs", 54: "maintenance_costs", 56: "misc_expenses", 57: "misc_credits",
         80: "dlq_accrued_interest"}
TEXT = ["loan_id", "state", "purpose", "occupancy", "dlq_status", "zero_balance_code", "period",
        "first_pay_date", "zero_balance_date"]


def read(path, cols):
    df = pd.read_csv(path, sep="|", header=None, usecols=list(cols), dtype=str).rename(columns=cols)
    for c in df.columns:
        if c not in TEXT:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    if "fico" in df:
        df.loc[df.fico == 9999, "fico"] = np.nan
    for c in ["orig_ltv", "orig_dti"]:
        if c in df:
            df.loc[df[c] == 999, c] = np.nan
    for c in ["period", "first_pay_date", "zero_balance_date"]:
        if c in df:
            df[c] = pd.to_datetime(df[c], format="%Y%m", errors="coerce")
    return df


def market():
    pmms = pd.read_csv(f"{DATA}/MORTGAGE30US.csv", index_col=0, parse_dates=True).iloc[:, 0].resample("MS").mean()
    unrate = pd.read_csv(f"{DATA}/UNRATE.csv", index_col=0, parse_dates=True).iloc[:, 0].resample("MS").mean()
    h = pd.read_csv(f"{DATA}/hpi_master.csv", low_memory=False)
    h = h[(h.hpi_type == "traditional") & (h.hpi_flavor == "purchase-only") & (h.frequency == "quarterly") & (h.level == "State")]
    h["month"] = pd.to_datetime(dict(year=h.yr, month=(h.period - 1) * 3 + 1, day=1))
    hpi = h.pivot_table(index="month", columns="place_id", values="index_nsa")
    hpi = hpi.reindex(pd.date_range(hpi.index.min(), hpi.index.max() + pd.DateOffset(months=2), freq="MS")).ffill()
    hpi["US"] = hpi.mean(axis=1)
    return pd.DataFrame({"pmms": pmms, "unrate": unrate}), hpi


def lookup_hpi(hpi, months, states):
    states = np.where(np.isin(states, hpi.columns), states, "US")
    rows = hpi.index.get_indexer(months)
    cols = hpi.columns.get_indexer(states)
    return np.where(rows >= 0, hpi.values[np.maximum(rows, 0), cols], np.nan)


def loan_months(loans, months, macro, hpi):
    loans = loans[["loan_id", "state", "first_pay_date", "orig_upb", "orig_ltv", "fico", "orig_dti", "purpose",
                   "occupancy", "num_borrowers"]].dropna(subset=["fico", "orig_ltv", "orig_dti"])
    df = months.merge(loans, on="loan_id").sort_values(["loan_id", "period"])
    first_exit = df[df.zero_balance_code.notna()].groupby("loan_id").period.min()
    df = df[df.period <= df.loan_id.map(first_exit).fillna(pd.Timestamp.max)]
    code = df.zero_balance_code.fillna("")
    dlq = pd.to_numeric(df.dlq_status.replace("RA", "99"), errors="coerce")
    df["outcome"] = np.select([code.isin(DEFAULT_CODES) | (dlq >= 6), code == "01"], [2, 1], 0)
    exited = (df.outcome > 0).astype(int).groupby(df.loan_id).cumsum() - (df.outcome > 0)
    df = df[(exited == 0) & ~code.isin(["96", "98", "99"])].copy()
    df["start_upb"] = df.groupby("loan_id").current_upb.shift(1)
    df = df[df.start_upb > 0].copy()
    prev = df.period - pd.DateOffset(months=1)
    df["pmms"] = prev.map(macro.pmms).values
    df["unrate"] = prev.map(macro.unrate).values
    hpi_now = lookup_hpi(hpi, prev, df.state.values)
    hpi_orig = lookup_hpi(hpi, df.first_pay_date, df.state.values)
    df["current_ltv"] = 100 * df.start_upb / (df.orig_upb / (df.orig_ltv / 100) * hpi_now / hpi_orig)
    df["incentive"] = df.current_rate - df.pmms
    itm = (df.incentive > 0.5).astype(int)
    df["burnout"] = itm.groupby(df.loan_id).cumsum() - itm
    df["cashout"] = (df.purpose == "C").astype(int)
    df["investor"] = (df.occupancy == "I").astype(int)
    df["single_borrower"] = (df.num_borrowers == 1).astype(int)
    df = df.join(pd.get_dummies(pd.cut(df.loan_age, AGES, labels=AGE_COLS, include_lowest=True)).astype("int8"))
    keep = ["loan_id", "period", "outcome", "start_upb", "fico", "orig_ltv", "orig_dti", "current_ltv",
            "incentive", "burnout", "unrate", "cashout", "investor", "single_borrower"] + AGE_COLS
    out = df[keep].dropna()
    return out.astype({c: "float32" for c in keep[3:]})


def default_events(lm, final):
    ev = lm[lm.outcome == 2][["loan_id", "period", "start_upb", "current_ltv"]].merge(final, on="loan_id")
    dlq = pd.to_numeric(ev.final_dlq.replace("RA", "99"), errors="coerce")
    liquidated = ev.final_code.isin(DEFAULT_CODES) & ev.loss.notna()
    cured = (ev.final_code == "01") | (ev.final_code.isna() & (dlq <= 1))
    ev = ev[liquidated | cured].copy()
    ev["lgd"] = np.where(liquidated[liquidated | cured], ev.loss, 0) / ev.start_upb
    return ev[["loan_id", "period", "start_upb", "current_ltv", "lgd"]]


def stacr_loss(df):
    costs = df[["upb_at_removal", "dlq_accrued_interest", "taxes_insurance", "legal_costs", "maintenance_costs",
                "misc_expenses"]].fillna(0).sum(axis=1)
    credits = df[["net_sales_proceeds", "mi_credit", "misc_credits"]].fillna(0).sum(axis=1)
    return np.where(df.zero_balance_code.isin(DEFAULT_CODES), costs - credits, np.nan)


def deal_files(deal):
    prefix = deal[2:4] + deal[5:]
    first = sorted(glob.glob(f"{DATA}/issuance/{prefix}_*") + glob.glob(f"{DATA}/stacr/{deal}/{prefix}_*"))[0]
    last = sorted(glob.glob(f"{DATA}/latest/{prefix}_*"))[-1]
    return first, last


def realized_path(first, last):
    cutoff = read(first, {0: "period"}).period.iloc[0]
    loans = read(last, STACR)
    loans = loans[~(loans.zero_balance_date <= cutoff)].copy()
    loans["loss"] = stacr_loss(loans)
    through = loans.period.iloc[0]
    horizon = (through.year - cutoff.year) * 12 + through.month - cutoff.month
    b0 = loans.upb_at_issuance.values.astype(float)
    r = loans.orig_rate.values.astype(float) / 1200
    age0 = (cutoff.year - loans.first_pay_date.dt.year) * 12 + cutoff.month - loans.first_pay_date.dt.month + 1
    n0 = np.maximum(loans.orig_term.values - age0.values, 1)
    exit_date = loans.zero_balance_date
    exit_month = np.where(exit_date.notna(), np.clip((exit_date.dt.year - cutoff.year) * 12 + exit_date.dt.month - cutoff.month, 1, None), horizon + 1)
    is_default = loans.zero_balance_code.isin(DEFAULT_CODES).values
    t = np.arange(horizon + 1)
    total = ((1 + r) ** n0)[:, None]
    sched = np.maximum(b0[:, None] * (total - (1 + r)[:, None] ** t) / (total - 1), 0)
    rows = []
    for m in range(1, horizon + 1):
        leaving, staying = exit_month == m, exit_month > m
        out = sched[leaving, m - 1]
        rows.append({"month": m, "period": cutoff + pd.DateOffset(months=m),
                     "start_balance": sched[exit_month >= m, m - 1].sum(),
                     "prepaid": out[~is_default[leaving]].sum(), "defaulted": out[is_default[leaving]].sum(),
                     "loss": np.nansum(loans.loss.values[leaving]),
                     "scheduled": (sched[staying, m - 1] - sched[staying, m]).sum(),
                     "end_balance": sched[staying, m].sum()})
    path = pd.DataFrame(rows)
    path["original_balance"] = b0.sum()
    return path


def split_classes(text):
    out = {}
    for part in str(text).split("\n"):
        m = re.match(r"\s*([A-Z]+)-?([0-9A-Z]+)\s*:?\s*(.+)", part.strip())
        if m:
            out[m.group(1) + "-" + m.group(2)] = m.group(3).strip()
    return out


def number(text):
    digits = re.sub(r"[^0-9.]", "", str(text).split("(")[0])
    return float(digits) if digits and "Retained" not in str(text) else np.nan


def deal_table():
    raw = pd.read_excel(f"{DATA}/stacr-pricing.xlsx", header=None)
    raw.index = [str(v).strip() for v in raw[0]]
    raw.columns = [str(v).replace("STACR", "").strip() for v in raw.iloc[0]]
    rows = []
    for deal in DEALS:
        col = raw[deal]
        ce = split_classes(col["Initial Credit Enhancement"])
        size, spread = split_classes(col["Bond Issuance"]), split_classes(col["Spread"])
        ladder = ["A-H", "M-1", "M-2", "B-1", "B-2"]
        for i, c in enumerate(ladder[1:], 1):
            rows.append({"deal": deal, "class": c, "attach": number(ce[c]) / 100, "detach": number(ce[ladder[i - 1]]) / 100,
                         "issued": number(size.get(c)), "spread_bps": 100 * number(spread.get(c)),
                         "min_ce": float(col["Minimum Credit Enhancement"]),
                         "call_date": pd.Timestamp(col["Expected Call Date"]),
                         "maturity_date": pd.Timestamp(col["Maturity Date"])})
    return pd.DataFrame(rows)


def dna1_month(path):
    df = read(path, {k: v for k, v in STACR.items() if k in (0, 2, 33, 36, 38, 39, 42, 43)})
    return df[df.zero_balance_date.isna() | (df.zero_balance_date >= df.period - pd.DateOffset(months=3))]


def pool(path):
    loans = read(path, STACR)
    loans = loans[loans.zero_balance_code.isna()].copy()
    loans["deal_cutoff"] = loans.period.iloc[0]
    return loans[["loan_id", "deal_cutoff", "state", "first_pay_date", "orig_upb", "orig_ltv", "orig_rate", "orig_term",
                  "upb_at_issuance", "current_rate", "loan_age", "fico", "orig_dti", "purpose", "occupancy",
                  "num_borrowers", "mi_pct"]]


if __name__ == "__main__":
    os.makedirs(f"{OUT}/months", exist_ok=True)
    macro, hpi = market()
    macro.to_parquet(f"{OUT}/macro.parquet")
    hpi.to_parquet(f"{OUT}/hpi.parquet")
    deal_table().to_csv(f"{OUT}/deals.csv", index=False)

    events = []
    for year in VINTAGES:
        loans = read(f"{DATA}/sflld/sample_orig_{year}.txt", SFLLD_ORIG)
        months = read(glob.glob(f"{DATA}/sflld/sample_perf_{year}.txt*")[0], SFLLD_PERF).sort_values(["loan_id", "period"])
        lm = loan_months(loans, months, macro, hpi)
        lm.to_parquet(f"{OUT}/months/{year}.parquet", index=False)
        final = months.groupby("loan_id").last().reset_index()
        final = final.rename(columns={"zero_balance_code": "final_code", "dlq_status": "final_dlq"})
        events.append(default_events(lm, final[["loan_id", "final_code", "final_dlq", "loss"]]).assign(source=str(year)))
        print(year, len(lm), "loan-months", lm.outcome.value_counts().to_dict())

    files = sorted(glob.glob(f"{DATA}/stacr/2018-DNA1/18DNA1_*_lld.txt*"))
    months = pd.concat([dna1_month(f) for f in files])
    loans = read(files[0], STACR)
    lm = loan_months(loans, months, macro, hpi)
    lm.to_parquet(f"{OUT}/months/DNA1.parquet", index=False)
    last = read(files[-1], STACR)
    final = pd.DataFrame({"loan_id": last.loan_id, "final_code": last.zero_balance_code, "final_dlq": last.dlq_status,
                          "loss": stacr_loss(last)})
    events.append(default_events(lm, final).assign(source="DNA1"))
    pd.concat(events).to_parquet(f"{OUT}/events.parquet", index=False)
    print("DNA1", len(lm), "loan-months", lm.outcome.value_counts().to_dict())

    pools, paths = [], []
    for deal in DEALS:
        first, last = deal_files(deal)
        pools.append(pool(first).assign(deal=deal))
        paths.append(realized_path(first, last).assign(deal=deal))
        print(deal, "pool and realized history built")
    pd.concat(pools).to_parquet(f"{OUT}/pools.parquet", index=False)
    pd.concat(paths).to_parquet(f"{OUT}/realized.parquet", index=False)
