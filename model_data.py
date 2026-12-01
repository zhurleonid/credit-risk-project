import os
import numpy as np
import pandas as pd

# Builds the loan-month table for the competing risks model.
# Each row is one loan in one month: features known at the start of the month,
# and the outcome that month: 0 = still active, 1 = prepaid, 2 = defaulted.
# Default = first month 180+ days delinquent, or a default exit code, whichever comes first.

age_edges = [0, 12, 24, 36, 60, 120, 1000]
age_labels = ["age_0_12", "age_13_24", "age_25_36", "age_37_60", "age_61_120", "age_120p"]


def read_market(folder):
    pmms = pd.read_csv(os.path.join(folder, "MORTGAGE30US.csv"), index_col=0, parse_dates=True)
    pmms = pmms["MORTGAGE30US"].resample("MS").mean()
    unrate = pd.read_csv(os.path.join(folder, "UNRATE.csv"), index_col=0, parse_dates=True)
    unrate = unrate["UNRATE"].resample("MS").mean()
    # FHFA master file: purchase-only, quarterly, state level, not seasonally adjusted
    hpi = pd.read_csv(os.path.join(folder, "hpi_master.csv"), low_memory=False)
    hpi = hpi[(hpi["hpi_type"] == "traditional") & (hpi["hpi_flavor"] == "purchase-only")
              & (hpi["frequency"] == "quarterly") & (hpi["level"] == "State")]
    hpi = hpi.rename(columns={"place_id": "state", "index_nsa": "hpi"})
    hpi["quarter_start"] = pd.PeriodIndex.from_fields(year=hpi["yr"], quarter=hpi["period"], freq="Q").to_timestamp()
    return pmms, unrate, hpi[["state", "quarter_start", "hpi"]]


def build(static, panel, pmms, unrate, hpi):
    static = static.dropna(subset=["fico", "orig_ltv", "orig_dti"]).copy()
    static["orig_value"] = static["orig_upb"] / (static["orig_ltv"] / 100)
    static["orig_quarter"] = pd.to_datetime(static["first_pay_date"].astype(str), format="%Y%m").dt.to_period("Q").dt.to_timestamp()
    static = static.merge(hpi.rename(columns={"quarter_start": "orig_quarter", "hpi": "hpi_orig"}), on=["state", "orig_quarter"], how="left")

    df = panel.merge(static[["loan_id", "state", "fico", "orig_ltv", "orig_dti", "orig_value", "hpi_orig",
                             "purpose", "occupancy", "num_borrowers"]], on="loan_id", how="inner")
    df = df.sort_values(["loan_id", "period"]).reset_index(drop=True)

    # outcome, then drop every month after a loan's first exit
    event = np.where((df["default"] == 1) | (df["dlq180"] == 1), 2, np.where(df["prepay"] == 1, 1, 0))
    df["outcome"] = event
    ended = (df["outcome"] > 0) | (df["removed"] == 1)
    after = ended.astype(int).groupby(df["loan_id"]).cumsum() - ended.astype(int)
    df = df[after == 0].copy()
    df = df[df["removed"] == 0]

    # balance at the start of the month (last month's balance)
    df["start_upb"] = df.groupby("loan_id")["current_upb"].shift(1)
    df = df[df["start_upb"] > 0].copy()

    # market data, using last month's values so nothing is taken from the future
    prev = df["period"] - pd.DateOffset(months=1)
    df["pmms"] = prev.map(pmms)
    df["unrate"] = prev.map(unrate)
    df["quarter_start"] = prev.dt.to_period("Q").dt.to_timestamp()
    df = df.merge(hpi, on=["state", "quarter_start"], how="left")

    df["incentive"] = df["current_rate"] - df["pmms"]
    df["in_the_money"] = (df["incentive"] > 0.5).astype(int)
    df["burnout"] = df.groupby("loan_id")["in_the_money"].cumsum() - df["in_the_money"]
    df["current_ltv"] = 100 * df["start_upb"] / (df["orig_value"] * df["hpi"] / df["hpi_orig"])
    df["hpi_change"] = 100 * (df["hpi"] / df["hpi_orig"] - 1)
    df["cashout"] = (df["purpose"] == "C").astype(int)
    df["investor"] = (df["occupancy"] == "I").astype(int)
    df["single_borrower"] = (df["num_borrowers"] == 1).astype(int)
    age_bucket = pd.cut(df["loan_age"], bins=age_edges, labels=age_labels, right=True, include_lowest=True)
    df = pd.concat([df, pd.get_dummies(age_bucket).astype(int)], axis=1)

    keep = ["loan_id", "period", "outcome", "start_upb", "fico", "orig_ltv", "orig_dti", "current_ltv",
            "hpi_change", "incentive", "burnout", "unrate", "loan_age", "cashout", "investor",
            "single_borrower"] + age_labels
    return df[keep].dropna()


panel_cols = ["period", "loan_id", "loan_age", "current_rate", "current_upb", "prepay", "default", "removed", "dlq180"]
static_cols = ["loan_id", "state", "fico", "orig_ltv", "orig_dti", "orig_upb", "first_pay_date", "purpose",
               "occupancy", "num_borrowers"]


def build_sflld(folder, years):
    pmms, unrate, hpi = read_market(folder)
    parts = []
    for year in years:
        static = pd.read_parquet(os.path.join(folder, "sflld", "static_" + str(year) + ".parquet"), columns=static_cols)
        panel = pd.read_parquet(os.path.join(folder, "sflld", "panel_" + str(year) + ".parquet"), columns=panel_cols)
        part = build(static, panel, pmms, unrate, hpi)
        part["vintage"] = year
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def build_stacr(folder, deal):
    pmms, unrate, hpi = read_market(folder)
    static = pd.read_parquet(os.path.join(folder, "stacr", deal, "static.parquet"), columns=static_cols)
    panel = pd.read_parquet(os.path.join(folder, "stacr", deal, "panel.parquet"), columns=panel_cols)
    return build(static, panel, pmms, unrate, hpi)


vintages = [2005, 2006, 2007, 2008, 2012, 2013, 2014, 2015, 2016, 2017]


# builds one vintage at a time and appends it to the file, so memory stays low on a laptop
def write_sflld(folder, years, path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    pmms, unrate, hpi = read_market(folder)
    writer = None
    counts = {}
    for year in years:
        static = pd.read_parquet(os.path.join(folder, "sflld", "static_" + str(year) + ".parquet"), columns=static_cols)
        panel = pd.read_parquet(os.path.join(folder, "sflld", "panel_" + str(year) + ".parquet"), columns=panel_cols)
        part = build(static, panel, pmms, unrate, hpi)
        part["vintage"] = year
        for c in part.columns:
            if part[c].dtype == "float64" or (part[c].dtype == "int64" and c not in ["loan_id", "outcome", "vintage"]):
                part[c] = part[c].astype("float32")
        part["outcome"] = part["outcome"].astype("int8")
        part["vintage"] = part["vintage"].astype("int16")
        table = pa.Table.from_pandas(part, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(path, table.schema)
        writer.write_table(table)
        counts[year] = part["outcome"].value_counts().sort_index()
        print("built", year, len(part), "loan-months")
    writer.close()
    summary = pd.DataFrame(counts).T
    summary.columns = ["active", "prepaid", "defaulted"]
    return summary


if __name__ == "__main__":
    import sys
    folder = sys.argv[1]
    summary = write_sflld(folder, vintages, os.path.join(folder, "model_data.parquet"))
    print(summary.to_string())
