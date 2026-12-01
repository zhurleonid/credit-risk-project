import glob
import os
import pandas as pd

# Column names follow Freddie Mac's Single-Family Loan-Level Dataset user guide.
# Output uses the same names as stacr_loader.py so one model can be fit on both.
orig_columns = [
    "fico", "first_pay_date", "first_time_buyer", "maturity_date", "msa", "mi_pct", "units",
    "occupancy", "orig_cltv", "orig_dti", "orig_upb", "orig_ltv", "orig_rate", "channel",
    "prepay_penalty", "amort_type", "state", "property_type", "zip3", "loan_id", "purpose",
    "orig_term", "num_borrowers", "seller", "super_conforming", "pre_harp_id",
    "special_program", "harp", "valuation_method", "interest_only", "vantage_score",
]

perf_columns = [
    "loan_id", "period", "current_upb", "dlq_status", "loan_age", "months_to_maturity",
    "defect_settlement_date", "mod_flag", "zero_balance_code", "zero_balance_date",
    "current_rate", "non_ib_upb", "ddlpi", "mi_recoveries", "net_sales_proceeds",
    "non_mi_recoveries", "total_expenses", "legal_costs", "maintenance_costs",
    "taxes_insurance", "misc_expenses", "actual_loss", "cum_mod_costs", "step_rate_flag",
    "payment_deferral", "eltv", "upb_at_removal", "dlq_accrued_interest", "dlq_disaster",
    "assistance_plan", "period_mod_costs", "current_ib_upb", "mi_cancel", "servicer",
    "cramdown_costs",
]

static_cols = [
    "loan_id", "state", "zip3", "msa", "first_pay_date", "orig_term", "orig_rate",
    "orig_upb", "purpose", "channel", "property_type", "units", "occupancy",
    "num_borrowers", "first_time_buyer", "fico", "orig_ltv", "orig_cltv", "orig_dti", "mi_pct",
]

monthly_cols = [
    "period", "loan_id", "loan_age", "dlq_status", "current_rate", "current_upb",
    "upb_at_removal", "zero_balance_code", "zero_balance_date", "mod_flag",
    "actual_loss", "eltv", "assistance_plan",
]

default_codes = ["02", "03", "09", "15", "16"]
removal_codes = ["96", "98", "99"]


def read_orig(path):
    df = pd.read_csv(path, sep="|", header=None, names=orig_columns, dtype=str)
    for c in ["fico", "mi_pct", "units", "orig_cltv", "orig_dti", "orig_upb", "orig_ltv",
              "orig_rate", "orig_term", "num_borrowers"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # Freddie codes missing values as 9999 (FICO) and 999 (LTV, CLTV, DTI)
    df.loc[df["fico"] == 9999, "fico"] = None
    for c in ["orig_ltv", "orig_cltv", "orig_dti"]:
        df.loc[df[c] == 999, c] = None
    return df[static_cols]


def read_perf(path):
    chunks = []
    for chunk in pd.read_csv(path, sep="|", header=None, names=perf_columns, usecols=range(35),
                             dtype=str, chunksize=2000000):
        chunk = chunk[monthly_cols].copy()
        for c in ["loan_age", "current_rate", "current_upb", "upb_at_removal", "actual_loss", "eltv"]:
            chunk[c] = pd.to_numeric(chunk[c], errors="coerce").astype("float32")
        chunk.loc[chunk["eltv"] == 999, "eltv"] = None
        chunk["period"] = pd.to_datetime(chunk["period"], format="%Y%m")
        for c in ["dlq_status", "zero_balance_code", "mod_flag", "assistance_plan"]:
            chunk[c] = chunk[c].astype("category")
        chunks.append(chunk)
    return pd.concat(chunks, ignore_index=True)


def add_events(panel):
    panel = panel.sort_values(["loan_id", "period"]).reset_index(drop=True)
    code = panel["zero_balance_code"].astype(str).replace("nan", "")
    dlq = pd.to_numeric(panel["dlq_status"].astype(str).replace("RA", "99"), errors="coerce")
    panel["prepay"] = (code == "01").astype("int8")
    panel["default"] = code.isin(default_codes).astype("int8")
    panel["removed"] = code.isin(removal_codes).astype("int8")
    panel["dlq90"] = (dlq >= 3).astype("int8")
    panel["dlq180"] = (dlq >= 6).astype("int8")
    return panel


def loss_table(panel):
    defaults = panel[panel["default"] == 1]
    losses = defaults.groupby("loan_id").last()[["zero_balance_code", "upb_at_removal", "actual_loss"]]
    losses = losses.rename(columns={"actual_loss": "loss"}).reset_index()
    losses["severity"] = losses["loss"] / losses["upb_at_removal"]
    return losses


def load_year(folder, year):
    static = read_orig(os.path.join(folder, "sample_orig_" + str(year) + ".txt"))
    panel = add_events(read_perf(os.path.join(folder, "sample_perf_" + str(year) + ".txt")))
    static["vintage"] = year
    return static, panel, loss_table(panel)


def year_summary(static, panel, losses):
    ever = panel.groupby("loan_id")[["prepay", "default", "dlq90"]].max()
    return pd.Series({
        "loans": len(static),
        "median_fico": static["fico"].median(),
        "median_ltv": static["orig_ltv"].median(),
        "median_dti": static["orig_dti"].median(),
        "pct_prepaid": 100 * ever["prepay"].mean(),
        "pct_defaulted": 100 * ever["default"].mean(),
        "pct_ever_dlq90": 100 * ever["dlq90"].mean(),
        "avg_severity": losses["severity"].mean(),
        "total_loss": losses["loss"].sum(),
    })


if __name__ == "__main__":
    import sys
    folder = sys.argv[1]
    years = [int(y) for y in sys.argv[2:]] if len(sys.argv) > 2 else [2005, 2006, 2007, 2008]
    rows = {}
    for year in years:
        static, panel, losses = load_year(folder, year)
        static.to_parquet(os.path.join(folder, "static_" + str(year) + ".parquet"), index=False)
        panel.to_parquet(os.path.join(folder, "panel_" + str(year) + ".parquet"), index=False)
        losses.to_parquet(os.path.join(folder, "losses_" + str(year) + ".parquet"), index=False)
        rows[year] = year_summary(static, panel, losses)
    print(pd.DataFrame(rows).T.round(3).to_string())
