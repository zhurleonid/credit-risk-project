import glob
import os
import pandas as pd

# Column names follow Freddie Mac's CRT Reference Pool Disclosure File Layouts.
# The downloaded files stop at position 88, so Actual Loss (position 92) is rebuilt below.
columns = [
    "period", "pool", "loan_id", "amort_type", "seller", "state", "zip3", "msa",
    "first_pay_date", "maturity_date", "orig_term", "orig_rate", "orig_upb", "upb_at_issuance",
    "purpose", "channel", "property_type", "units", "occupancy", "num_borrowers",
    "first_time_buyer", "prepay_penalty", "fico", "orig_ltv", "orig_cltv", "orig_dti",
    "mi_pct", "updated_score_at_issuance", "special_program", "mi_type", "filler_31",
    "disaster_grace", "servicer", "loan_age", "months_to_maturity", "adjusted_rmm",
    "dlq_status", "pay_history", "current_rate", "current_upb", "current_ib_upb",
    "upb_at_removal", "zero_balance_code", "zero_balance_date", "defect_settlement_date",
    "mod_flag", "dlq_disaster", "ddlpi", "bankruptcy_flag", "foreclosure_date",
    "net_sales_proceeds", "mi_credit", "taxes_insurance", "legal_costs",
    "maintenance_costs", "cramdown_costs", "misc_expenses", "misc_credits",
    "mi_cancel", "eltv", "filler_61", "updated_score_1", "updated_score_2",
    "num_mods", "mod_program", "mod_type", "mod_first_pay_date", "mod_dti",
    "capitalized_amount", "step_rate_flag", "step1_date", "step1_rate", "step2_date",
    "step2_rate", "step3_date", "step3_rate", "step4_date", "step4_rate", "step5_date",
    "step5_rate", "dlq_accrued_interest", "period_mod_costs", "updated_score_3",
    "valuation_method", "group", "relief_refi", "assistance_plan", "payment_deferral",
]

static_cols = [
    "loan_id", "state", "zip3", "msa", "first_pay_date", "orig_term", "orig_rate",
    "orig_upb", "upb_at_issuance", "purpose", "channel", "property_type", "units",
    "occupancy", "num_borrowers", "first_time_buyer", "fico", "orig_ltv", "orig_cltv",
    "orig_dti", "mi_pct",
]

monthly_cols = [
    "period", "loan_id", "loan_age", "dlq_status", "current_rate", "current_upb",
    "upb_at_removal", "zero_balance_code", "zero_balance_date", "mod_flag",
    "net_sales_proceeds", "mi_credit", "taxes_insurance", "legal_costs",
    "maintenance_costs", "misc_expenses", "misc_credits", "dlq_accrued_interest",
    "eltv", "updated_score_1", "assistance_plan",
]

numeric_cols = [
    "orig_term", "orig_rate", "orig_upb", "upb_at_issuance", "units", "num_borrowers",
    "fico", "orig_ltv", "orig_cltv", "orig_dti", "mi_pct", "loan_age", "current_rate",
    "current_upb", "upb_at_removal", "net_sales_proceeds", "mi_credit",
    "taxes_insurance", "legal_costs", "maintenance_costs", "misc_expenses",
    "misc_credits", "dlq_accrued_interest", "eltv", "updated_score_1",
]

default_codes = ["02", "03", "09", "15", "16"]
removal_codes = ["96", "98", "99"]


def read_month(path):
    df = pd.read_csv(path, sep="|", header=None, names=columns, usecols=range(88), dtype=str)
    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # Freddie codes missing values as 9999 (FICO) and 999 (LTV, CLTV, DTI, ELTV)
    df.loc[df["fico"] == 9999, "fico"] = None
    for c in ["orig_ltv", "orig_cltv", "orig_dti", "eltv"]:
        df.loc[df[c] == 999, c] = None
    df["period"] = pd.to_datetime(df["period"], format="%Y%m")
    df["loan_id"] = df["loan_id"].str[len(df["pool"].iloc[0]):].astype("int32")
    return df


# loans stay in every later file after they leave the pool, so each loan is kept only up to its exit month
def load_deal(folder):
    files = sorted(glob.glob(os.path.join(folder, "*_lld.txt")))
    first = read_month(files[0])
    static = first[static_cols].copy()
    months = []
    ended = set()
    for path in files:
        month = read_month(path)[monthly_cols]
        month = month[~month["loan_id"].isin(ended)]
        ended.update(month.loc[month["zero_balance_code"].notna(), "loan_id"])
        for c in ["dlq_status", "zero_balance_code", "mod_flag", "assistance_plan"]:
            month[c] = month[c].astype("category")
        for c in ["loan_age", "current_rate", "current_upb", "upb_at_removal", "eltv", "updated_score_1"]:
            month[c] = month[c].astype("float32")
        months.append(month)
    panel = pd.concat(months, ignore_index=True)
    # loss fields keep updating after a default, so final losses come from the latest file
    last = read_month(files[-1])
    losses = last[last["zero_balance_code"].isin(default_codes)].copy()
    costs = losses[["upb_at_removal", "dlq_accrued_interest", "taxes_insurance", "legal_costs",
                    "maintenance_costs", "misc_expenses"]].fillna(0).sum(axis=1)
    recoveries = losses[["net_sales_proceeds", "mi_credit", "misc_credits"]].fillna(0).sum(axis=1)
    losses["loss"] = costs - recoveries
    losses["severity"] = losses["loss"] / losses["upb_at_removal"]
    losses = losses[["loan_id", "zero_balance_code", "upb_at_removal", "loss", "severity"]]
    return static, panel, losses


def add_events(panel):
    panel = panel.sort_values(["loan_id", "period"]).reset_index(drop=True)
    code = panel["zero_balance_code"].astype(str).replace("nan", "")
    dlq = pd.to_numeric(panel["dlq_status"].astype(str).replace("RA", "99"), errors="coerce")
    panel["prepay"] = (code == "01").astype(int)
    panel["default"] = code.isin(default_codes).astype(int)
    panel["removed"] = code.isin(removal_codes).astype(int)
    panel["dlq90"] = (dlq >= 3).astype(int)
    panel["dlq180"] = (dlq >= 6).astype(int)
    return panel


def pool_summary(panel):
    panel = panel.copy()
    panel["prepaid_upb"] = panel["upb_at_removal"].where(panel["prepay"] == 1, 0).fillna(0)
    panel["defaulted_upb"] = panel["upb_at_removal"].where(panel["default"] == 1, 0).fillna(0)
    panel["dlq90_upb"] = panel["current_upb"].where(panel["dlq90"] == 1, 0)
    out = panel.groupby("period").agg(
        loans=("loan_id", "count"),
        upb=("current_upb", "sum"),
        prepaid_upb=("prepaid_upb", "sum"),
        prepays=("prepay", "sum"),
        defaults=("default", "sum"),
        removals=("removed", "sum"),
        dlq90_upb=("dlq90_upb", "sum"),
    )
    start_upb = out["upb"] + out["prepaid_upb"]
    out["smm"] = out["prepaid_upb"] / start_upb
    out["cpr"] = 100 * (1 - (1 - out["smm"]) ** 12)
    out["dlq90_pct"] = 100 * out["dlq90_upb"] / out["upb"]
    return out


if __name__ == "__main__":
    import sys
    folder = sys.argv[1]
    out_folder = sys.argv[2] if len(sys.argv) > 2 else folder
    static, panel, losses = load_deal(folder)
    panel = add_events(panel)
    static.to_parquet(os.path.join(out_folder, "static.parquet"), index=False)
    panel.to_parquet(os.path.join(out_folder, "panel.parquet"), index=False)
    losses.to_parquet(os.path.join(out_folder, "losses.parquet"), index=False)
    print(pool_summary(panel).round(3).to_string())
