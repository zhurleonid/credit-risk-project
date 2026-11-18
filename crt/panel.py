"""Build the loan table and the loan-month panel from Freddie Mac sample files.

Run:  python -m crt.panel                 (all vintages in config.VINTAGES)
      python -m crt.panel 2006 2007       (selected vintages)

Outputs (data/processed), one parquet file per vintage:
  loans/YYYY.parquet   one row per loan: origination fields and final outcome
  panel/YYYY.parquet   one row per loan per month, up to the first event

Panel `status`: 0 = active, 1 = prepaid this month, 2 = defaulted this month.
A loan's rows stop at its first event. Loans that leave for other reasons
(repurchase, reperforming-loan securitisation) or reach the data cutoff simply
end with status 0.

Timing: balance, note rate and delinquency are lagged one month (known at the
start of the month). Macro variables are for the same month as the outcome,
because the model is used conditional on a macro scenario path.
"""
import sys

import numpy as np
import pandas as pd

from . import config, freddie


def month_index(yyyymm):
    """YYYYMM -> consecutive month number."""
    return yyyymm // 100 * 12 + yyyymm % 100 - 1


def from_month_index(idx):
    return idx // 12 * 100 + idx % 12 + 1


def build_vintage(year, raw_dir, macro_state, macro_national):
    orig = freddie.load_orig(raw_dir, year)
    orig = orig[orig["orig_term"].between(config.MIN_TERM, config.MAX_TERM)].copy()
    perf = freddie.load_perf(raw_dir, year)
    perf = perf[perf["loan_id"].isin(orig["loan_id"])]
    perf = perf.sort_values(["loan_id", "period"]).reset_index(drop=True)

    # ---- events -----------------------------------------------------------
    reo = perf["delq_status"].isin(["RA", "R"])
    dq = pd.to_numeric(perf["delq_status"], errors="coerce")
    perf["dq"] = dq.where(~reo, config.D180_STATUS).fillna(0).clip(upper=config.D180_STATUS)
    # Forbearance rule: ignore delinquency while protected, and for a grace
    # period afterwards. REO and credit-related removals always count.
    in_plan = (perf["assistance_plan"] == "F") | (perf["disaster_delq"] == "Y")
    by_loan = in_plan.groupby(perf["loan_id"], sort=False)
    protected = in_plan.copy()
    for k in range(1, config.FORBEARANCE_GRACE_MONTHS + 1):
        protected |= by_loan.shift(k, fill_value=False)
    perf["forbearance"] = in_plan
    d180 = ((dq >= config.D180_STATUS) & ~protected) | reo
    is_default = d180 | perf["zb_code"].isin(config.ZB_CREDIT)
    is_prepay = (perf["zb_code"] == config.ZB_PREPAID) & ~is_default
    perf["status"] = np.select([is_default, is_prepay], [2, 1], 0).astype("int8")

    # ---- loan table: static fields plus final outcome ----------------------
    g = perf.groupby("loan_id", sort=False)
    last = g[["zb_code", "zb_date", "zb_removal_upb", "actual_loss",
              "net_sales_proceeds", "total_expenses", "mi_recoveries",
              "non_mi_recoveries", "delq_accrued_interest", "cum_mod_cost"]].last()
    last["last_period"] = g["period"].max()
    last["ever_modified"] = perf["mod_flag"].notna().groupby(perf["loan_id"], sort=False).max()
    events = perf[perf["status"] > 0].drop_duplicates("loan_id").set_index("loan_id")
    last["event"] = events["status"].reindex(last.index).fillna(0).astype("int8")
    last["event_period"] = events["period"].reindex(last.index)

    orig["vintage"] = year
    fp_idx = month_index(orig["first_payment"])
    orig["orig_period"] = from_month_index(fp_idx - config.ORIG_LAG_MONTHS)
    states = set(macro_state["state"])
    orig["macro_state"] = orig["state"].where(orig["state"].isin(states), "US")
    orig = orig.merge(
        macro_state[["state", "period", "hpi"]].rename(
            columns={"state": "macro_state", "period": "orig_period", "hpi": "hpi_orig"}),
        on=["macro_state", "orig_period"], how="left")
    orig = orig.merge(
        macro_national.rename(columns={"period": "orig_period", "mortgage_rate": "mkt_rate_orig"}),
        on="orig_period", how="left")
    orig["sato"] = orig["orig_rate"] - orig["mkt_rate_orig"]
    loans = orig.merge(last.reset_index(), on="loan_id", how="inner")

    # ---- panel: keep rows up to and including the first event --------------
    had_event = (perf["status"] > 0).astype("int8")
    prior_events = had_event.groupby(perf["loan_id"], sort=False).cumsum() - had_event
    g = perf.groupby("loan_id", sort=False)
    perf["upb_lag"] = g["upb"].shift(1)
    perf["rate_lag"] = g["current_rate"].shift(1)
    perf["dq_lag"] = g["dq"].shift(1).fillna(0).astype("int8")
    perf["forbearance_lag"] = g["forbearance"].shift(1, fill_value=False)
    perf["modified"] = perf["mod_flag"].notna().groupby(perf["loan_id"], sort=False).cummax()
    panel = perf.loc[prior_events == 0, ["loan_id", "period", "status", "upb_lag",
                                         "rate_lag", "dq_lag", "forbearance_lag",
                                         "modified"]]

    panel = panel.merge(
        loans[["loan_id", "first_payment", "orig_upb", "orig_rate", "ltv",
               "macro_state", "hpi_orig"]], on="loan_id", how="left")
    panel = panel.merge(
        macro_state.rename(columns={"state": "macro_state"}),
        on=["macro_state", "period"], how="left")
    panel = panel.merge(macro_national, on="period", how="left")

    panel["upb_lag"] = panel["upb_lag"].fillna(panel["orig_upb"])
    panel["rate_lag"] = panel["rate_lag"].fillna(panel["orig_rate"])
    panel["age"] = (month_index(panel["period"]) - month_index(panel["first_payment"]) + 1).astype("int16")
    panel["hpi_ratio"] = panel["hpi"] / panel["hpi_orig"]
    panel["cur_ltv"] = panel["ltv"] * (panel["upb_lag"] / panel["orig_upb"]) / panel["hpi_ratio"]
    panel["refi_incentive"] = panel["rate_lag"] - panel["mortgage_rate"]
    in_money = (panel["refi_incentive"] > config.BURNOUT_THRESHOLD).astype("int16")
    panel["burnout"] = in_money.groupby(panel["loan_id"], sort=False).cumsum() - in_money
    panel["vintage"] = year

    panel = panel[["loan_id", "vintage", "period", "status", "age", "upb_lag",
                   "rate_lag", "dq_lag", "forbearance_lag", "modified", "cur_ltv",
                   "hpi_ratio",
                   "hpi_yoy", "unemp", "unemp_chg_12m", "mortgage_rate",
                   "refi_incentive", "burnout"]].reset_index(drop=True)

    # Balance going into the event month, for exposure at default.
    ev = panel.loc[panel["status"] > 0, ["loan_id", "upb_lag"]].rename(columns={"upb_lag": "upb_at_event"})
    loans = loans.merge(ev, on="loan_id", how="left")
    return loans.drop(columns=["macro_state"]), panel


def summarise(year, loans, panel):
    n = len(loans)
    return {
        "vintage": year, "loans": n, "loan_months": len(panel),
        "defaulted_%": round(100 * (loans["event"] == 2).mean(), 2),
        "prepaid_%": round(100 * (loans["event"] == 1).mean(), 2),
        "still_active_or_other_%": round(100 * (loans["event"] == 0).mean(), 2),
        "with_actual_loss": int(loans["actual_loss"].notna().sum()),
        "missing_cur_ltv_%": round(100 * panel["cur_ltv"].isna().mean(), 2),
    }


def main(argv):
    vintages = [int(a) for a in argv] or config.VINTAGES
    macro_state = pd.read_parquet(config.PROCESSED / "macro_state.parquet")
    macro_national = pd.read_parquet(config.PROCESSED / "macro_national.parquet")
    for sub in ("loans", "panel"):
        (config.PROCESSED / sub).mkdir(parents=True, exist_ok=True)
    rows = []
    for year in vintages:
        loans, panel = build_vintage(year, config.RAW_FREDDIE, macro_state, macro_national)
        loans.to_parquet(config.PROCESSED / "loans" / f"{year}.parquet", index=False)
        panel.to_parquet(config.PROCESSED / "panel" / f"{year}.parquet", index=False)
        rows.append(summarise(year, loans, panel))
        print(rows[-1], flush=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(config.PROCESSED / "panel_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
