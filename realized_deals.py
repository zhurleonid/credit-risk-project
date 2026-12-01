import glob
import os
import numpy as np
import pandas as pd
import project_pool
import tranche_waterfall as tw
from stacr_loader import read_month, default_codes

# Rebuilds what actually happened to each deal's reference pool from a single file: the latest monthly loan
# file, which still lists every loan that ever left the pool with its exit month, balance and loss.
# Each loan amortizes on its schedule from the cut-off date until its exit month, then leaves as a prepayment
# or, for default exit codes, as a liquidation with its actual loss. The monthly pool path goes through the
# same waterfall as stage 3 to give each tranche's realized write-down and years outstanding so far.


def latest_file(folder, deal):
    prefix = deal[2:4] + deal[5:]
    files = glob.glob(os.path.join(folder, "latest", prefix + "_*_lld.txt"))
    files += glob.glob(os.path.join(folder, "stacr", deal, prefix + "_*_lld.txt"))
    return sorted(files, key=os.path.basename)[-1] if files else None


def months_between(later, earlier):
    return (later.dt.year - earlier.year) * 12 + (later.dt.month - earlier.month)


def realized_pool(first_path, last_path):
    cutoff = read_month(first_path)["period"].iloc[0]
    loans = read_month(last_path)
    through = loans["period"].iloc[0]
    horizon = months_between(pd.Series([through]), cutoff).iloc[0]
    b0 = loans["upb_at_issuance"].astype(float).values
    r = loans["orig_rate"].astype(float).values / 1200
    first_pay = pd.to_datetime(loans["first_pay_date"].astype(str), format="%Y%m")
    age0 = ((cutoff.year - first_pay.dt.year) * 12 + (cutoff.month - first_pay.dt.month) + 1).values
    n0 = np.maximum(loans["orig_term"].astype(float).values - age0, 1)
    exit_date = pd.to_datetime(loans["zero_balance_date"], format="%Y%m", errors="coerce")
    exited = exit_date.notna().values
    exit_month = np.where(exited, np.clip(months_between(exit_date, cutoff).fillna(0).values, 1, None), horizon + 1)
    code = loans["zero_balance_code"].astype(str).values
    is_default = np.isin(code, default_codes)
    costs = loans[["upb_at_removal", "dlq_accrued_interest", "taxes_insurance", "legal_costs",
                   "maintenance_costs", "misc_expenses"]].fillna(0).sum(axis=1).values
    credits = loans[["net_sales_proceeds", "mi_credit", "misc_credits"]].fillna(0).sum(axis=1).values
    loss = np.where(is_default, costs - credits, 0.0)

    growth = (1 + r)[:, None] ** np.arange(horizon + 1)[None, :]
    total = (1 + r) ** n0
    sched = np.where(r[:, None] > 0, b0[:, None] * (total[:, None] - growth) / (total[:, None] - 1),
                     b0[:, None] * (1 - np.arange(horizon + 1)[None, :] / n0[:, None]))
    sched = np.maximum(sched, 0)
    rows = []
    for t in range(1, horizon + 1):
        alive_start = exit_month >= t
        leaving = exit_month == t
        staying = exit_month > t
        start = sched[alive_start, t - 1].sum()
        out = sched[leaving, t - 1]
        rows.append({
            "month": t, "period": cutoff + pd.DateOffset(months=t), "start_balance": start,
            "prepaid": out[~is_default[leaving]].sum(), "defaulted": out[is_default[leaving]].sum(),
            "loss": loss[leaving].sum(), "scheduled": (sched[staying, t - 1] - sched[staying, t]).sum(),
            "end_balance": sched[staying, t].sum(),
        })
    path = pd.DataFrame(rows)
    path["original_balance"] = b0.sum()
    actual_now = loans.loc[~exited, "current_upb"].sum()
    return path, through, actual_now


# share of the pool 60+ days delinquent each month, measured on 2018-DNA1 (the deal we have every month for).
# The latest file alone cannot show past delinquencies, so this rate stands in for every deal. It matters for
# the delinquency test, which failed during COVID and stopped principal reaching the M classes.
def delinquency_rate(folder, deal="2018-DNA1"):
    panel = pd.read_parquet(os.path.join(folder, "stacr", deal, "panel.parquet"),
                            columns=["period", "dlq_status", "current_upb"])
    dlq = pd.to_numeric(panel["dlq_status"].astype(str).replace("RA", "99"), errors="coerce")
    panel["late_upb"] = np.where(dlq >= 2, panel["current_upb"], 0)
    g = panel.groupby("period")[["late_upb", "current_upb"]].sum()
    return g["late_upb"] / g["current_upb"]


def realized_tranches(folder, deal, tranches, dq_rate):
    first, last = project_pool.first_file(folder, deal), latest_file(folder, deal)
    if last is None:
        return None, None
    path, through, actual_now = realized_pool(first, last)
    rate = dq_rate.reindex(path["period"]).ffill().bfill().fillna(0).values
    flows = tw.waterfall(path, tw.stack(tranches, deal), distressed=rate * path["start_balance"].values)
    # notes stop at the call if the pool has already reached it
    original = path["original_balance"].iloc[0]
    factor = flows.groupby("month")["pool_balance"].first() / original
    hit = factor[factor <= tw.cleanup_factor]
    end = min([tw.call_month, path["month"].max()] + ([hit.index.min()] if len(hit) else []))
    f = flows[flows["month"] <= end]
    rows = []
    for cls, g in f.groupby("class", sort=False):
        size = g["size"].iloc[0]
        years = (g["balance"] + g["principal"] + g["writedown"]).sum() / 12 / size
        written = g["writedown"].sum() / size
        rows.append({"deal": deal, "class": cls, "realized_loss_pct": 100 * written, "realized_life_years": years,
                     "realized_loss_bps_per_year": 10000 * written / years if years > 0 else np.nan,
                     "factor_now": g["balance"].iloc[-1] / size, "realized_through": through.strftime("%Y-%m")})
    check = {"deal": deal, "through": through.strftime("%Y-%m"), "rebuilt_pool_now": path["end_balance"].iloc[-1],
             "actual_pool_now": actual_now, "cum_loss_pct": 100 * path["loss"].sum() / original}
    return pd.DataFrame(rows), check


if __name__ == "__main__":
    import sys
    folder = sys.argv[1]
    tranches = pd.read_csv(os.path.join(folder, "deal_table.csv"))
    results, checks = [], []
    dq_rate = delinquency_rate(folder)
    for deal in project_pool.deals:
        r, check = realized_tranches(folder, deal, tranches, dq_rate)
        if r is None:
            print("no latest file for", deal, "(put it in data/latest/)")
            continue
        results.append(r)
        checks.append(check)
    out = pd.concat(results, ignore_index=True)
    out.to_csv(os.path.join(folder, "realized_tranches.csv"), index=False)
    checks = pd.DataFrame(checks)
    checks["rebuilt_vs_actual_balance"] = checks["rebuilt_pool_now"] / checks["actual_pool_now"]
    print("Rebuilt pool balance vs the latest file (1.00 = exact), and realized cumulative loss")
    print(checks.round(3).to_string(index=False))
    print()
    print(out[out["class"].isin(tw.stack(tranches, project_pool.deals[0])["class"].tolist() + ["B-3H"])]
          .pivot_table(index="deal", columns="class", values="realized_loss_pct").round(2).to_string())
