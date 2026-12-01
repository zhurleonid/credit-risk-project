import os
import numpy as np
import pandas as pd

# Stage 3: runs each deal's projected pool path (stage 2) through the STACR DNA waterfall.
# Rules follow the STACR 2017-DNA2 and 2018-DNA1 Global Agency Agreements:
#   losses write down classes from the bottom (B-2, B-1, M-2, M-1, then A-H)
#   the senior class A-H gets its share of scheduled principal plus all recovery principal, and its share
#   of prepayments only while three tests pass. If any test fails it gets all prepayments
#   subordinate principal pays sequentially from the top: M-1, M-2, B-1, B-2
#   Freddie Mac can call the notes once the pool is at 10% or after 10 years. Final maturity is 12.5 years
# Simplifications: M-2A and M-2B are treated as one M-2 class, the delinquency test uses a proxy for the
# distressed balance, and losses land at the 180-day default point, as in stage 2.

call_month = 119       # about 10 years after the cut-off date
maturity_month = 149   # 12.5 years
cleanup_factor = 0.10
min_ce_cushion = 0.005  # minimum credit enhancement test = original subordinate share + 0.5 points


def stack(tranches, deal):
    rows = tranches[tranches["deal"] == deal].sort_values("attach")
    out = []
    if rows["attach"].min() > 0:
        out.append({"class": "B-3H", "attach": 0.0, "detach": rows["attach"].min(), "spread_bps": np.nan})
    for _, r in rows.iterrows():
        out.append({"class": r["class"], "attach": r["attach"], "detach": r["detach"], "spread_bps": r["spread_bps"]})
    out.append({"class": "A-H", "attach": rows["detach"].max(), "detach": 1.0, "spread_bps": np.nan})
    return pd.DataFrame(out)


def cnl_limit(month):
    return min(0.001 * ((month - 1) // 12 + 1), 0.013)


# distressed balance proxy: loans that reach 180 days in the next 4 months are already 60+ days late,
# and loans that defaulted in the last 12 months are still in foreclosure or REO
def distressed_proxy(defaulted):
    d = pd.Series(defaulted)
    ahead = d[::-1].rolling(4, min_periods=1).sum()[::-1].shift(-1).fillna(0)
    behind = d.rolling(12, min_periods=1).sum()
    return (ahead + behind).values


def waterfall(path, classes, loss_col="loss", distressed=None):
    original = path["original_balance"].iloc[0]
    size = ((classes["detach"] - classes["attach"]) * original).values
    names = list(classes["class"])
    senior = len(names) - 1                      # A-H is the last row (bottom-up order)
    original_sub = 1 - size[senior] / original
    balance = size.copy()
    defaulted = path["defaulted"].values
    loss = path[loss_col].values
    prepaid = path["prepaid"].values
    if "scheduled" in path:
        scheduled = path["scheduled"].values
    else:
        scheduled = np.maximum(path["start_balance"].values - path["end_balance"].values - prepaid - defaulted, 0)
    recovery = np.maximum(defaulted - loss, 0)
    # a measured distressed balance can be passed in, otherwise the proxy from the default flow is used
    distressed = distressed_proxy(defaulted) if distressed is None else np.asarray(distressed)
    cum_loss = 0.0
    rows = []
    for i in range(len(path)):
        month = int(path["month"].iloc[i])
        pool = balance.sum()
        written = np.zeros(len(names))
        paid = np.zeros(len(names))
        # 1. losses, bottom up
        left = loss[i]
        for k in range(len(names)):
            hit = min(left, balance[k])
            balance[k] -= hit
            written[k] = hit
            left -= hit
        cum_loss += loss[i]
        # 2. tests
        senior_pct = balance[senior] / pool if pool > 0 else 1.0
        sub_pct = 1 - senior_pct
        start = max(i - 5, 0)
        dq_avg = distressed[start:i + 1].mean()
        pass_ce = sub_pct >= original_sub + min_ce_cushion
        pass_cnl = cum_loss / original <= cnl_limit(month)
        pass_dq = dq_avg < 0.5 * (sub_pct * pool - loss[i])
        tests_pass = pass_ce and pass_cnl and pass_dq
        # 3. principal
        total = scheduled[i] + prepaid[i] + recovery[i]
        to_senior = senior_pct * scheduled[i] + recovery[i] + (senior_pct * prepaid[i] if tests_pass else prepaid[i])
        to_senior = min(to_senior, total)
        to_sub = total - to_senior
        # senior reduction: A-H first, then down the stack from the top
        for k in [senior] + list(range(senior - 1, -1, -1)):
            amt = min(to_senior, balance[k])
            balance[k] -= amt
            paid[k] += amt
            to_senior -= amt
        # subordinate reduction: M-1 down to the bottom, then A-H
        for k in list(range(senior - 1, -1, -1)) + [senior]:
            amt = min(to_sub, balance[k])
            balance[k] -= amt
            paid[k] += amt
            to_sub -= amt
        for k, name in enumerate(names):
            rows.append({"month": month, "period": path["period"].iloc[i], "class": name, "balance": balance[k],
                         "principal": paid[k], "writedown": written[k], "size": size[k],
                         "pool_balance": balance.sum(), "tests_pass": tests_pass,
                         "fail_ce": not pass_ce, "fail_cnl": not pass_cnl, "fail_dq": not pass_dq})
    return pd.DataFrame(rows)


# loss, average life and loss per year for each class, ending at the call or at maturity
def tranche_summary(flows, original):
    factor = flows.groupby("month")["pool_balance"].first() / original
    hit_cleanup = factor[factor <= cleanup_factor]
    ends = {"call": min(call_month, hit_cleanup.index.min() if len(hit_cleanup) else call_month), "maturity": maturity_month}
    rows = []
    for cls, f in flows.groupby("class", sort=False):
        size = f["size"].iloc[0]
        r = {"class": cls}
        for label, end in ends.items():
            part = f[f["month"] <= end]
            # notional outstanding at the start of each month, in years
            start_balance = part["balance"] + part["principal"] + part["writedown"]
            years = start_balance.sum() / 12 / size if size > 0 else np.nan
            written = part["writedown"].sum()
            r["loss_pct_to_" + label] = 100 * written / size if size > 0 else np.nan
            r["life_years_to_" + label] = years
            r["loss_bps_per_year_to_" + label] = 10000 * written / size / years if years and years > 0 else np.nan
            r["end_month_" + label] = end
        r["months_tests_failed"] = int((~f["tests_pass"]).sum())
        rows.append(r)
    return pd.DataFrame(rows)


def run_all(paths, tranches):
    flows_all, summaries = [], []
    for (deal, scenario), path in paths.groupby(["deal", "scenario"], sort=False):
        classes = stack(tranches, deal)
        original = path["original_balance"].iloc[0]
        for loss_col, case in [("loss", "post-crisis LGD"), ("loss_crisis_lgd", "crisis LGD")]:
            flows = waterfall(path, classes, loss_col)
            s = tranche_summary(flows, original)
            s = classes.merge(s, on="class")
            s.insert(0, "lgd_case", case)
            s.insert(0, "scenario", scenario)
            s.insert(0, "deal", deal)
            summaries.append(s)
            flows.insert(0, "lgd_case", case)
            flows.insert(0, "scenario", scenario)
            flows.insert(0, "deal", deal)
            flows_all.append(flows)
    return pd.concat(flows_all, ignore_index=True), pd.concat(summaries, ignore_index=True)


def plot_deal(summary, deal, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    shown = ["baseline", "hpi -20%", "unemployment +4", "adverse", "severe"]
    classes = ["B-2", "B-1", "M-2", "M-1"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, case in zip(axes, ["post-crisis LGD", "crisis LGD"]):
        d = summary[(summary["deal"] == deal) & (summary["lgd_case"] == case)]
        width = 0.8 / len(shown)
        for j, name in enumerate(shown):
            vals = d[d["scenario"] == name].set_index("class").reindex(classes)["loss_pct_to_call"]
            ax.bar(np.arange(len(classes)) + j * width, vals.values, width, label=name)
        ax.set_xticks(np.arange(len(classes)) + 0.4 - width / 2)
        ax.set_xticklabels(classes)
        ax.set_title(deal + ": tranche loss to call, " + case)
        ax.set_ylabel("% of original tranche")
    axes[0].legend()
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


# remaining balance of each class over time, as a share of its original size
def plot_balances(panels, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.6), sharey=True)
    for ax, (title, flows) in zip(axes, panels):
        for cls in ["A-H", "M-1", "M-2", "B-1", "B-2"]:
            f = flows[flows["class"] == cls]
            ax.plot(pd.to_datetime(f["period"]), f["balance"] / f["size"], label=cls)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("Remaining balance, share of original")
    axes[0].legend()
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


if __name__ == "__main__":
    import sys
    folder = sys.argv[1]
    paths = pd.read_csv(os.path.join(folder, "pool_paths.csv"))
    tranches = pd.read_csv(os.path.join(folder, "deal_table.csv"))
    flows, summary = run_all(paths, tranches)
    flows.to_csv(os.path.join(folder, "tranche_paths.csv"), index=False)
    summary.to_csv(os.path.join(folder, "tranche_losses.csv"), index=False)
    plot_deal(summary, "2018-DNA1", os.path.join(folder, "tranche_losses_2018-DNA1.png"))

    # what actually happened to 2018-DNA1 so far, from the real pool (written by validate_pool.py)
    real = pd.read_csv(os.path.join(folder, "pool_validation_2018-DNA1.csv"))
    actual_path = pd.DataFrame({c: real[c + "_actual"] for c in ["prepaid", "defaulted", "loss", "start_balance",
                                                                   "end_balance", "original_balance"]})
    actual_path["month"] = real["month"]
    actual_path["period"] = real["period"]
    realized = waterfall(actual_path, stack(tranches, "2018-DNA1"))
    realized.to_csv(os.path.join(folder, "tranche_paths_2018-DNA1_actual.csv"), index=False)
    to_date = realized.groupby("class", sort=False).agg(size=("size", "first"), written=("writedown", "sum"),
                                                        balance_now=("balance", "last"))
    to_date["loss_pct"] = 100 * to_date["written"] / to_date["size"]
    to_date["factor_now"] = to_date["balance_now"] / to_date["size"]
    pick = lambda s, c: flows[(flows["deal"] == "2018-DNA1") & (flows["scenario"] == s) & (flows["lgd_case"] == c)]
    plot_balances([("2018-DNA1 actual pool, Mar 2018 to Oct 2026", realized),
                   ("Projected: baseline, post-crisis severity", pick("baseline", "post-crisis LGD")),
                   ("Projected: severe, crisis severity", pick("severe", "crisis LGD"))],
                  os.path.join(folder, "tranche_balances_2018-DNA1.png"))
    print("2018-DNA1 actual pool through", real["period"].iloc[-1][:7], "run through the waterfall")
    print(to_date[["loss_pct", "factor_now"]].round(3).to_string())

    sold = summary[summary["class"].isin(["M-1", "M-2", "B-1", "B-2"])]
    for case in ["post-crisis LGD", "crisis LGD"]:
        table = sold[(sold["lgd_case"] == case) & sold["scenario"].isin(["baseline", "adverse", "severe"])]
        table = table.pivot_table(index=["deal", "class"], columns="scenario", values="loss_pct_to_call")
        print()
        print("Tranche loss to call, % of original tranche,", case)
        print(table[["baseline", "adverse", "severe"]].round(2).to_string())
