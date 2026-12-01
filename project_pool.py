import glob
import os
import pickle
import numpy as np
import pandas as pd
import model_data
import hazard_model
import lgd_model
from stacr_loader import read_month

# Stage 2: projects a STACR reference pool forward from issuance, one month at a time.
# Each month every loan gets a prepay and a default probability from the stage 1 model, a loss given
# default from the LGD model, and amortizes on schedule. Results are expected values across the pool:
# with 100,000+ loans, loan-level randomness averages out, and the risk that matters is the macro path.
# Losses come out twice: with post-crisis loss severity (the base case) and with crisis-era severity
# (an upper bound), because post-crisis loans have never been through a house price fall.

horizon = 150
deals = ["2017-DNA1", "2017-DNA2", "2017-DNA3", "2018-DNA1", "2018-DNA2", "2018-DNA3",
         "2019-DNA1", "2019-DNA2", "2019-DNA3", "2019-DNA4"]

# hpi = house price change reached after 2 years, unemp = points added within 1 year, rates = shift in mortgage rates
scenarios = {
    "baseline": {},
    "hpi -10%": {"hpi": -0.10},
    "hpi -20%": {"hpi": -0.20},
    "unemployment +2": {"unemp": 2.0},
    "unemployment +4": {"unemp": 4.0},
    "rates +100bp": {"rates": 1.0},
    "rates +200bp": {"rates": 2.0},
    "rates -100bp": {"rates": -1.0},
    "rates -200bp": {"rates": -2.0},
    "adverse": {"hpi": -0.10, "unemp": 2.0},
    "severe": {"hpi": -0.20, "unemp": 4.0, "rates": -1.0},
}
baseline_hpa = 0.03


def first_file(folder, deal):
    prefix = deal[2:4] + deal[5:]
    files = sorted(glob.glob(os.path.join(folder, "issuance", prefix + "_*_lld.txt")))
    files += sorted(glob.glob(os.path.join(folder, "stacr", deal, prefix + "_*_lld.txt")))
    return sorted(files)[0]


def market(folder):
    pmms, unrate, hpi = model_data.read_market(folder)
    hpi_monthly = lgd_model.monthly_hpi(hpi)
    hpi_monthly["US"] = hpi_monthly.mean(axis=1)
    return pmms, unrate, hpi_monthly


# macro paths for months cutoff-13 to cutoff+horizon. "actual" uses what really happened (for validation)
def paths(spec, cutoff, history, actual=False):
    pmms, unrate, hpi_monthly = history
    months = pd.date_range(cutoff - pd.DateOffset(months=13), cutoff + pd.DateOffset(months=horizon), freq="MS")
    m = np.arange(len(months)) - 13
    p = pmms.reindex(months).ffill()
    u = unrate.reindex(months).ffill()
    h = hpi_monthly.reindex(months).ffill()
    forbearance = ((months >= lgd_model.forbearance_start) & (months < lgd_model.forbearance_end)).astype(int)
    if actual:
        return months, p.values, u.values, h, forbearance
    future = m > 0
    years = np.maximum(m, 0) / 12
    shock = spec.get("hpi", 0.0)
    if shock:
        level = np.where(m <= 24, 1 + shock * np.maximum(m, 0) / 24, (1 + shock) * (1 + baseline_hpa) ** ((m - 24) / 12))
    else:
        level = (1 + baseline_hpa) ** years
    rise = spec.get("unemp", 0.0) * np.clip(np.where(m <= 24, np.maximum(m, 0) / 12, 1 - (m - 24) / 24), 0, 1)
    p0, u0, h0 = p.iloc[13], u.iloc[13], h.iloc[13]
    p = np.where(future, np.maximum(p0 + spec.get("rates", 0.0), 1.0), p.values)
    u = np.where(future, u0 + rise, u.values)
    h = h.copy()
    h.iloc[14:] = np.outer(level[14:], h0.values)
    return months, p, u, h, np.zeros(len(months), dtype=int)


def load_pool(path, history):
    loans = read_month(path)
    cutoff = loans["period"].iloc[0]
    hpi_monthly = history[2]
    pool = pd.DataFrame({
        "balance": loans["upb_at_issuance"].astype(float),
        "rate": loans["current_rate"].astype(float),
        "remaining": pd.to_numeric(loans["months_to_maturity"], errors="coerce").astype(float),
        "age": loans["loan_age"].astype(float),
        "fico": loans["fico"].fillna(loans["fico"].median()),
        "orig_ltv": loans["orig_ltv"].fillna(loans["orig_ltv"].median()),
        "orig_dti": loans["orig_dti"].fillna(loans["orig_dti"].median()),
        "cashout": (loans["purpose"] == "C").astype(int),
        "investor": (loans["occupancy"] == "I").astype(int),
        "single_borrower": (loans["num_borrowers"] == 1).astype(int),
        "mi": (loans["mi_pct"].fillna(0) > 0).astype(int),
        "state": loans["state"].where(loans["state"].isin(hpi_monthly.columns), "US"),
    })
    pool["orig_value"] = loans["orig_upb"] / (pool["orig_ltv"] / 100)
    first_pay = pd.to_datetime(loans["first_pay_date"].astype(str), format="%Y%m")
    stacked = hpi_monthly.stack()
    pool["hpi_orig"] = stacked.reindex(list(zip(first_pay, pool["state"]))).values
    pool["judicial"] = pool["state"].isin(lgd_model.judicial_states).astype(int)
    # burnout at issuance: months since first payment when the loan was more than 0.5 points in the money
    pmms = history[0]
    pool["burnout"] = 0.0
    for start, idx in pool.groupby(first_pay).groups.items():
        rates_seen = pmms[(pmms.index >= start - pd.DateOffset(months=1)) & (pmms.index < cutoff - pd.DateOffset(months=1))].values
        pool.loc[idx, "burnout"] = (pool.loc[idx, "rate"].values[:, None] - rates_seen[None, :] > 0.5).sum(axis=1)
    return cutoff, pool.dropna(subset=["hpi_orig", "remaining"]).reset_index(drop=True)


def hazard_probs(fitted, x):
    z = (x - fitted["mean"].values) / fitted["std"].values
    logits = z @ fitted["model"].coef_.T + fitted["model"].intercept_
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


def lgd(fitted, liq_x, sev_x):
    liq = fitted["liq"]
    p_liq = 1 / (1 + np.exp(-(liq_x @ liq.coef_[0] + liq.intercept_[0])))
    severity = np.clip(sev_x @ fitted["sev"].coef_ + fitted["sev"].intercept_, 0, 1)
    return p_liq * severity


def project(pool, cutoff, macro, hazard, lgd_fit):
    months, pmms, unrate, hpi, forbearance = macro
    states = list(hpi.columns)
    s_idx = pool["state"].map({s: i for i, s in enumerate(states)}).values
    hpi_values = hpi.values
    n = len(pool)
    balance = pool["balance"].values.copy()
    rate = pool["rate"].values
    remaining = pool["remaining"].values.copy()
    burnout = pool["burnout"].values.copy()
    alive = np.ones(n)
    age0 = pool["age"].values
    static = {c: pool[c].values.astype(float) for c in ["fico", "orig_ltv", "orig_dti", "cashout", "investor", "single_borrower"]}
    original = balance.sum()
    rows = []
    for t in range(1, horizon + 1):
        k = 13 + t - 1   # last month's macro values
        age = age0 + t
        value = pool["orig_value"].values * hpi_values[k, s_idx] / pool["hpi_orig"].values
        current_ltv = np.clip(100 * balance / value, 0, 200)
        incentive = np.clip(rate - pmms[k], -1, 5)
        feats = {
            **static, "current_ltv": current_ltv, "incentive": incentive, "incentive_pos": np.maximum(incentive, 0),
            "burnout": burnout, "unrate": np.full(n, unrate[k]),
            "age_13_24": (age > 12) & (age <= 24), "age_25_36": (age > 24) & (age <= 36),
            "age_37_60": (age > 36) & (age <= 60), "age_61_120": (age > 60) & (age <= 120), "age_120p": age > 120,
        }
        x = np.column_stack([feats[f].astype(float) for f in hazard_model.features])
        p = hazard_probs(hazard, x)
        hpa = hpi_values[k, s_idx] / hpi_values[k - 12, s_idx] - 1
        log_upb = np.log(np.maximum(balance, 1000))
        liq_x = np.column_stack([current_ltv, hpa, pool["judicial"].values, np.full(n, forbearance[k]), log_upb, np.zeros(n)])
        sev_x = np.column_stack([current_ltv, hpa, pool["judicial"].values, pool["mi"].values, log_upb, np.zeros(n)])
        loss_rate = lgd(lgd_fit, liq_x, sev_x)
        # same loans, but liquidated and losing as often as crisis-era loans did (an upper bound on severity)
        liq_x[:, -1], sev_x[:, -1] = 1, 1
        loss_rate_crisis = lgd(lgd_fit, liq_x, sev_x)

        start = alive * balance
        prepaid = start * p[:, 1]
        defaulted = start * p[:, 2]
        alive = alive * (1 - p[:, 1] - p[:, 2])
        # scheduled amortization on what is still in the pool
        r = rate / 1200
        payment = np.where(r > 0, balance * r / (1 - (1 + r) ** -np.maximum(remaining, 1)), balance / np.maximum(remaining, 1))
        new_balance = np.where(remaining <= 1, 0.0, np.maximum(balance * (1 + r) - payment, 0))
        scheduled = alive * (balance - new_balance)
        balance, remaining = new_balance, remaining - 1
        burnout = burnout + (incentive > 0.5)
        rows.append({
            "month": t, "period": months[k + 1], "start_balance": start.sum(), "prepaid": prepaid.sum(),
            "defaulted": defaulted.sum(), "loss": (defaulted * loss_rate).sum(),
            "loss_crisis_lgd": (defaulted * loss_rate_crisis).sum(), "scheduled": scheduled.sum(),
            "end_balance": (alive * balance).sum(), "pmms": pmms[k], "unrate": unrate[k],
            "hpi_index": hpi_values[k, :-1].mean() / hpi_values[13, :-1].mean(),
        })
    out = pd.DataFrame(rows)
    out["original_balance"] = original
    return finish(out)


def finish(out):
    out["cpr"] = 100 * (1 - (1 - out["prepaid"] / out["start_balance"]) ** 12)
    out["cdr"] = 100 * (1 - (1 - out["defaulted"] / out["start_balance"]) ** 12)
    out["pool_factor"] = out["end_balance"] / out["original_balance"]
    for c in [c for c in ["prepaid", "defaulted", "loss", "loss_crisis_lgd"] if c in out]:
        out["cum_" + c + "_pct"] = 100 * out[c].cumsum() / out["original_balance"]
    return out


# what actually happened to a deal, measured the same way (default = first month 180+ days delinquent)
def actual(folder, deal, original):
    deal_folder = os.path.join(folder, "stacr", deal)
    panel = pd.read_parquet(os.path.join(deal_folder, "panel.parquet"),
                            columns=["period", "loan_id", "current_upb", "upb_at_removal", "prepay", "default", "dlq180"])
    panel = panel.sort_values(["loan_id", "period"]).reset_index(drop=True)
    panel["start"] = panel.groupby("loan_id")["current_upb"].shift(1)
    event = np.where((panel["default"] == 1) | (panel["dlq180"] == 1), 2, np.where(panel["prepay"] == 1, 1, 0))
    ended = pd.Series(event > 0)
    first = (ended.astype(int).groupby(panel["loan_id"]).cumsum() == 1) & ended
    panel["defaulted"] = np.where(first & (event == 2), panel["start"], 0)
    panel["prepaid"] = np.where(first & (event == 1), panel["start"], 0)
    out = panel.groupby("period").agg(prepaid=("prepaid", "sum"), defaulted=("defaulted", "sum"), end_balance=("current_upb", "sum"))
    losses = pd.read_parquet(os.path.join(deal_folder, "losses.parquet"))
    exit_month = panel[panel["default"] == 1].groupby("loan_id")["period"].min()
    losses["period"] = losses["loan_id"].map(exit_month)
    out["loss"] = losses.groupby("period")["loss"].sum().reindex(out.index).fillna(0)
    out = out.iloc[1:].reset_index()
    out["start_balance"] = out["end_balance"].shift(1).fillna(original) + 0
    out["original_balance"] = original
    return finish(out)


def run(folder, deal_list, scenario_names, history, hazard, lgd_fit):
    results = []
    for deal in deal_list:
        cutoff, pool = load_pool(first_file(folder, deal), history)
        for name in scenario_names:
            out = project(pool, cutoff, paths(scenarios[name], cutoff, history), hazard, lgd_fit)
            out.insert(0, "scenario", name)
            out.insert(0, "deal", deal)
            results.append(out)
        print("projected", deal, len(pool), "loans")
    return pd.concat(results, ignore_index=True)


def plot_scenarios(out, deal, tranches, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    shown = ["baseline", "hpi -20%", "unemployment +4", "adverse", "severe"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, (col, title) in zip(axes, [("cum_loss_pct", "post-crisis loss severity"), ("cum_loss_crisis_lgd_pct", "crisis loss severity")]):
        for name in shown:
            d = out[(out["deal"] == deal) & (out["scenario"] == name)]
            ax.plot(pd.to_datetime(d["period"]), d[col], label=name)
        # where each class starts taking losses (as a share of the original pool)
        for _, row in tranches[tranches["deal"] == deal].iterrows():
            if row["attach"] > 0:
                ax.axhline(100 * row["attach"], color="grey", linestyle=":", linewidth=1)
                ax.text(pd.to_datetime(d["period"]).iloc[0], 100 * row["attach"], " " + row["class"] + " attaches",
                        va="bottom", fontsize=8, color="grey")
        ax.set_title(deal + ": cumulative pool loss, " + title)
        ax.set_ylabel("% of original pool")
    axes[0].legend()
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def load_models(folder):
    with open(os.path.join(folder, "hazard_model.pkl"), "rb") as f:
        hazard = pickle.load(f)
    with open(os.path.join(folder, "lgd_model.pkl"), "rb") as f:
        lgd_fit = pickle.load(f)
    return hazard, lgd_fit


if __name__ == "__main__":
    import sys
    folder = sys.argv[1]
    history = market(folder)
    hazard, lgd_fit = load_models(folder)
    out = run(folder, deals, list(scenarios), history, hazard, lgd_fit)
    out.to_csv(os.path.join(folder, "pool_paths.csv"), index=False)
    final = out.groupby(["deal", "scenario"]).last()
    for col, label in [("cum_loss_pct", "post-crisis LGD"), ("cum_loss_crisis_lgd_pct", "crisis LGD")]:
        summary = final[col].unstack()[list(scenarios)]
        summary.to_csv(os.path.join(folder, "pool_loss_by_scenario_" + label.split()[0] + ".csv"))
        print()
        print("Cumulative pool loss over", horizon, "months, % of original balance,", label)
        print(summary.round(3).to_string())
    tranches = pd.read_csv(os.path.join(folder, "deal_table.csv"))
    plot_scenarios(out, "2018-DNA1", tranches, os.path.join(folder, "pool_scenarios_2018-DNA1.png"))
