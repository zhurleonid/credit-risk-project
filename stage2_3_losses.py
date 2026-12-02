import os
import pickle
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
CLEAN, RES = f"{DATA}/clean", "results"
HORIZON = 150
CRISIS = ["2005", "2006", "2007", "2008"]
POST = ["2012", "2013", "2014", "2015", "2016", "2017"]
FORBEARANCE = ("2020-03-01", "2022-01-01")
SCENARIOS = {"baseline": {}, "hpi -10%": {"hpi": -0.10}, "hpi -20%": {"hpi": -0.20},
             "unemployment +2": {"unemp": 2.0}, "unemployment +4": {"unemp": 4.0},
             "rates +100bp": {"rates": 1.0}, "rates +200bp": {"rates": 2.0},
             "rates -100bp": {"rates": -1.0}, "rates -200bp": {"rates": -2.0},
             "adverse": {"hpi": -0.10, "unemp": 2.0}, "severe": {"hpi": -0.20, "unemp": 4.0, "rates": -1.0}}
SEVERITY = {"post-crisis LGD": "loss", "crisis LGD": "loss_crisis"}
plt.rcParams["axes.prop_cycle"] = plt.cycler(color=["#202A41", "#C9772B", "#6E86A5", "#6B8F71", "#8A6FA8", "#B5443A"])


def fit_lgd(events):
    normal = events[(events.period < FORBEARANCE[0]) | (events.period >= FORBEARANCE[1])]
    fits = {}
    for era, sources in [("post-crisis", POST), ("crisis", CRISIS)]:
        e = normal[normal.source.isin(sources)]
        fits[era] = np.polyfit(e.current_ltv.clip(0, 200), e.lgd.clip(0, 1.5), 1)
    return fits


def lgd(fit, ltv):
    return np.clip(np.polyval(fit, ltv), 0, 1)


def macro_path(spec, cutoff, macro, hpi, actual=False):
    months = pd.date_range(cutoff, periods=HORIZON + 1, freq="MS")
    pmms = macro.pmms.reindex(months).ffill().values
    unrate = macro.unrate.reindex(months).ffill().values
    h = hpi.reindex(months).ffill()
    if actual:
        return pmms, unrate, h
    m = np.arange(HORIZON + 1)
    shock = spec.get("hpi", 0.0)
    level = np.where(m <= 24, 1 + shock * np.maximum(m, 0) / 24, (1 + shock) * 1.03 ** ((m - 24) / 12)) if shock else 1.03 ** (np.maximum(m, 0) / 12)
    rise = spec.get("unemp", 0.0) * np.clip(np.where(m <= 24, np.maximum(m, 0) / 12, 1 - (m - 24) / 24), 0, 1)
    pmms = np.where(m > 0, np.maximum(pmms[0] + spec.get("rates", 0.0), 1.0), pmms)
    unrate = np.where(m > 0, unrate[0] + rise, unrate)
    h.iloc[1:] = np.outer(level[1:], h.iloc[0].values)
    return pmms, unrate, h


def prepare_pool(pool, macro, hpi):
    p = pool.copy()
    for c in ["fico", "orig_ltv", "orig_dti"]:
        p[c] = p[c].fillna(p[c].median())
    p["state"] = p.state.where(p.state.isin(hpi.columns), "US")
    p["orig_value"] = p.orig_upb / (p.orig_ltv / 100)
    p["hpi_orig"] = hpi.reindex(p.first_pay_date).values[np.arange(len(p)), hpi.columns.get_indexer(p.state)]
    p["remaining"] = (p.orig_term - p.loan_age).clip(lower=1)
    cutoff = p.deal_cutoff.iloc[0]
    rates = macro.pmms
    p["burnout"] = 0.0
    for start, idx in p.groupby("first_pay_date").groups.items():
        seen = rates[(rates.index >= start - pd.DateOffset(months=1)) & (rates.index < cutoff - pd.DateOffset(months=1))].values
        p.loc[idx, "burnout"] = (p.loc[idx, "current_rate"].values[:, None] - seen[None, :] > 0.5).sum(axis=1)
    return p.dropna(subset=["hpi_orig"]).reset_index(drop=True)


def project(p, path, model, fits, forbearance=False):
    pmms, unrate, h = path
    s = h.columns.get_indexer(p.state)
    bal, rem, burn = p.upb_at_issuance.values.astype(float), p.remaining.values.astype(float), p.burnout.values.astype(float)
    rate, alive = p.current_rate.values, np.ones(len(p))
    fixed = {c: p[c].values.astype(float) for c in ["fico", "orig_ltv", "orig_dti"]}
    fixed["cashout"] = (p.purpose == "C").values.astype(float)
    fixed["investor"] = (p.occupancy == "I").values.astype(float)
    fixed["single_borrower"] = (p.num_borrowers == 1).values.astype(float)
    rows = []
    for t in range(1, HORIZON + 1):
        age = p.loan_age.values + t
        ltv = np.clip(100 * bal / (p.orig_value.values * h.values[t - 1, s] / p.hpi_orig.values), 0, 200)
        inc = np.clip(rate - pmms[t - 1], -1, 5)
        f = {**fixed, "current_ltv": ltv, "incentive": inc, "incentive_pos": np.maximum(inc, 0), "burnout": burn,
             "unrate": np.full(len(p), unrate[t - 1]), "age_13_24": (age > 12) & (age <= 24),
             "age_25_36": (age > 24) & (age <= 36), "age_37_60": (age > 36) & (age <= 60),
             "age_61_120": (age > 60) & (age <= 120), "age_120p": age > 120}
        z = (np.column_stack([f[c] for c in model["features"]]).astype(float) - model["mean"]) / model["std"]
        e = np.exp(z @ model["coef"].T + model["intercept"])
        pr = e / e.sum(axis=1, keepdims=True)
        period = h.index[t]
        zero = forbearance and FORBEARANCE[0] <= str(period.date()) < FORBEARANCE[1]
        start = alive * bal
        defaulted = start * pr[:, 2]
        alive = alive * (1 - pr[:, 1] - pr[:, 2])
        r = rate / 1200
        new = np.where(rem <= 1, 0.0, np.maximum(bal * (1 + r) - bal * r / (1 - (1 + r) ** -rem), 0))
        rows.append({"month": t, "period": period, "start_balance": start.sum(), "prepaid": (start * pr[:, 1]).sum(),
                     "defaulted": defaulted.sum(), "loss": 0 if zero else (defaulted * lgd(fits["post-crisis"], ltv)).sum(),
                     "loss_crisis": 0 if zero else (defaulted * lgd(fits["crisis"], ltv)).sum(),
                     "scheduled": (alive * (bal - new)).sum(), "end_balance": (alive * new).sum()})
        bal, rem, burn = new, rem - 1, burn + (inc > 0.5)
    out = pd.DataFrame(rows)
    out["original_balance"] = p.upb_at_issuance.sum()
    return out


def stack(deals, deal):
    d = deals[deals.deal == deal].sort_values("attach")
    rows = [("B-3H", 0.0, d.attach.min())] if d.attach.min() > 0 else []
    rows += list(zip(d["class"], d.attach, d.detach)) + [("A-H", d.detach.max(), 1.0)]
    return pd.DataFrame(rows, columns=["class", "attach", "detach"])


def ends(deals, deal, cutoff):
    d = deals[deals.deal == deal].iloc[0]
    months = lambda date: (pd.Timestamp(date).year - cutoff.year) * 12 + pd.Timestamp(date).month - cutoff.month
    return d.min_ce, months(d.call_date)


def waterfall(path, classes, min_ce, loss_col="loss"):
    orig = path.original_balance.iloc[0]
    size = ((classes.detach - classes.attach) * orig).values
    bal, top = size.copy(), len(size) - 1
    d = pd.Series(path.defaulted.values)
    distressed = (d[::-1].rolling(4, min_periods=1).sum()[::-1].shift(-1).fillna(0) + d.rolling(12, min_periods=1).sum()).values
    sched = path.scheduled.values if "scheduled" in path else np.maximum(path.start_balance - path.end_balance - path.prepaid - path.defaulted, 0).values
    cum, rows = 0.0, []
    for i, (loss, prepaid, dflt, month) in enumerate(zip(path[loss_col], path.prepaid, path.defaulted, path.month)):
        pool = bal.sum()
        written = np.zeros(len(bal))
        for k in range(len(bal)):
            written[k] = min(loss - written.sum(), bal[k])
        bal -= written
        cum += loss
        senior = bal[top] / pool if pool > 0 else 1
        passed = ((1 - senior) >= min_ce and cum / orig <= min(0.001 * ((month - 1) // 12 + 1), 0.013)
                  and distressed[max(i - 5, 0):i + 1].mean() < 0.5 * ((1 - senior) * pool - loss))
        total = sched[i] + prepaid + max(dflt - loss, 0)
        to_senior = min(senior * sched[i] + max(dflt - loss, 0) + (senior * prepaid if passed else prepaid), total)
        paid = np.zeros(len(bal))
        for amount, order in [(to_senior, [top] + list(range(top - 1, -1, -1))), (total - to_senior, list(range(top - 1, -1, -1)) + [top])]:
            for k in order:
                x = min(amount, bal[k] - paid[k])
                paid[k] += x
                amount -= x
        bal -= paid
        rows += [{"month": month, "period": path.period.iloc[i], "class": c, "balance": bal[k], "principal": paid[k],
                  "writedown": written[k], "size": size[k], "pool_balance": bal.sum(), "tests_pass": passed}
                 for k, c in enumerate(classes["class"])]
    return pd.DataFrame(rows)


def tranche_summary(flows, call_month):
    factor = flows.groupby("month").pool_balance.first() / flows.groupby("month")["size"].sum()
    end = min([call_month, flows.month.max()] + list(factor[factor <= 0.10].index[:1]))
    f = flows[flows.month <= end]
    g = f.groupby("class", sort=False)
    years = (f.balance + f.principal + f.writedown).groupby(f["class"], sort=False).sum() / 12 / g["size"].first()
    out = pd.DataFrame({"loss_pct": 100 * g.writedown.sum() / g["size"].first(), "life_years": years})
    out["loss_bps_per_year"] = 100 * out.loss_pct / out.life_years.replace(0, np.nan)
    return out.reset_index()


def chart(panels, path, title=None):
    fig, axes = plt.subplots(1, len(panels), figsize=(5.4 * len(panels), 4.5))
    for ax, (name, lines, ylabel) in zip(np.atleast_1d(axes), panels):
        for label, x, y in lines:
            ax.plot(x, y, label=label)
        ax.set(title=name, ylabel=ylabel)
        ax.legend(fontsize=8)
    if title:
        fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def cumulative(path, col):
    return 100 * path[col].cumsum() / path.original_balance.iloc[0]


def cpr(path):
    return 100 * (1 - (1 - path.prepaid / path.start_balance) ** 12)


if __name__ == "__main__":
    os.makedirs(RES, exist_ok=True)
    macro, hpi = pd.read_parquet(f"{CLEAN}/macro.parquet"), pd.read_parquet(f"{CLEAN}/hpi.parquet")
    events, pools = pd.read_parquet(f"{CLEAN}/events.parquet"), pd.read_parquet(f"{CLEAN}/pools.parquet")
    realized, deals = pd.read_parquet(f"{CLEAN}/realized.parquet"), pd.read_csv(f"{CLEAN}/deals.csv")
    model = pickle.load(open(f"{RES}/hazard.pkl", "rb"))

    fits = fit_lgd(events)
    events["era"] = np.select([events.source.isin(CRISIS), events.source.isin(POST)], ["crisis", "post-crisis"], "2018-DNA1")
    events["covid"] = np.where((events.period >= FORBEARANCE[0]) & (events.period < FORBEARANCE[1]), "forbearance", "normal")
    events["model"] = np.where(events.covid == "forbearance", 0, lgd(fits["post-crisis"], events.current_ltv))
    events.loc[events.era == "crisis", "model"] = lgd(fits["crisis"], events.current_ltv[events.era == "crisis"])
    lgd_table = events.groupby(["era", "covid"]).agg(events=("lgd", "size"), actual=("lgd", "mean"), model=("model", "mean"))
    lgd_table.round(3).to_csv(f"{RES}/stage2_lgd.csv")
    print("LGD at the 180-day default point (slope per LTV point, intercept):", {k: np.round(v, 4).tolist() for k, v in fits.items()})
    print(lgd_table.round(3).to_string())

    paths, summaries, flows_dna1 = [], [], {}
    for deal in pools.deal.unique():
        p = prepare_pool(pools[pools.deal == deal], macro, hpi)
        cutoff = p.deal_cutoff.iloc[0]
        min_ce, call = ends(deals, deal, cutoff)
        classes = stack(deals, deal)
        for name, spec in SCENARIOS.items():
            path = project(p, macro_path(spec, cutoff, macro, hpi), model, fits).assign(deal=deal, scenario=name)
            paths.append(path)
            for case, col in SEVERITY.items():
                flows = waterfall(path, classes, min_ce, col)
                summaries.append(tranche_summary(flows, call).assign(deal=deal, scenario=name, lgd_case=case))
                if deal == "2018-DNA1" and (name, case) in [("baseline", "post-crisis LGD"), ("severe", "crisis LGD")]:
                    flows_dna1[f"Projected: {name}, {case.split()[0]} severity"] = flows
        if deal == "2018-DNA1":
            model_path = project(p, macro_path({}, cutoff, macro, hpi, actual=True), model, fits, forbearance=True)
            real = realized[realized.deal == deal]
            real_flows = waterfall(real, classes, min_ce)
        print(deal, "projected")
    paths = pd.concat(paths, ignore_index=True)
    paths.to_csv(f"{RES}/pool_paths.csv", index=False)
    tranches = pd.concat(summaries, ignore_index=True)
    tranches.to_csv(f"{RES}/tranche_losses.csv", index=False)

    real = real[real.period <= model_path.period.max()]
    m = model_path[model_path.period <= real.period.max()]
    chart([("Pool factor", [("Actual", real.period, real.end_balance / real.original_balance), ("Model", m.period, m.end_balance / m.original_balance)], "share of original"),
           ("Prepayment rate", [("Actual", real.period, cpr(real)), ("Model", m.period, cpr(m))], "CPR %"),
           ("Cumulative loss", [("Actual", real.period, cumulative(real, "loss")), ("Model", m.period, cumulative(m, "loss"))], "% of pool")],
          f"{RES}/stage2_validation.png", "2018-DNA1 projected from issuance under the actual economy")
    print()
    print("2018-DNA1 cumulative loss to", real.period.max().date(), ": model %.4f%%, actual %.4f%%" % (cumulative(m, "loss").iloc[-1], cumulative(real, "loss").iloc[-1]))

    shown = ["baseline", "hpi -20%", "unemployment +4", "adverse", "severe"]
    d = paths[paths.deal == "2018-DNA1"]
    chart([(f"Cumulative pool loss, {case}", [(s, d[d.scenario == s].period, cumulative(d[d.scenario == s], col)) for s in shown], "% of original pool")
           for case, col in SEVERITY.items()], f"{RES}/stage2_scenarios.png")
    life = paths.groupby(["deal", "scenario"]).agg(post=("loss", "sum"), crisis=("loss_crisis", "sum"), orig=("original_balance", "first"))
    table = pd.concat({k: (100 * life[k] / life.orig).unstack()[list(SCENARIOS)] for k in ["post", "crisis"]}, names=["severity"])
    table.round(3).to_csv(f"{RES}/pool_losses.csv")
    print()
    print("Lifetime pool loss, % of original balance")
    print(table[["baseline", "adverse", "severe"]].round(3).to_string())

    panels = [("2018-DNA1 actual pool", real_flows)] + list(flows_dna1.items())
    chart([(name, [(c, f[f["class"] == c].period, f[f["class"] == c].balance / f[f["class"] == c]["size"]) for c in ["A-H", "M-1", "M-2", "B-1", "B-2"]], "remaining share of class")
           for name, f in panels], f"{RES}/stage3_balances.png")
    sold = tranches[tranches["class"].isin(["M-1", "M-2", "B-1", "B-2"]) & tranches.scenario.isin(["baseline", "adverse", "severe"])]
    view = sold.pivot_table(index=["deal", "class"], columns=["lgd_case", "scenario"], values="loss_pct")
    print()
    print("Tranche loss to call, % of tranche")
    print(view.round(1).to_string())
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, case in zip(axes, SEVERITY):
        x = sold[(sold.deal == "2018-DNA1") & (sold.lgd_case == case)].pivot_table(index="class", columns="scenario", values="loss_pct")
        x.reindex(["B-2", "B-1", "M-2", "M-1"])[["baseline", "adverse", "severe"]].plot.bar(ax=ax, rot=0)
        ax.set(title=f"2018-DNA1 tranche loss to call, {case}", ylabel="% of tranche", xlabel="")
    plt.tight_layout()
    plt.savefig(f"{RES}/stage3_tranche_losses.png", dpi=120)
    plt.close()
