"""Project reference-pool losses under macro scenarios and allocate them to tranches.

Run:  python -m crt.simulate

The pool is drawn from the Freddie Mac sample using the STACR 2019-DNA4
eligibility rules, as of the deal cut-off (September 2019). Each loan is
carried forward month by month: the hazard model gives its default and
prepayment probabilities given the macro path, and the pool figures are
probability-weighted sums. All loans share the macro path, which is what
makes their defaults move together. Loan-specific randomness is averaged
out, which is reasonable for a pool of tens of thousands of loans.

Outputs (results/):
  pool_summary.csv            pool composition at the cut-off
  backtest_realised.csv       model on the realised 2019-2026 path vs what happened
  scenario_pool.csv           defaults, prepayments, losses per deterministic scenario
  scenario_tranches.csv       tranche losses per deterministic scenario
  mc_paths.csv                one row per simulated path
  mc_macro_summary.csv        distribution of the simulated macro paths
  mc_pool_distribution.csv    percentiles of pool loss
  mc_tranches.csv             expected loss and impairment probability per tranche
"""
import numpy as np
import pandas as pd

from . import config, deal, features, model, scenarios, tranches

RESULTS = config.ROOT / "results"
START = 201909            # last known month; projection month 1 is October 2019
HORIZON = 120             # months, to the October 2029 early redemption date
N_PATHS = 2000
FIRST_PAYMENT_RANGE = (201901, 201905)   # loans securitised in Q1 2019


def build_pool(hist: scenarios.MacroHistory) -> pd.DataFrame:
    e = deal.ELIGIBILITY
    L = pd.read_parquet(config.PROCESSED / "loans")
    L = L[L["first_payment"].between(*FIRST_PAYMENT_RANGE)
          & L["orig_term"].between(e["orig_term_min"], e["orig_term_max"])
          & (L["ltv"] > e["ltv_gt"]) & (L["ltv"] <= e["ltv_le"])
          & (L["cltv"] <= e["cltv_le"]) & (L["mi_pct"] == e["mi_pct"])
          & (L["harp"] != "Y")]
    nxt = START + 1 if START % 100 < 12 else (START // 100 + 1) * 100 + 1
    P = pd.read_parquet(config.PROCESSED / "panel" / "2019.parquet")
    P2 = pd.read_parquet(config.PROCESSED / "panel" / "2018.parquet")
    P = pd.concat([P, P2])
    # Alive and never seriously delinquent going into the first projected month.
    row = P[(P["period"] == nxt) & (P["dq_lag"] == 0) & ~P["forbearance_lag"]]
    pool = L.merge(row[["loan_id", "age", "upb_lag", "rate_lag", "burnout"]], on="loan_id")
    pool = pool.rename(columns={"upb_lag": "bal0", "rate_lag": "rate", "age": "age0",
                                "burnout": "burnout0"})
    pool["state_idx"] = hist.state_index(pool["state"])
    hpi_start = hist.hpi[pool["state_idx"], hist.col(START)]
    pool["hpi_ratio0"] = hpi_start / pool["hpi_orig"]
    return pool.reset_index(drop=True)


class Projector:
    def __init__(self, pool, coef, sev_beta, loss_lag):
        self.pool = pool
        S = features.static_block(pool)
        self.base = coef[:, 0] + S @ coef[:, 1:1 + S.shape[1]].T      # (N, 2)
        self.coef_dyn = coef[:, 1 + S.shape[1]:]
        self.sev_beta, self.loss_lag = sev_beta, loss_lag
        self.bal0 = pool["bal0"].to_numpy(float)
        self.r = pool["rate"].to_numpy(float) / 1200
        n = np.maximum(pool["orig_term"].to_numpy(float) - pool["age0"].to_numpy(float) + 1, 1)
        self.pmt = self.bal0 * self.r / (1 - (1 + self.r) ** -n)
        self.total = self.bal0.sum()

    def run(self, paths, T):
        """Returns monthly pool flows as percent of the cut-off balance."""
        p = self.pool
        st = p["state_idx"].to_numpy()
        ltv, orig_upb = p["ltv"].to_numpy(float), p["orig_upb"].to_numpy(float)
        ratio0, rate = p["hpi_ratio0"].to_numpy(float), p["rate"].to_numpy(float)
        has_mi = (p["mi_pct"] > 0).to_numpy()
        bal, surv = self.bal0.copy(), np.ones(len(p))
        age, burn = p["age0"].to_numpy(float), p["burnout0"].to_numpy(float)
        out = np.zeros((T, 3))                       # default, prepay, loss
        for t in range(T):
            cur_ltv = ltv * (bal / orig_upb) / (ratio0 * paths["hpi_rel"][st, t])
            refi = rate - paths["rate"][t]
            dyn = features.dynamic_block(age, cur_ltv, refi, burn, paths["hpi_yoy"][st, t],
                                         paths["unemp"][st, t], paths["unemp_chg_12m"][st, t])
            e = np.exp(np.clip(self.base + dyn @ self.coef_dyn.T, -30, 30))
            prob = e / (1 + e.sum(axis=1, keepdims=True))
            exposed = surv * bal
            d = exposed * prob[:, 1]
            out[t] = (d.sum(), (exposed * prob[:, 0]).sum(),
                      (d * model.severity(cur_ltv, has_mi, paths["hpi_yoy"][st, t],
                                          self.sev_beta)).sum())
            surv *= 1 - prob.sum(axis=1)
            burn += refi > config.BURNOUT_THRESHOLD
            age += 1
            bal = np.maximum(bal * (1 + self.r) - self.pmt, 0)
        return 100 * out / self.total

    def summary(self, flows):
        """Cumulative figures at the horizon. Losses are recognised `loss_lag`
        months after default, so late defaults fall outside the horizon."""
        T = len(flows)
        return {
            "cum_default_%": flows[:, 0].sum(),
            "cum_prepay_%": flows[:, 1].sum(),
            "cum_loss_%": flows[:max(T - self.loss_lag, 0), 2].sum(),
            "cum_loss_no_lag_%": flows[:, 2].sum(),
        }


def pool_summary(pool):
    w = pool["bal0"]
    avg = lambda c: float(np.average(pool[c].fillna(pool[c].median()), weights=w))
    return pd.DataFrame([{
        "loans": len(pool), "balance_usd_m": w.sum() / 1e6, "avg_fico": avg("fico"),
        "avg_orig_ltv": avg("ltv"), "avg_dti": avg("dti"), "avg_rate": avg("rate"),
        "avg_age_months": avg("age0"),
        "purchase_%": 100 * float(np.average(pool["purpose"] == "P", weights=w)),
        "owner_occupied_%": 100 * float(np.average(pool["occupancy"] == "P", weights=w)),
        "top_state": pool.groupby("state")["bal0"].sum().idxmax(),
    }]).round(2)


def realised_outcome(pool, last_period):
    """What actually happened to the pool's loans after the cut-off."""
    total = pool["bal0"].sum()
    d = pool[(pool["event"] == 2) & (pool["event_period"] <= last_period)]
    pp = pool[(pool["event"] == 1) & (pool["event_period"] <= last_period)]
    lost = pool[pool["zb_code"].isin(config.ZB_CREDIT) & pool["actual_loss"].notna()]
    return {
        "cum_default_%": 100 * d["upb_at_event"].sum() / total,
        "cum_prepay_%": 100 * pp["upb_at_event"].sum() / total,
        "cum_loss_%": 100 * lost["actual_loss"].sum() / total,
    }


def main():
    RESULTS.mkdir(exist_ok=True)
    hist = scenarios.MacroHistory()
    pool = build_pool(hist)
    hz = np.load(config.ROOT / "models" / "hazard.npz")
    sv = np.load(config.ROOT / "models" / "severity.npz")
    proj = Projector(pool, hz["coef"], sv["beta"], int(sv["loss_lag_months"]))
    pool_summary(pool).to_csv(RESULTS / "pool_summary.csv", index=False)
    print(pool_summary(pool).T.to_string(header=False), flush=True)

    # 1. Backtest on the realised macro path.
    last = int(pool["last_period"].max())
    T_real = scenarios._idx(last) - scenarios._idx(START)
    flows = proj.run(scenarios.realised_paths(hist, START, T_real), T_real)
    bt = pd.DataFrame([{"source": "model on realised macro path", **proj.summary(flows)},
                       {"source": "actual", **realised_outcome(pool, last)}])
    bt.insert(1, "months", T_real)
    bt.round(3).to_csv(RESULTS / "backtest_realised.csv", index=False)
    print(bt.round(3).to_string(index=False), flush=True)

    # 2. Deterministic scenarios.
    rows = []
    for name, (G, dU, dR) in scenarios.deterministic(HORIZON).items():
        s = proj.summary(proj.run(scenarios.state_paths(hist, START, G, dU, dR), HORIZON))
        rows.append({"scenario": name, **s})
    sc = pd.DataFrame(rows)
    sc.round(3).to_csv(RESULTS / "scenario_pool.csv", index=False)
    tr = tranches.scenario_table(dict(zip(sc["scenario"], sc["cum_loss_%"])))
    tr.round(2).to_csv(RESULTS / "scenario_tranches.csv", index=False)
    print(sc.round(3).to_string(index=False))
    print(tr.round(2).to_string(index=False), flush=True)

    # 3. Simulated paths.
    G, dU, dR = scenarios.simulate_national(N_PATHS, HORIZON, START)
    rows = []
    for i in range(N_PATHS):
        s = proj.summary(proj.run(scenarios.state_paths(hist, START, G[i], dU[i], dR[i]), HORIZON))
        rows.append({"path": i, **s, "hpi_trough_%": 100 * (G[i].min() - 1),
                     "hpi_end_%": 100 * (G[i][-1] - 1), "unemp_peak_chg": dU[i].max(),
                     "rate_end_chg": dR[i][-1]})
    mc = pd.DataFrame(rows)
    c, us = hist.col(START), hist.states.index("US")
    u_path, r_path = hist.unemp[us, c] + dU, hist.rate[c] + dR
    pct = [1, 5, 50, 95, 99]
    macro = pd.DataFrame({
        "percentile": pct,
        "house_price_change_10y_%": np.percentile(100 * (G[:, -1] - 1), pct),
        "house_price_trough_%": np.percentile(100 * (G.min(axis=1) - 1), pct),
        "unemployment_peak_%": np.percentile(u_path.max(axis=1), pct),
        "unemployment_year10_%": np.percentile(u_path[:, -1], pct),
        "mortgage_rate_year10_%": np.percentile(r_path[:, -1], pct),
    }).round(2)
    macro.to_csv(RESULTS / "mc_macro_summary.csv", index=False)
    print(macro.to_string(index=False))
    print(f"paths touching the unemployment floor: {100 * (u_path.min(axis=1) < scenarios.UNEMP_FLOOR).mean():.1f}%, "
          f"rate floor: {100 * (r_path.min(axis=1) < scenarios.RATE_FLOOR).mean():.1f}%")
    mc.round(4).to_csv(RESULTS / "mc_paths.csv", index=False)
    q = [0.5, 0.75, 0.9, 0.95, 0.99, 0.999]
    dist = pd.DataFrame({"statistic": ["mean"] + [f"p{100 * x:g}" for x in q] + ["max"],
                         "pool_loss_%": [mc["cum_loss_%"].mean()]
                         + list(mc["cum_loss_%"].quantile(q)) + [mc["cum_loss_%"].max()]})
    dist.round(4).to_csv(RESULTS / "mc_pool_distribution.csv", index=False)
    mt = tranches.distribution_table(mc["cum_loss_%"])
    mt.round(3).to_csv(RESULTS / "mc_tranches.csv", index=False)
    print(dist.round(3).to_string(index=False))
    print(mt.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
