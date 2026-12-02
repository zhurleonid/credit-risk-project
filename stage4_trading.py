import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stage2_3_losses import CLEAN, RES, ends, stack, tranche_summary, waterfall

SCENARIO_WEIGHTS = {"baseline": 0.70, "adverse": 0.20, "severe": 0.10}
SEVERITY_WEIGHTS = {"post-crisis LGD": 0.5, "crisis LGD": 0.5}
CLASSES = ["M-1", "M-2", "B-1", "B-2"]
COLORS = ["#202A41", "#C9772B", "#6E86A5", "#6B8F71"]


def modeled_spread(losses, severity):
    d = losses[losses.scenario.isin(SCENARIO_WEIGHTS) & losses.lgd_case.isin(severity)]
    w = d.scenario.map(SCENARIO_WEIGHTS) * d.lgd_case.map(severity)
    g = pd.DataFrame({"loss": w * d.loss_pct, "years": w * d.life_years, "deal": d.deal, "class": d["class"]})
    g = g.groupby(["deal", "class"]).sum()
    return 100 * g.loss / g.years


def portfolios(t):
    p = {"RV strategy (ours)": t.rv_pick, "Highest spread (naive carry)": t.carry_pick, "Buy everything": t.spread_bps > 0}
    return {**p, **{"All " + c: t["class"] == c for c in CLASSES}}


def returns(t, loss_col, life_col, case):
    rows = []
    for name, held in portfolios(t).items():
        h = t[held]
        years = h[life_col].sum()
        income, written = (h.spread_bps / 10000 * h[life_col]).sum(), (h[loss_col] / 100).sum()
        rows.append({"case": case, "portfolio": name, "tranches": len(h), "spread_earned_bps": 10000 * income / years,
                     "loss_bps_per_year": 10000 * written / years, "excess_return_bps": 10000 * (income - written) / years})
    return pd.DataFrame(rows)


def bars(table, groups, title, path):
    shown = ["RV strategy (ours)", "Highest spread (naive carry)", "Buy everything"]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    width = 0.8 / len(shown)
    for j, name in enumerate(shown):
        vals = table[table.portfolio == name].set_index("case").reindex(groups).excess_return_bps
        ax.bar(np.arange(len(groups)) + j * width, vals, width, label=name, color=COLORS[j])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(np.arange(len(groups)) + width)
    ax.set_xticklabels(groups, rotation=15)
    ax.set(title=title, ylabel="bp per year (spread minus losses)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


if __name__ == "__main__":
    deals = pd.read_csv(f"{CLEAN}/deals.csv")
    losses = pd.read_csv(f"{RES}/tranche_losses.csv")
    realized = pd.read_parquet(f"{CLEAN}/realized.parquet")
    pools = pd.read_parquet(f"{CLEAN}/pools.parquet", columns=["deal", "deal_cutoff"]).drop_duplicates("deal")

    t = deals[deals["class"].isin(CLASSES) & deals.issued.notna() & deals.spread_bps.notna()].copy()
    t = t.join(modeled_spread(losses, SEVERITY_WEIGHTS).rename("modeled_spread_bps"), on=["deal", "class"])
    for case in SEVERITY_WEIGHTS:
        t = t.join(modeled_spread(losses, {case: 1.0}).rename("modeled_" + case.split()[0]), on=["deal", "class"])
    t["rv_bps"] = t.spread_bps - t.modeled_spread_bps
    half = t.groupby("class").deal.transform("count") / 2
    t["rv_pick"] = t.groupby("class").rv_bps.rank(ascending=False) <= half
    t["carry_pick"] = t.groupby("class").spread_bps.rank(ascending=False) <= half

    real = []
    for deal, path in realized.groupby("deal"):
        cutoff = pools.set_index("deal").deal_cutoff[deal]
        min_ce, call = ends(deals, deal, cutoff)
        real.append(tranche_summary(waterfall(path, stack(deals, deal), min_ce), call).assign(deal=deal))
    real = pd.concat(real).rename(columns={"loss_pct": "realized_loss_pct", "life_years": "realized_life_years"})
    t = t.merge(real[["deal", "class", "realized_loss_pct", "realized_life_years"]], on=["deal", "class"])
    t.to_csv(f"{RES}/stage4_signal.csv", index=False)

    print("Market spread vs modeled spread, average by class (bp)")
    print(t.groupby("class")[["spread_bps", "modeled_spread_bps", "modeled_post-crisis", "modeled_crisis"]].mean().reindex(CLASSES).round(0).to_string())
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for c, color in zip(CLASSES, COLORS):
        d = t[t["class"] == c]
        ax.scatter(d.modeled_spread_bps, d.spread_bps, label=c, s=40, color=color)
    top = t[["spread_bps", "modeled_spread_bps"]].max().max() * 1.05
    ax.plot([0, top], [0, top], color="grey", linestyle=":", linewidth=1)
    ax.set(xlabel="Modeled spread: expected loss per year (bp)", ylabel="Market spread at issuance (bp)",
           title=f"Market spread vs modeled loss, {len(t)} tradable STACR tranches")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{RES}/stage4_market_vs_model.png", dpi=120)
    plt.close()

    backtest = returns(t, "realized_loss_pct", "realized_life_years", "realized to Nov 2026")
    backtest.to_csv(f"{RES}/stage4_backtest.csv", index=False)
    print()
    print("Realized backtest, bp per year of notional held")
    print(backtest.drop(columns="case").round(1).to_string(index=False))

    stress = []
    for (scenario, case), d in losses.groupby(["scenario", "lgd_case"], sort=False):
        s = t.merge(d[["deal", "class", "loss_pct", "life_years"]], on=["deal", "class"])
        stress.append(returns(s, "loss_pct", "life_years", scenario).assign(lgd_case=case))
    stress = pd.concat(stress, ignore_index=True)
    stress.to_csv(f"{RES}/stage4_stress.csv", index=False)
    shown = ["baseline", "hpi -10%", "hpi -20%", "unemployment +4", "adverse", "severe"]
    for case in SEVERITY_WEIGHTS:
        bars(stress[stress.lgd_case == case], shown, f"Excess return by scenario, {case}",
             f"{RES}/stage4_stress_{case.split()[0]}.png")
    bars(backtest.assign(case="realized"), ["realized"], "Realized backtest, issuance to Nov 2026", f"{RES}/stage4_backtest.png")
    view = stress[stress.portfolio.isin(["RV strategy (ours)", "Highest spread (naive carry)", "Buy everything"]) & stress.case.isin(["baseline", "adverse", "severe"])]
    print()
    print("Stress test, excess return bp per year")
    print(view.pivot_table(index=["lgd_case", "case"], columns="portfolio", values="excess_return_bps").round(0).to_string())
