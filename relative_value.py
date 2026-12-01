import os
import numpy as np
import pandas as pd

# Stage 4: compares each tranche's modeled risk with the spread it priced at, turns the gap into a
# relative value signal, and tests that signal against simple strategies.
#   modeled spread = expected write-down per year of notional outstanding (bp), averaged over scenarios
#   relative value = market spread at issuance - modeled spread
#   our strategy   = within each class (M-1, M-2, B-1, B-2), buy the half of the tranches with the highest RV
# Benchmarks: buy every tranche equally, buy the half with the highest spread in each class (naive carry),
# and buy each class on its own. Every portfolio holds its tranches in equal amounts.

scenario_weights = {"baseline": 0.70, "adverse": 0.20, "severe": 0.10}
# we do not know which loss severity post-crisis loans would show in a downturn, so both get equal weight
severity_weights = {"post-crisis LGD": 0.5, "crisis LGD": 0.5}
classes = ["M-1", "M-2", "B-1", "B-2"]


def tradable(deal_table):
    # classes Freddie Mac kept entirely (no amount sold) cannot be bought
    t = deal_table[deal_table["class"].isin(classes) & deal_table["issued"].notna() & deal_table["spread_bps"].notna()]
    return t[["deal", "class", "spread_bps", "rating", "attach", "detach", "issued"]].reset_index(drop=True)


def weighted_loss(losses, scen_w, sev_w):
    d = losses[losses["scenario"].isin(scen_w) & losses["lgd_case"].isin(sev_w)].copy()
    d["w"] = d["scenario"].map(scen_w) * d["lgd_case"].map(sev_w)
    d["w_loss"] = d["w"] * d["loss_pct_to_call"] / 100
    d["w_years"] = d["w"] * d["life_years_to_call"]
    g = d.groupby(["deal", "class"])[["w_loss", "w_years", "w"]].sum()
    out = pd.DataFrame({"expected_loss_pct": 100 * g["w_loss"] / g["w"],
                        "expected_life_years": g["w_years"] / g["w"]})
    # expected write-down per year of notional outstanding
    out["modeled_spread_bps"] = 10000 * (out["expected_loss_pct"] / 100) / out["expected_life_years"]
    return out


def modeled_spread(losses, scen_w=scenario_weights, sev_w=severity_weights):
    out = weighted_loss(losses, scen_w, sev_w)
    # the same number under each severity alone, to show how much that assumption matters
    for case in sev_w:
        out["modeled_spread_bps_" + case.split()[0]] = weighted_loss(losses, scen_w, {case: 1.0})["modeled_spread_bps"]
    return out.reset_index()


def signal(table):
    t = table.copy()
    t["rv_bps"] = t["spread_bps"] - t["modeled_spread_bps"]
    t["rv_rank_in_class"] = t.groupby("class")["rv_bps"].rank(ascending=False)
    t["spread_rank_in_class"] = t.groupby("class")["spread_bps"].rank(ascending=False)
    n = t.groupby("class")["deal"].transform("count")
    t["rv_pick"] = t["rv_rank_in_class"] <= n / 2
    t["carry_pick"] = t["spread_rank_in_class"] <= n / 2
    return t


def portfolios(t):
    p = {"RV strategy (ours)": t["rv_pick"], "Highest spread (naive carry)": t["carry_pick"],
         "Buy everything": pd.Series(True, index=t.index)}
    for c in classes:
        p["All " + c] = t["class"] == c
    return p


# excess return over the floating benchmark rate, per year, for equal amounts in each tranche:
# (spread income over each tranche's life - write-downs) / total years of notional held
def portfolio_returns(t, loss_pct_col, life_col, label):
    rows = []
    for name, held in portfolios(t).items():
        h = t[held]
        income = (h["spread_bps"] / 10000 * h[life_col]).sum()
        written = (h[loss_pct_col] / 100).sum()
        years = h[life_col].sum()
        # every figure is per year of notional held, so tranches outstanding longer count for more
        rows.append({"portfolio": name, "tranches": len(h), "spread_earned_bps": 10000 * income / years,
                     "loss_bps_per_year": 10000 * written / years, "excess_return_bps": 10000 * (income - written) / years,
                     "avg_tranche_loss_pct": h[loss_pct_col].mean(), "tranches_losing_over_half": int((h[loss_pct_col] > 50).sum())})
    out = pd.DataFrame(rows)
    out.insert(0, "case", label)
    return out


def stress_test(t, losses):
    rows = []
    for (scenario, case), d in losses.groupby(["scenario", "lgd_case"], sort=False):
        s = t.merge(d[["deal", "class", "loss_pct_to_call", "life_years_to_call"]], on=["deal", "class"])
        r = portfolio_returns(s, "loss_pct_to_call", "life_years_to_call", scenario)
        r.insert(1, "lgd_case", case)
        rows.append(r)
    return pd.concat(rows, ignore_index=True)


def plot_market_vs_model(t, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for c in classes:
        d = t[t["class"] == c]
        ax.scatter(d["modeled_spread_bps"], d["spread_bps"], label=c, s=40)
    top = max(t["spread_bps"].max(), t["modeled_spread_bps"].max()) * 1.05
    ax.plot([0, top], [0, top], color="grey", linestyle=":", linewidth=1)
    ax.text(top * 0.6, top * 0.55, "spread = modeled loss", color="grey", fontsize=8)
    ax.set_xlabel("Modeled spread: expected loss per year (bp)")
    ax.set_ylabel("Market spread at issuance (bp)")
    ax.set_title("Market spread vs modeled loss, 37 tradable STACR tranches")
    ax.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def plot_backtest(backtest, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    b = backtest.set_index("portfolio")
    order = ["RV strategy (ours)", "Highest spread (naive carry)", "Buy everything"]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.bar(order, b.loc[order, "spread_earned_bps"], label="Spread earned", color="#9ecae1")
    ax.bar(order, b.loc[order, "excess_return_bps"], label="Spread minus realized losses", color="#3182bd", width=0.5)
    for i, name in enumerate(order):
        ax.text(i, b.loc[name, "excess_return_bps"] + 8, str(int(round(b.loc[name, "excess_return_bps"]))), ha="center")
    ax.set_ylabel("bp per year of notional held")
    ax.set_title("Realized backtest: issuance to Nov 2026, 37 tranches")
    ax.set_ylim(0, b.loc[order, "spread_earned_bps"].max() * 1.3)
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def plot_stress(stress, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    shown = ["RV strategy (ours)", "Highest spread (naive carry)", "Buy everything"]
    scen = ["baseline", "hpi -10%", "hpi -20%", "unemployment +4", "adverse", "severe"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, case in zip(axes, ["post-crisis LGD", "crisis LGD"]):
        d = stress[stress["lgd_case"] == case]
        width = 0.8 / len(shown)
        for j, name in enumerate(shown):
            vals = d[d["portfolio"] == name].set_index("case").reindex(scen)["excess_return_bps"]
            ax.bar(np.arange(len(scen)) + j * width, vals.values, width, label=name)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(np.arange(len(scen)) + 0.4 - width / 2)
        ax.set_xticklabels(scen, rotation=20)
        ax.set_title("Excess return per year by scenario, " + case)
        ax.set_ylabel("bp per year (spread minus losses)")
    axes[0].legend()
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


if __name__ == "__main__":
    import sys
    folder = sys.argv[1]
    deal_table = pd.read_csv(os.path.join(folder, "deal_table.csv"))
    losses = pd.read_csv(os.path.join(folder, "tranche_losses.csv"))
    t = tradable(deal_table).merge(modeled_spread(losses), on=["deal", "class"])
    t = signal(t)

    # step 7: does the market price the modeled risk?
    plot_market_vs_model(t, os.path.join(folder, "rv_market_vs_model.png"))
    print("Market spread vs modeled spread by class (bp)")
    print(t.groupby("class")[["spread_bps", "modeled_spread_bps", "modeled_spread_bps_post-crisis",
                              "modeled_spread_bps_crisis", "rv_bps"]].mean().reindex(classes).round(0).to_string())
    print()
    print("Rank correlation of market spread with modeled spread, within class")
    print(t.groupby("class").apply(lambda d: d["spread_bps"].corr(d["modeled_spread_bps"], method="spearman"),
                                   include_groups=False).reindex(classes).round(2).to_string())

    # step 8: the signal and the realized backtest
    realized_path = os.path.join(folder, "realized_tranches.csv")
    if os.path.exists(realized_path):
        realized = pd.read_csv(realized_path)
        t = t.merge(realized[["deal", "class", "realized_loss_pct", "realized_life_years", "realized_loss_bps_per_year",
                              "realized_through"]], on=["deal", "class"], how="left")
        backtest = portfolio_returns(t[t["realized_loss_pct"].notna()], "realized_loss_pct", "realized_life_years",
                                     "realized to date")
        backtest.to_csv(os.path.join(folder, "rv_backtest.csv"), index=False)
        plot_backtest(backtest, os.path.join(folder, "rv_backtest.png"))
        print()
        print("Backtest: realized excess return per year, deals with realized data:",
              t["realized_loss_bps_per_year"].notna().sum(), "tranches")
        print(backtest.drop(columns="case").round(1).to_string(index=False))
    t.to_csv(os.path.join(folder, "rv_signal.csv"), index=False)
    print()
    print("Signal: tranches picked by our strategy and by naive carry")
    print(t[["deal", "class", "spread_bps", "modeled_spread_bps", "rv_bps", "rv_pick", "carry_pick"]]
          .sort_values(["class", "rv_bps"], ascending=[True, False]).round(0).to_string(index=False))

    # step 9: every portfolio under every scenario
    stress = stress_test(t, losses)
    stress.to_csv(os.path.join(folder, "rv_stress_test.csv"), index=False)
    plot_stress(stress, os.path.join(folder, "rv_stress_test.png"))
    show = stress[stress["portfolio"].isin(["RV strategy (ours)", "Highest spread (naive carry)", "Buy everything"])
                  & stress["case"].isin(["baseline", "adverse", "severe"])]
    print()
    print("Stress test: excess return per year (bp), spread minus scenario losses")
    print(show.pivot_table(index=["lgd_case", "case"], columns="portfolio", values="excess_return_bps").round(0).to_string())
