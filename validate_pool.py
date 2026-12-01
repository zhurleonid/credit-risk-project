import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import project_pool

# Projects 2018-DNA1 from its February 2018 issuance file under the macro path that actually happened
# (mortgage rates, unemployment, state house prices, COVID forbearance) and compares with the real pool.

if __name__ == "__main__":
    import sys
    folder = sys.argv[1]
    deal = sys.argv[2] if len(sys.argv) > 2 else "2018-DNA1"
    history = project_pool.market(folder)
    hazard, lgd_fit = project_pool.load_models(folder)
    cutoff, pool = project_pool.load_pool(project_pool.first_file(folder, deal), history)
    model = project_pool.project(pool, cutoff, project_pool.paths({}, cutoff, history, actual=True), hazard, lgd_fit)
    real = project_pool.actual(folder, deal, pool["balance"].sum())
    both = model.set_index("period").join(real.set_index("period"), rsuffix="_actual", how="inner")
    both.to_csv(os.path.join(folder, "pool_validation_" + deal + ".csv"))

    panels = [("pool_factor", "Pool factor"), ("cpr", "Prepayment rate (CPR, %)"),
              ("cum_defaulted_pct", "Cumulative 180+ day defaults (% of pool)"), ("cum_loss_pct", "Cumulative loss (% of pool)")]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, (col, title) in zip(axes.flat, panels):
        ax.plot(both.index, both[col + "_actual"], label="Actual")
        ax.plot(both.index, both[col], label="Model")
        ax.set_title(title)
        ax.legend()
    fig.suptitle(deal + ": projected from issuance under the actual macro path")
    plt.tight_layout()
    plt.savefig(os.path.join(folder, "pool_validation_" + deal + ".png"), dpi=120)
    plt.close()

    checkpoints = [d for d in ["2019-02-01", "2020-02-01", "2021-02-01", "2022-02-01", "2024-02-01"] if d in both.index.strftime("%Y-%m-%d")]
    checkpoints.append(both.index[-1].strftime("%Y-%m-%d"))
    table = pd.DataFrame({
        "factor model": both.loc[checkpoints, "pool_factor"],
        "factor actual": both.loc[checkpoints, "pool_factor_actual"],
        "defaults model %": both.loc[checkpoints, "cum_defaulted_pct"],
        "defaults actual %": both.loc[checkpoints, "cum_defaulted_pct_actual"],
        "loss model %": both.loc[checkpoints, "cum_loss_pct"],
        "loss actual %": both.loc[checkpoints, "cum_loss_pct_actual"],
    })
    print(table.round(4).to_string())
