"""Charts for the write-up, drawn from the tables in results/.

Run:  python -m crt.visualize

Writes PNG files to figures/. Every chart has its numbers in a results/ CSV,
named in the docstring of the function that draws it.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from . import config
from .deal import TRANCHES

RESULTS = config.ROOT / "results"
FIGURES = config.ROOT / "figures"

# Palette and chart chrome (light surface).
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
BLUE_RAMP = ["#f0efec", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "xtick.major.size": 0, "ytick.major.size": 0,
})

SOLD = [t for t in TRANCHES if t.sold]          # B-2, B-1, M-2, M-1
SCENARIO_LABELS = {
    "baseline": "Baseline (house prices +3% a year)",
    "hpi_-10%": "House prices −10%",
    "hpi_-20%": "House prices −20%",
    "unemp_+2pt": "Unemployment +2 points",
    "unemp_+4pt": "Unemployment +4 points",
    "rates_-200bp": "Rates −200 bps",
    "rates_-100bp": "Rates −100 bps",
    "rates_+100bp": "Rates +100 bps",
    "rates_+200bp": "Rates +200 bps",
    "severe_hpi-20%_unemp+4pt": "House prices −20% and unemployment +4",
}


def _titles(fig, title, subtitle, top=0.97):
    fig.text(0.02, top, title, fontsize=13, fontweight="bold", color=INK, va="top")
    fig.text(0.02, top - 0.06, subtitle, fontsize=10, color=INK2, va="top")


def _save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / name, dpi=200)
    plt.close(fig)


def _tranche_lines(ax, xmax, y_text):
    """Hairlines where each sold tranche starts taking losses."""
    for t in SOLD:
        if t.attach <= xmax:
            ax.axvline(t.attach, color=AXIS, linewidth=1, zorder=1)
            ax.text(t.attach, y_text, f" {t.name} starts", color=INK2, fontsize=8.5,
                    ha="left", va="bottom", transform=ax.get_xaxis_transform())


def _calibration_chart(table, xcol, xlabel, title, subtitle, filename):
    d = pd.read_csv(RESULTS / table)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    panels = [("default", "Annual default rate, %"), ("prepay", "Annual prepayment rate, %")]
    for ax, (k, label) in zip(axes, panels):
        actual, pred = d[f"actual_{k}_annual_%"], d[f"pred_{k}_annual_%"]
        split = d.loc[d["scored"] == "out-of-sample", xcol].min() - 0.5
        ax.axvspan(split, d[xcol].max() + 0.6, color=GRID, alpha=0.45, linewidth=0)
        ax.text(split + 0.15, 0.97, "not used in fitting", transform=ax.get_xaxis_transform(),
                fontsize=8.5, color=INK2, va="top")
        for y, color, name in ((actual, BLUE, "Actual"), (pred, ORANGE, "Model")):
            ax.plot(d[xcol], y, color=color, linewidth=2, marker="o", markersize=7,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, label=name,
                    solid_capstyle="round")
        ax.set_ylim(0, max(actual.max(), pred.max()) * 1.18)
        ax.set_xlim(d[xcol].min() - 0.6, d[xcol].max() + 0.6)
        ax.set_xticks(np.arange(d[xcol].min(), d[xcol].max() + 1, 2 if len(d) <= 16 else 3))
        ax.set_ylabel(label)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", visible=False)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", ncol=2, bbox_to_anchor=(0.985, 0.96))
    _titles(fig, title, subtitle)
    fig.tight_layout(rect=(0, 0, 1, 0.86), w_pad=3)
    _save(fig, filename)


def _test_ratios(prefix):
    v = pd.read_csv(RESULTS / "model_validation.csv").set_index("sample")
    row = v.loc[[i for i in v.index if i.startswith(prefix) and i.endswith("test")][0]]
    return row["default_predicted_to_actual"], row["prepay_predicted_to_actual"]


def calibration():
    """results/calibration_by_vintage.csv, results/model_validation.csv"""
    d, pp = _test_ratios("out-of-vintage")
    _calibration_chart(
        "calibration_by_vintage.csv", "vintage", "Origination year",
        "Tested on later vintages, the model is close but misses the rise in recent defaults",
        f"Fitted on 2005–2012 originations. On 2013–2019 it predicts {d:.2f}× the actual "
        f"defaults and {pp:.2f}× the prepayments",
        "1_calibration_by_vintage.png")


def calibration_out_of_time():
    """results/calibration_by_year_oot.csv, results/model_validation.csv"""
    d, pp = _test_ratios("out-of-time, split end-2012")
    _calibration_chart(
        "calibration_by_year_oot.csv", "year", "Calendar year",
        "Tested forward in time, the model over-predicts after the crisis",
        f"Fitted on months through 2012. From 2013 it predicts {d:.2f}× actual defaults "
        f"and {pp:.2f}× actual prepayments",
        "7_calibration_out_of_time.png")


def scenario_losses():
    """results/scenario_pool.csv"""
    d = pd.read_csv(RESULTS / "scenario_pool.csv").iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 5))
    xmax = 3.3
    y = np.arange(len(d))
    ax.barh(y, d["cum_loss_%"], height=0.5, color=BLUE, linewidth=0, zorder=3)
    for yi, v in zip(y, d["cum_loss_%"]):
        ax.text(v + 0.03, yi, f"{v:.2f}%", va="center", ha="left", color=INK, fontsize=9,
                zorder=4, bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1))
    ax.set_yticks(y, [SCENARIO_LABELS[s] for s in d["scenario"]])
    ax.set_xlim(0, xmax)
    ax.set_xlabel("Cumulative pool loss over 10 years, % of initial pool balance")
    ax.grid(visible=False)
    ax.spines["left"].set_visible(False)
    _tranche_lines(ax, xmax, 1.01)
    _titles(fig, "House prices drive pool losses; unemployment and rates matter less",
            "STACR 2019-DNA4 style reference pool. Vertical lines mark where each tranche begins to lose principal")
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    _save(fig, "2_scenario_pool_losses.png")


def loss_distribution():
    """results/mc_paths.csv, results/mc_pool_distribution.csv"""
    L = pd.read_csv(RESULTS / "mc_paths.csv")["cum_loss_%"]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    xmax = max(1.5, np.ceil(L.quantile(0.999) * 10) / 10 + 0.2)
    bins = np.arange(0, xmax + 0.05, 0.05)
    ax.hist(L.clip(upper=xmax - 1e-9), bins=bins, color=BLUE, rwidth=0.86, linewidth=0, zorder=3,
            weights=np.full(len(L), 100 / len(L)))
    ax.set_xlim(0, xmax)
    ax.set_xlabel("Cumulative pool loss over 10 years, % of initial pool balance")
    ax.set_ylabel("Share of simulated paths, %")
    ax.grid(axis="x", visible=False)
    _tranche_lines(ax, xmax, 1.01)
    _titles(fig, "Most simulated paths stop inside the B-2 tranche",
            f"{len(L):,} simulated macro paths: mean loss {L.mean():.2f}%, 99th percentile "
            f"{L.quantile(0.99):.2f}%. Vertical lines mark where each tranche begins to lose principal")
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    _save(fig, "3_pool_loss_distribution.png")


def tranche_heatmap():
    """results/scenario_tranches.csv"""
    d = pd.read_csv(RESULTS / "scenario_tranches.csv")
    names = [t.name for t in SOLD]
    Z = d[names].to_numpy()
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    ax.pcolormesh(Z, cmap=cmap, vmin=0, vmax=100, edgecolors=SURFACE, linewidth=3)
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            v = Z[i, j]
            ax.text(j + 0.5, i + 0.5, f"{v:.0f}%", ha="center", va="center", fontsize=9.5,
                    color="#ffffff" if v >= 55 else INK)
    ax.set_xticks(np.arange(len(names)) + 0.5,
                  [f"{t.name}\n{t.attach:.2f}–{t.detach:.2f}%" for t in SOLD])
    ax.set_yticks(np.arange(len(d)) + 0.5, [SCENARIO_LABELS[s] for s in d["scenario"]])
    ax.invert_yaxis()
    ax.xaxis.tick_top()
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    _titles(fig, "Losses climb the capital structure only when house prices fall",
            "Share of each tranche's principal lost over 10 years. Ranges are each tranche's slice of the pool",
            top=0.975)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    _save(fig, "4_tranche_losses_by_scenario.png")


def tranche_risk():
    """results/mc_tranches.csv"""
    d = pd.read_csv(RESULTS / "mc_tranches.csv").set_index("tranche").loc[[t.name for t in SOLD]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    panels = [("expected_loss_%", "Expected loss, % of tranche principal"),
              ("prob_any_loss_%", "Probability of any loss, %")]
    y = np.arange(len(d))[::-1]
    for ax, (col, label) in zip(axes, panels):
        ax.barh(y, d[col], height=0.45, color=BLUE, linewidth=0, zorder=3)
        for yi, v in zip(y, d[col]):
            ax.text(v + 1.5, yi, f"{v:.1f}%" if v >= 0.05 or v == 0 else f"{v:.2f}%",
                    va="center", color=INK, fontsize=9.5)
        ax.set_xlim(0, 115)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel(label)
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(y, [f"{t.name}  ({t.attach:.2f}–{t.detach:.2f}%)" for t in SOLD])
    _titles(fig, "Risk falls off steeply above the B-2 tranche",
            "Across simulated macro paths, 10-year horizon. Ranges are each tranche's slice of the pool")
    fig.tight_layout(rect=(0, 0, 1, 0.84), w_pad=3)
    _save(fig, "5_tranche_risk.png")


def severity():
    """results/severity_by_ltv.csv"""
    d = pd.read_csv(RESULTS / "severity_by_ltv.csv")
    buckets = list(dict.fromkeys(d["cur_ltv_bucket"]))
    labels = ["under 60", "60–80", "80–100", "100–120", "over 120"]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    series = [("falling", ORANGE, "Prices falling"), ("flat", AQUA, "Prices flat"),
              ("rising", BLUE, "Prices rising")]
    for trend, color, name in series:
        s = d[d["house_prices"] == trend].set_index("cur_ltv_bucket").reindex(buckets)
        x = np.arange(len(buckets))
        ax.plot(x, 100 * s["model_lgd"], color=color, linewidth=2, solid_capstyle="round", label=name)
        ax.plot(x, 100 * s["mean_lgd"], linestyle="none", marker="o", markersize=8, color=color,
                markeredgecolor=SURFACE, markeredgewidth=1.5)
        ax.text(x[-1] + 0.12, 100 * s["model_lgd"].iloc[-1], name, color=INK, fontsize=9, va="center")
    ax.set_xticks(np.arange(len(buckets)), labels)
    ax.set_xlim(-0.3, len(buckets) - 1 + 0.95)
    ax.set_ylim(0, 60)
    ax.set_xlabel("Current loan-to-value ratio at default, %")
    ax.set_ylabel("Loss as % of balance at default")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0, 1.0))
    _titles(fig, "Losses on defaulted loans rise with leverage and with falling house prices",
            "Dots are averages in the data, lines are the severity model. Loans without mortgage insurance")
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    _save(fig, "6_loss_severity.png")


def main():
    for draw in (calibration, scenario_losses, loss_distribution, tranche_heatmap,
                 tranche_risk, severity, calibration_out_of_time):
        draw()
        print("wrote", draw.__name__)
    print("figures in", FIGURES)


if __name__ == "__main__":
    main()
