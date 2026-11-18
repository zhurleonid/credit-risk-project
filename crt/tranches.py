"""Allocate cumulative pool losses to the STACR tranche structure."""
import numpy as np
import pandas as pd

from .deal import TRANCHES


def tranche_loss(pool_loss_pct, attach, detach):
    """Loss as a fraction of the tranche's own notional.

    pool_loss_pct, attach and detach are in percent of the initial pool balance.
    """
    L = np.asarray(pool_loss_pct, dtype=float)
    return np.minimum(np.maximum(L - attach, 0.0), detach - attach) / (detach - attach)


def scenario_table(pool_losses: dict) -> pd.DataFrame:
    """Rows = scenarios, columns = tranche loss in percent of tranche notional."""
    rows = []
    for name, L in pool_losses.items():
        row = {"scenario": name, "pool_loss_%": L}
        for t in TRANCHES:
            row[t.name] = 100 * float(tranche_loss(L, t.attach, t.detach))
        rows.append(row)
    return pd.DataFrame(rows)


def distribution_table(pool_loss_paths) -> pd.DataFrame:
    """Per tranche: expected loss and probabilities across simulated paths."""
    L = np.asarray(pool_loss_paths)
    rows = []
    for t in TRANCHES:
        x = tranche_loss(L, t.attach, t.detach)
        rows.append({
            "tranche": t.name, "attach_%": t.attach, "detach_%": t.detach,
            "expected_loss_%": 100 * x.mean(),
            "prob_any_loss_%": 100 * (x > 0).mean(),
            "prob_wiped_out_%": 100 * (x >= 1).mean(),
            "loss_p95_%": 100 * np.quantile(x, 0.95),
            "loss_p99_%": 100 * np.quantile(x, 0.99),
        })
    return pd.DataFrame(rows)
