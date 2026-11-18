"""Macro scenario paths: deterministic stresses, simulated paths, and the realised path.

A national path is three monthly arrays of length T (month 1 = first projected month):
  G   cumulative house price growth factor relative to the start month
  dU  change in the unemployment rate since the start month, in points
  dR  change in the 30-year mortgage rate since the start month, in points

`state_paths` turns a national path into state-level inputs for the simulator:
every state starts from its own actual level and history and then moves with
the national path.
"""
import numpy as np
import pandas as pd

from . import config

HPI_TREND = 0.03          # baseline annual house price growth
UNEMP_FLOOR, RATE_FLOOR = 2.0, 1.5


def _idx(period):
    return period // 100 * 12 + period % 100 - 1


# ---------------------------------------------------------------- deterministic

def _ramp(T, months, level):
    """0 -> level linearly over `months`, then held."""
    return level * np.minimum(np.arange(1, T + 1) / months, 1.0)


def deterministic(T=120):
    """Named stress scenarios from the proposal, each applied to the baseline."""
    t = np.arange(1, T + 1)
    base_G = (1 + HPI_TREND) ** (t / 12)
    zero = np.zeros(T)

    def hpi_shock(drop):
        # Prices fall by `drop` over two years, then grow at the baseline trend.
        fall = 1 + _ramp(T, 24, -drop)
        return fall * (1 + HPI_TREND) ** (np.maximum(t - 24, 0) / 12)

    def unemp_shock(rise):
        # Rises over one year, stays for two, returns to the start over three.
        up = _ramp(T, 12, rise)
        down = rise * np.clip((t - 36) / 36, 0, 1)
        return up - down

    return {
        "baseline": (base_G, zero, zero),
        "hpi_-10%": (hpi_shock(0.10), zero, zero),
        "hpi_-20%": (hpi_shock(0.20), zero, zero),
        "unemp_+2pt": (base_G, unemp_shock(2.0), zero),
        "unemp_+4pt": (base_G, unemp_shock(4.0), zero),
        "rates_-200bp": (base_G, zero, zero - 2.0),
        "rates_-100bp": (base_G, zero, zero - 1.0),
        "rates_+100bp": (base_G, zero, zero + 1.0),
        "rates_+200bp": (base_G, zero, zero + 2.0),
        "severe_hpi-20%_unemp+4pt": (hpi_shock(0.20), unemp_shock(4.0), zero),
    }


# -------------------------------------------------------------------- simulated

VAR_LAGS = 2
VAR_FIRST_QUARTER = "1991-01-01"


def national_quarterly():
    """Quarterly national series: house price growth (log change), and the
    logs of the unemployment rate and the 30-year mortgage rate. Logs keep the
    simulated rates positive and let unemployment rise faster than it falls."""
    hpi = pd.read_csv(config.RAW_MACRO / "hpi_state_quarterly.csv", index_col=0, parse_dates=True)["US"].dropna()
    ur = pd.read_csv(config.RAW_MACRO / "unemployment_state_monthly.csv", index_col=0, parse_dates=True)["US"].dropna()
    rate = pd.read_csv(config.RAW_MACRO / "mortgage30us_weekly.csv", index_col=0, parse_dates=True).iloc[:, 0].dropna()
    q = pd.DataFrame({
        "dlhpi": np.log(hpi).diff(),
        "log_u": np.log(ur.resample("QS").mean()),
        "log_r": np.log(rate.resample("QS").mean()),
    }).dropna()
    return q[q.index >= VAR_FIRST_QUARTER]


def fit_var(q, lags=VAR_LAGS):
    """VAR with a constant. Returns coefficients (1 + 3*lags, 3) and residuals."""
    Y = q.iloc[lags:].to_numpy()
    X = np.column_stack([np.ones(len(Y))]
                        + [q.shift(k).iloc[lags:].to_numpy() for k in range(1, lags + 1)])
    B, *_ = np.linalg.lstsq(X, Y, rcond=None)
    return B, Y - X @ B


def simulate_national(n_paths, T, start_period, seed=772):
    """Simulated monthly (G, dU, dR) arrays of shape (n_paths, T).

    The VAR is estimated only on quarters up to the start month, so the paths
    use no information from after the projection date. Shocks are resampled
    from the historical residuals, whole quarters at a time, which keeps the
    co-movement between house prices, unemployment and rates.
    """
    start = pd.Timestamp(year=start_period // 100, month=start_period % 100, day=1)
    q = national_quarterly()
    q = q[q.index <= start]
    B, resid = fit_var(q)
    rng = np.random.default_rng(seed)
    nq = -(-T // 3)
    hist = [np.tile(q.iloc[-k].to_numpy(), (n_paths, 1)) for k in range(1, VAR_LAGS + 1)]
    sim = np.empty((n_paths, nq, 3))
    for k in range(nq):
        y = B[0] + sum(hist[j] @ B[1 + 3 * j:4 + 3 * j] for j in range(VAR_LAGS))
        y = y + resid[rng.integers(0, len(resid), n_paths)]
        sim[:, k] = y
        hist = [y] + hist[:-1]

    # Quarterly -> monthly: spread house price growth evenly, interpolate levels.
    G = np.exp(np.repeat(sim[:, :, 0] / 3.0, 3, axis=1)[:, :T].cumsum(axis=1))
    months, q_months = np.arange(1, T + 1), np.arange(0, 3 * nq + 1, 3)
    u0, r0 = np.exp(q.iloc[-1][["log_u", "log_r"]].to_numpy())

    def monthly_change(col, x0):
        levels = np.column_stack([np.full(n_paths, x0), np.exp(sim[:, :, col])])
        return np.vstack([np.interp(months, q_months, row) for row in levels]) - x0

    return G, monthly_change(1, u0), monthly_change(2, r0)


# ------------------------------------------------------------- state-level inputs

class MacroHistory:
    """Actual state-level series as (state, month) arrays."""

    def __init__(self):
        s = pd.read_parquet(config.PROCESSED / "macro_state.parquet")
        n = pd.read_parquet(config.PROCESSED / "macro_national.parquet")
        self.states = sorted(s["state"].unique())
        self.first = _idx(int(s["period"].min()))
        wide = lambda col: (s.pivot(index="state", columns="period", values=col)
                            .loc[self.states].to_numpy())
        self.hpi, self.unemp = wide("hpi"), wide("unemp")
        self.rate = n.set_index("period")["mortgage_rate"]
        self.rate = self.rate.reindex(sorted(s["period"].unique())).to_numpy()

    def col(self, period):
        return _idx(period) - self.first

    def state_index(self, states):
        lookup = {st: i for i, st in enumerate(self.states)}
        return np.array([lookup.get(st, lookup["US"]) for st in states])


def _package(hpi_full, unemp_full, rate, start_col_in_full):
    """hpi_full/unemp_full: (S, 12 + 1 + T) arrays covering the 12 months before
    the start month, the start month, and the T projected months."""
    k = start_col_in_full
    return {
        "hpi_rel": hpi_full[:, k + 1:] / hpi_full[:, [k]],
        "hpi_yoy": hpi_full[:, k + 1:] / hpi_full[:, k - 11:-12] - 1,
        "unemp": unemp_full[:, k + 1:],
        "unemp_chg_12m": unemp_full[:, k + 1:] - unemp_full[:, k - 11:-12],
        "rate": rate,
    }


def state_paths(hist: MacroHistory, start_period, G, dU, dR):
    c = hist.col(start_period)
    hpi_full = np.hstack([hist.hpi[:, c - 12:c + 1], hist.hpi[:, [c]] * G[None, :]])
    unemp_full = np.hstack([hist.unemp[:, c - 12:c + 1],
                            np.maximum(hist.unemp[:, [c]] + dU[None, :], UNEMP_FLOOR)])
    rate = np.maximum(hist.rate[c] + dR, RATE_FLOOR)
    return _package(hpi_full, unemp_full, rate, 12)


def realised_paths(hist: MacroHistory, start_period, T):
    """What actually happened after the start month."""
    c = hist.col(start_period)
    return _package(hist.hpi[:, c - 12:c + 1 + T], hist.unemp[:, c - 12:c + 1 + T],
                    hist.rate[c + 1:c + 1 + T], 12)
