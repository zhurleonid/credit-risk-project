"""Design matrix shared by model estimation and loan simulation.

X = [1, static block (one row per loan), dynamic block (changes monthly)].
Continuous variables enter as piecewise-linear splines so effects can bend
at the knots (for example, default rises faster once current LTV passes 100).
"""
import numpy as np
import pandas as pd

FICO_KNOTS = [660, 720, 780]
AGE_KNOTS = [12, 36, 84]          # months
AGE_CAP = 120                     # age effect is held flat beyond ten years
CLTV_KNOTS = [80, 100, 120]       # current LTV, percent
REFI_KNOTS = [0.0, 0.75, 2.0]     # loan rate minus market rate, points

DYNAMIC_INPUTS = ["age", "cur_ltv", "refi_incentive", "burnout", "hpi_yoy",
                  "unemp", "unemp_chg_12m"]


def hinge(x, knots, lo, hi, scale=1.0):
    """Piecewise-linear basis: one column per segment between knots."""
    x = np.clip(np.asarray(x, dtype=np.float64), lo, hi)
    edges = [lo] + list(knots) + [hi]
    return [np.clip(x, a, b) / scale - a / scale for a, b in zip(edges[:-1], edges[1:])]


def _names(prefix, knots, lo, hi):
    edges = [lo] + list(knots) + [hi]
    return [f"{prefix}_{a:g}_{b:g}" for a, b in zip(edges[:-1], edges[1:])]


STATIC_NAMES = (
    _names("fico", FICO_KNOTS, 550, 850)
    + ["dti", "dti_missing", "orig_ltv", "log_upb", "sato", "purpose_cashout",
       "purpose_refi", "occ_investor", "occ_second", "prop_condo", "prop_pud",
       "prop_other", "chan_broker", "chan_corr", "chan_tpo", "one_borrower",
       "first_time_buyer", "multi_unit", "has_mi", "orig_pre_2009"]
)
DYNAMIC_NAMES = (
    _names("age", AGE_KNOTS, 0, AGE_CAP)
    + _names("cltv", CLTV_KNOTS, 20, 200)
    + _names("refi", REFI_KNOTS, -4, 4)
    + ["log_burnout", "refi_x_burnout", "hpi_yoy", "unemp", "unemp_chg_12m"]
)
NAMES = ["const"] + STATIC_NAMES + DYNAMIC_NAMES


def static_block(loans: pd.DataFrame) -> np.ndarray:
    """One row per loan, from the loans table."""
    f = loans
    dti = f["dti"].to_numpy(dtype=np.float64)
    cols = hinge(f["fico"].fillna(740), FICO_KNOTS, 550, 850, scale=100)
    cols += [
        np.where(np.isnan(dti), 36.0, dti) / 10,
        np.isnan(dti),
        f["ltv"].fillna(75).to_numpy() / 10,
        np.log(f["orig_upb"].to_numpy() / 200_000),
        f["sato"].clip(-2, 3).fillna(0).to_numpy(),
        f["purpose"].eq("C"),
        f["purpose"].isin(["N", "R"]),
        f["occupancy"].eq("I"),
        f["occupancy"].eq("S"),
        f["property_type"].eq("CO"),
        f["property_type"].eq("PU"),
        f["property_type"].isin(["MH", "CP"]),
        f["channel"].eq("B"),
        f["channel"].eq("C"),
        f["channel"].eq("T"),
        f["num_borrowers"].eq(1),
        f["fthb"].eq("Y"),
        f["units"].gt(1),
        f["mi_pct"].gt(0),
        # Underwriting regime: loans made before 2009 default more than their
        # recorded characteristics explain (looser documentation and appraisal).
        f["orig_period"].lt(200901),
    ]
    return np.column_stack([np.asarray(c, dtype=np.float32) for c in cols])


def dynamic_block(age, cur_ltv, refi_incentive, burnout, hpi_yoy, unemp, unemp_chg_12m) -> np.ndarray:
    """One row per loan-month. Inputs are equal-length arrays."""
    cols = hinge(age, AGE_KNOTS, 0, AGE_CAP, scale=12)
    cols += hinge(cur_ltv, CLTV_KNOTS, 20, 200, scale=10)
    cols += hinge(refi_incentive, REFI_KNOTS, -4, 4)
    log_burnout = np.log1p(np.asarray(burnout, dtype=np.float64))
    cols += [
        log_burnout,
        # Borrowers who have passed up many chances to refinance respond less
        # to the incentive (the classic burnout effect).
        np.clip(np.asarray(refi_incentive, dtype=np.float64), 0, 4) * log_burnout,
        np.clip(hpi_yoy, -0.4, 0.4) * 10,
        np.clip(unemp, 0, 20),
        np.clip(unemp_chg_12m, -6, 10),
    ]
    return np.column_stack([np.asarray(c, dtype=np.float32) for c in cols])


def probabilities(X: np.ndarray, coef: np.ndarray) -> np.ndarray:
    """Multinomial logit. coef has shape (2, K): rows are prepay and default,
    with 'active' as the base outcome. Returns (n, 2): P(prepay), P(default)."""
    z = X @ coef.T
    e = np.exp(np.clip(z, -30, 30))
    return e / (1.0 + e.sum(axis=1, keepdims=True))
