"""Estimate the competing-risk default/prepayment model and the severity model.

Run:  python -m crt.model

The hazard model is a multinomial logit on loan-months (active / prepay /
default). Active loan-months are subsampled and re-weighted, which leaves the
estimates consistent and makes the fit fast. Months spent in forbearance are
excluded because a loan cannot default in them by construction, and so is the
whole April 2020 - December 2021 window (see config.ESTIMATION_EXCLUDE).

Fits:
  out-of-time     train on months through 2012, test on 2013 onward
                  (and again with the split at the end of 2015)
  out-of-vintage  train on 2005-2012 originations, test on 2013-2019
  final           everything; used by the simulator

Outputs:
  models/hazard.npz, models/severity.npz
  results/model_coefficients.csv, model_validation.csv,
  results/calibration_by_vintage.csv      out-of-vintage fit
  results/calibration_by_year_oot.csv     out-of-time fit (split at 2012)
  results/calibration_by_year_final.csv   final fit, in sample
  results/severity_by_ltv.csv, severity_by_regime.csv (loans without mortgage insurance)
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from . import config, features

MODELS = config.ROOT / "models"
RESULTS = config.ROOT / "results"
ACTIVE_SAMPLE_RATE = 0.05
TRAIN_VINTAGES = range(2005, 2013)
SEED = 772

PANEL_COLS = ["loan_id", "vintage", "period", "status", "forbearance_lag"] + features.DYNAMIC_INPUTS


def load_sample():
    """All event rows plus a weighted random sample of active rows."""
    rng = np.random.default_rng(SEED)
    loans = pd.read_parquet(config.PROCESSED / "loans")
    static = pd.DataFrame(features.static_block(loans), index=loans["loan_id"])
    parts = []
    for year in config.VINTAGES:
        p = pd.read_parquet(config.PROCESSED / "panel" / f"{year}.parquet", columns=PANEL_COLS)
        p = p[~p["forbearance_lag"] & ~p["period"].between(*config.ESTIMATION_EXCLUDE)]
        keep = (p["status"] > 0) | (rng.random(len(p)) < ACTIVE_SAMPLE_RATE)
        p = p[keep].copy()
        p["weight"] = np.where(p["status"] > 0, 1.0, 1.0 / ACTIVE_SAMPLE_RATE)
        parts.append(p)
    s = pd.concat(parts, ignore_index=True)
    s["cur_ltv"] = s["cur_ltv"].fillna(75.0)
    dyn = features.dynamic_block(*[s[c].to_numpy() for c in features.DYNAMIC_INPUTS])
    X = np.hstack([np.ones((len(s), 1), dtype=np.float32),
                   static.loc[s["loan_id"]].to_numpy(), dyn])
    return s[["vintage", "period", "status", "weight"]], X


def fit(X, y, w):
    """Unpenalised multinomial logit. Returns coef (2, K) on the raw feature
    scale: row 0 = prepay vs active, row 1 = default vs active."""
    mu, sd = X[:, 1:].mean(axis=0), X[:, 1:].std(axis=0)
    sd[sd == 0] = 1.0
    Z = (X[:, 1:] - mu) / sd
    m = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=2000, tol=1e-7)
    m.fit(Z, y, sample_weight=w)
    assert list(m.classes_) == [0, 1, 2]
    b = (m.coef_[1:] - m.coef_[0]) / sd            # slopes relative to 'active'
    b0 = (m.intercept_[1:] - m.intercept_[0]) - b @ mu
    return np.column_stack([b0, b])


def evaluate(meta, X, coef, label):
    p = features.probabilities(X, coef)
    w = meta["weight"].to_numpy()
    y = meta["status"].to_numpy()
    out = {"sample": label, "loan_months_weighted": w.sum()}
    for k, name in ((1, "prepay"), (2, "default")):
        out[f"auc_{name}"] = roc_auc_score(y == k, p[:, k - 1], sample_weight=w)
        out[f"actual_{name}"] = ((y == k) * w).sum()
        out[f"predicted_{name}"] = (p[:, k - 1] * w).sum()
    return out, p


def calibration(meta, p, by):
    w = meta["weight"].to_numpy()
    y = meta["status"].to_numpy()
    d = pd.DataFrame({
        by: meta[by].to_numpy() if by == "vintage" else meta["period"].to_numpy() // 100,
        "loan_months": w,
        "actual_prepay": (y == 1) * w, "pred_prepay": p[:, 0] * w,
        "actual_default": (y == 2) * w, "pred_default": p[:, 1] * w,
    }).groupby(by).sum()
    for k in ("prepay", "default"):
        # Annualised rates (CPR / CDR) from the average monthly hazard.
        d[f"actual_{k}_annual_%"] = 100 * (1 - (1 - d[f"actual_{k}"] / d["loan_months"]) ** 12)
        d[f"pred_{k}_annual_%"] = 100 * (1 - (1 - d[f"pred_{k}"] / d["loan_months"]) ** 12)
    return d.round(3).reset_index()


SEVERITY_LAST_DEFAULT = 201912  # later defaults are mostly unresolved or COVID-affected


def fit_severity():
    """Loss given default = realised loss / balance going into the default month.

    Fitted on resolved defaults through 2019. Defaults that later cured or
    prepaid count as zero loss; loans still unresolved are left out.

    Losses on 2012-2019 defaults were lower than on crisis-era ones, but the
    house price trend explains almost all of that gap: a separate regime term
    was tested and came out at -1 point, so it is not in the model.
    """
    L = pd.read_parquet(config.PROCESSED / "loans")
    P = pd.read_parquet(config.PROCESSED / "panel",
                        columns=["loan_id", "status", "cur_ltv", "hpi_yoy"])
    d = L[(L["event"] == 2) & L["zb_code"].notna() & (L["upb_at_event"] > 0)
          & (L["event_period"] <= SEVERITY_LAST_DEFAULT)].copy()
    d = d.merge(P.loc[P["status"] == 2, ["loan_id", "cur_ltv", "hpi_yoy"]], on="loan_id")
    lost = d["zb_code"].isin(config.ZB_CREDIT)
    d = d[~lost | d["actual_loss"].notna()]
    lost = d["zb_code"].isin(config.ZB_CREDIT)
    d["lgd"] = np.where(lost, d["actual_loss"] / d["upb_at_event"], 0.0).clip(-0.2, 1.5)
    d["has_mi"] = d["mi_pct"] > 0

    d["cur_ltv"] = d["cur_ltv"].fillna(d["ltv"])
    X = _severity_design(d["cur_ltv"], d["has_mi"], d["hpi_yoy"])
    beta, *_ = np.linalg.lstsq(X, d["lgd"].to_numpy(), rcond=None)

    d["cur_ltv_bucket"] = pd.cut(d["cur_ltv"], [0, 60, 80, 100, 120, 1000])
    d["house_prices"] = pd.cut(d["hpi_yoy"], [-1, -0.03, 0.03, 1],
                               labels=["falling", "flat", "rising"])
    d["regime"] = np.where(d["event_period"] >= 201201, "2012-2019 defaults", "2005-2011 defaults")
    d["pred"] = np.clip(X @ beta, 0, 1)
    agg = dict(defaults=("lgd", "size"), share_with_loss=("lgd", lambda s: (s > 0).mean()),
               mean_lgd=("lgd", "mean"), model_lgd=("pred", "mean"))
    no_mi = d[~d["has_mi"]]
    by_trend = no_mi.groupby(["cur_ltv_bucket", "house_prices"], observed=True).agg(**agg)
    by_regime = no_mi.groupby(["cur_ltv_bucket", "regime"], observed=True).agg(**agg)
    lag = (d.loc[lost, "zb_date"] // 100 * 12 + d.loc[lost, "zb_date"] % 100
           - d.loc[lost, "event_period"] // 100 * 12 - d.loc[lost, "event_period"] % 100)
    return (beta, int(lag.median()), by_trend.round(3).reset_index(),
            by_regime.round(3).reset_index(), len(d))


def _severity_design(cur_ltv, has_mi, hpi_yoy):
    """Current LTV spline, mortgage insurance, and the local house price trend
    (split into falling and rising, since distressed markets sell at a discount)."""
    cols = features.hinge(cur_ltv, features.CLTV_KNOTS, 20, 200, scale=10)
    h = np.clip(np.asarray(hpi_yoy, dtype=float), -0.3, 0.2)
    return np.column_stack([np.ones(len(h))] + cols + [
        np.asarray(has_mi, dtype=float), np.minimum(h, 0), np.maximum(h, 0)])


def severity(cur_ltv, has_mi, hpi_yoy, beta):
    return np.clip(_severity_design(cur_ltv, has_mi, hpi_yoy) @ beta, 0, 1)


def main():
    MODELS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    meta, X = load_sample()
    y, w = meta["status"].to_numpy(), meta["weight"].to_numpy()
    print(f"sample: {len(meta):,} rows, {(y == 1).sum():,} prepays, {(y == 2).sum():,} defaults",
          flush=True)

    splits = {
        "out-of-time, split end-2012": (meta["period"] <= 201212).to_numpy(),
        "out-of-time, split end-2015": (meta["period"] <= 201512).to_numpy(),
        "out-of-vintage, 2005-2012 vs 2013-2019": meta["vintage"].isin(TRAIN_VINTAGES).to_numpy(),
    }
    rows, fitted = [], {}
    for name, train in splits.items():
        c = fit(X[train], y[train], w[train])
        fitted[name] = c
        for part, mask in (("train", train), ("test", ~train)):
            r, _ = evaluate(meta[mask], X[mask], c, f"{name}: {part}")
            rows.append(r)
    coef = fit(X, y, w)
    r, p_all = evaluate(meta, X, coef, "final model, all data: in-sample")
    rows.append(r)
    val = pd.DataFrame(rows)
    for k in ("prepay", "default"):
        val[f"{k}_predicted_to_actual"] = val[f"predicted_{k}"] / val[f"actual_{k}"]
    val.round(4).to_csv(RESULTS / "model_validation.csv", index=False)
    print(val[["sample", "auc_default", "default_predicted_to_actual", "auc_prepay",
               "prepay_predicted_to_actual"]].round(3).to_string(index=False))

    name = "out-of-vintage, 2005-2012 vs 2013-2019"
    cal = calibration(meta, features.probabilities(X, fitted[name]), "vintage")
    cal.insert(1, "scored", np.where(cal["vintage"].isin(TRAIN_VINTAGES), "in-sample", "out-of-sample"))
    cal.to_csv(RESULTS / "calibration_by_vintage.csv", index=False)
    name = "out-of-time, split end-2012"
    oot = calibration(meta, features.probabilities(X, fitted[name]), "year")
    oot.insert(1, "scored", np.where(oot["year"] <= 2012, "in-sample", "out-of-sample"))
    oot.to_csv(RESULTS / "calibration_by_year_oot.csv", index=False)
    calibration(meta, p_all, "year").to_csv(RESULTS / "calibration_by_year_final.csv", index=False)
    print(oot[["year", "scored", "actual_default_annual_%", "pred_default_annual_%",
               "actual_prepay_annual_%", "pred_prepay_annual_%"]].to_string(index=False))

    pd.DataFrame({"feature": features.NAMES, "prepay": coef[0], "default": coef[1]}
                 ).round(4).to_csv(RESULTS / "model_coefficients.csv", index=False)
    np.savez(MODELS / "hazard.npz", coef=coef, names=np.array(features.NAMES))

    beta, lag, by_trend, by_regime, n = fit_severity()
    np.savez(MODELS / "severity.npz", beta=beta, loss_lag_months=lag)
    by_trend.to_csv(RESULTS / "severity_by_ltv.csv", index=False)
    by_regime.to_csv(RESULTS / "severity_by_regime.csv", index=False)
    print(f"severity: {n:,} resolved defaults, median default-to-loss lag {lag} months")
    print(by_regime.to_string(index=False))


if __name__ == "__main__":
    main()
