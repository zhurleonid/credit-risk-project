import os
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import model_data
import hazard_model

# Does the stage 1 model beat simple alternatives on loans it never saw?
#   full model:      the stage 1 competing risks model (16 variables)
#   FICO + LTV only: the same model with just credit score and original LTV, what a basic credit screen uses
#   constant rates:  every loan gets the average monthly prepay and default rate from the training years
# Scored on ranking (AUC) and on how well each tracks the monthly default and prepayment rate over time.

simple_features = ["fico", "orig_ltv"]


def fit_simple(train):
    sampled = hazard_model.sample(train)
    x = sampled[simple_features]
    mean, std = x.mean(), x.std()
    model = LogisticRegression(max_iter=2000)
    model.fit((x - mean) / std, sampled["outcome"], sample_weight=sampled["weight"])
    return {"model": model, "mean": mean, "std": std}


def predict_simple(fitted, df):
    x = (df[simple_features] - fitted["mean"]) / fitted["std"]
    p = fitted["model"].predict_proba(x.values)
    return pd.DataFrame({"p_active": p[:, 0], "p_prepay": p[:, 1], "p_default": p[:, 2]}, index=df.index)


def predict_constant(rates, df):
    return pd.DataFrame({"p_prepay": rates["prepay"], "p_default": rates["default"]}, index=df.index)


def score(df, p):
    monthly = hazard_model.by_month(df, p)
    out = {
        "default_auc": roc_auc_score(df["outcome"] == 2, p["p_default"]) if p["p_default"].nunique() > 1 else 0.5,
        "prepay_auc": roc_auc_score(df["outcome"] == 1, p["p_prepay"]) if p["p_prepay"].nunique() > 1 else 0.5,
        "cdr_tracking_error": np.sqrt(((monthly["model_cdr"] - monthly["actual_cdr"]) ** 2).mean()),
        "cpr_tracking_error": np.sqrt(((monthly["model_cpr"] - monthly["actual_cpr"]) ** 2).mean()),
        "default_rate_model_vs_actual": p["p_default"].mean() / (df["outcome"] == 2).mean(),
    }
    return pd.Series(out)


if __name__ == "__main__":
    import sys
    folder = sys.argv[1]
    path = os.path.join(folder, "model_data.parquet")
    with open(os.path.join(folder, "hazard_model.pkl"), "rb") as f:
        full = pickle.load(f)

    train = hazard_model.prepare(hazard_model.load(path, hazard_model.train_vintages))
    simple = fit_simple(train)
    rates = {"prepay": (train["outcome"] == 1).mean(), "default": (train["outcome"] == 2).mean()}
    del train

    def test_sets():
        yield "2007-08 loans", hazard_model.prepare(hazard_model.load(path, hazard_model.crisis_test))
        yield "2012-17 loans", hazard_model.prepare(hazard_model.load(path, hazard_model.recent_test))
        dna = model_data.build_stacr(folder, "2018-DNA1")
        for c in hazard_model.base:
            dna[c] = dna[c].astype("float32")
        yield "2018-DNA1", hazard_model.prepare(dna)

    rows = []
    for name, df in test_sets():
        for label, p in [("full model", hazard_model.predict(full, df)), ("FICO + LTV only", predict_simple(simple, df)),
                         ("constant rates", predict_constant(rates, df))]:
            s = score(df, p)
            s["test set"], s["model"] = name, label
            rows.append(s)
        del df
    table = pd.DataFrame(rows).set_index(["test set", "model"])
    table.to_csv(os.path.join(folder, "benchmark_models.csv"))
    print("AUC: share of random (defaulter, non-defaulter) pairs ranked correctly, 0.5 = no skill")
    print("Tracking error: root mean squared gap between model and actual monthly CDR or CPR, in % points")
    print("Default rate model vs actual: 1.00 = right level")
    print()
    print(table.round(3).to_string())
