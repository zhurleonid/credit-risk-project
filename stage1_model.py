import os
import pickle
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
CLEAN, RES = f"{DATA}/clean", "results"
FEATURES = ["fico", "orig_ltv", "orig_dti", "current_ltv", "incentive", "incentive_pos", "burnout", "unrate",
            "cashout", "investor", "single_borrower", "age_13_24", "age_25_36", "age_37_60", "age_61_120", "age_120p"]
TESTS = {"2007-08 loans": ["2007", "2008"], "2012-17 loans": ["2012", "2013", "2014", "2015", "2016", "2017"],
         "2018-DNA1": ["DNA1"]}
plt.rcParams["axes.prop_cycle"] = plt.cycler(color=["#202A41", "#C9772B", "#6E86A5", "#6B8F71", "#8A6FA8", "#B5443A"])


def load(sources):
    cols = ["period", "outcome"] + [c for c in FEATURES if c != "incentive_pos"]
    df = pd.concat([pd.read_parquet(f"{CLEAN}/months/{s}.parquet", columns=cols) for s in sources], ignore_index=True)
    df["incentive"] = df.incentive.clip(-1, 5)
    df["incentive_pos"] = df.incentive.clip(lower=0)
    df["current_ltv"] = df.current_ltv.clip(0, 200)
    return df


def fit(df, features):
    keep = (df.outcome > 0) | (np.random.default_rng(0).random(len(df)) < 0.1)
    s = df[keep]
    mean, std = s[features].mean(), s[features].std().replace(0, 1)
    m = LogisticRegression(max_iter=2000)
    m.fit((s[features] - mean) / std, s.outcome, sample_weight=np.where(s.outcome == 0, 10.0, 1.0))
    return {"features": features, "mean": mean.values.astype("float32"), "std": std.values.astype("float32"),
            "coef": m.coef_, "intercept": m.intercept_}


def predict(model, df):
    z = (df[model["features"]].values.astype("float32") - model["mean"]) / model["std"]
    logit = z @ model["coef"].T + model["intercept"]
    p = np.exp(logit - logit.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


def by_month(df, p):
    m = pd.DataFrame({"period": df.period, "actual_prepay": df.outcome == 1, "model_prepay": p[:, 1],
                      "actual_default": df.outcome == 2, "model_default": p[:, 2]}).groupby("period").mean()
    return 100 * (1 - (1 - m) ** 12)


def score(df, p):
    m = by_month(df, p)
    auc = lambda y, x: roc_auc_score(y, x) if np.ptp(x) > 0 else 0.5
    return {"default AUC": auc(df.outcome == 2, p[:, 2]), "prepay AUC": auc(df.outcome == 1, p[:, 1]),
            "CDR tracking error": np.sqrt(((m.model_default - m.actual_default) ** 2).mean()),
            "CPR tracking error": np.sqrt(((m.model_prepay - m.actual_prepay) ** 2).mean()),
            "default level vs actual": p[:, 2].mean() / (df.outcome == 2).mean()}


if __name__ == "__main__":
    os.makedirs(RES, exist_ok=True)
    train = load(["2005", "2006"])
    model = fit(train, FEATURES)
    simple = fit(train, ["fico", "orig_ltv"])
    rates = np.array([(train.outcome == k).mean() for k in (0, 1, 2)])
    del train
    pickle.dump(model, open(f"{RES}/hazard.pkl", "wb"))

    odds = pd.DataFrame({"prepay": np.exp(model["coef"][1] - model["coef"][0]),
                         "default": np.exp(model["coef"][2] - model["coef"][0])}, index=FEATURES)
    odds.round(3).to_csv(f"{RES}/stage1_odds.csv")
    print("Odds multiplier for a one standard deviation increase")
    print(odds.round(3).to_string())

    rows = []
    for name, sources in TESTS.items():
        df = load(sources)
        for label, p in [("our model", predict(model, df)), ("FICO + LTV only", predict(simple, df)),
                         ("constant rates", np.tile(rates, (len(df), 1)))]:
            rows.append({"test set": name, "model": label, **score(df, p)})
        if name == "2018-DNA1":
            m = by_month(df, predict(model, df))
            fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
            for a, kind, title in [(ax[0], "default", "Default rate (CDR)"), (ax[1], "prepay", "Prepayment rate (CPR)")]:
                a.plot(m.index, m["actual_" + kind], label="Actual")
                a.plot(m.index, m["model_" + kind], label="Model")
                a.set(title="2018-DNA1: " + title, ylabel="Annualized %")
                a.legend()
            plt.tight_layout()
            plt.savefig(f"{RES}/stage1_dna1_fit.png", dpi=120)
            plt.close()
        del df
    table = pd.DataFrame(rows).set_index(["test set", "model"])
    table.round(3).to_csv(f"{RES}/stage1_scores.csv")
    print()
    print(table.round(3).to_string())
