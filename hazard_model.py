import os
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# Monthly competing risks model: each month a loan stays active (0), prepays (1) or defaults (2).
# Fit as a multinomial logit on loan-months, the discrete-time version of Deng, Quigley and Van Order.

features = ["fico", "orig_ltv", "orig_dti", "current_ltv", "incentive", "incentive_pos", "burnout",
            "unrate", "cashout", "investor", "single_borrower",
            "age_13_24", "age_25_36", "age_37_60", "age_61_120", "age_120p"]

# trained on 2005-06 loans, then tested on crisis loans (2007-08) and post-crisis loans (2012-17) it never saw.
# adding post-crisis loans to training was tried: it halved the default level without fixing the 2020-21 refinance boom
train_vintages = [2005, 2006]
crisis_test = [2007, 2008]
recent_test = [2012, 2013, 2014, 2015, 2016, 2017]
keep_active = 0.10


base = ["fico", "orig_ltv", "orig_dti", "current_ltv", "incentive", "burnout", "unrate", "cashout",
        "investor", "single_borrower", "age_13_24", "age_25_36", "age_37_60", "age_61_120", "age_120p"]


# reads the table in pieces and keeps only the vintages (and months) asked for, so memory stays low on a laptop
def load(path, vintages, before=None):
    import pyarrow.parquet as pq
    parts = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=1000000, columns=base + ["outcome", "vintage", "period"]):
        part = batch.to_pandas()
        keep = part["vintage"].isin(vintages)
        if before is not None:
            keep = keep & (part["period"] < before)
        part = part[keep].copy()
        for c in base:
            part[c] = part[c].astype("float32")
        part["outcome"] = part["outcome"].astype("int8")
        part["vintage"] = part["vintage"].astype("int16")
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def prepare(df):
    # below -1 point, prepayment comes from moving house rather than refinancing, so it stops falling
    df["incentive"] = df["incentive"].clip(-1, 5)
    df["incentive_pos"] = df["incentive"].clip(lower=0)
    df["current_ltv"] = df["current_ltv"].clip(0, 200)
    return df


def sample(df, seed=0):
    # keep every exit and 10% of active months, then weight the active months back up
    rng = np.random.default_rng(seed)
    active = df["outcome"] == 0
    keep = ~active | (rng.random(len(df)) < keep_active)
    out = df[keep].copy()
    out["weight"] = np.where(out["outcome"] == 0, 1 / keep_active, 1.0)
    return out


def fit(train):
    mean = train[features].mean()
    std = train[features].std().replace(0, 1)
    x = (train[features] - mean) / std
    model = LogisticRegression(max_iter=2000)
    model.fit(x, train["outcome"], sample_weight=train["weight"])
    return {"model": model, "mean": mean, "std": std}


def predict(fitted, df):
    mean = fitted["mean"].values.astype("float32")
    std = fitted["std"].values.astype("float32")
    x = (df[features].values.astype("float32") - mean) / std
    p = fitted["model"].predict_proba(pd.DataFrame(x, columns=features))
    return pd.DataFrame({"p_active": p[:, 0], "p_prepay": p[:, 1], "p_default": p[:, 2]}, index=df.index)


def coefficients(fitted):
    coef = fitted["model"].coef_
    table = pd.DataFrame({"prepay": coef[1] - coef[0], "default": coef[2] - coef[0]}, index=features)
    # effect of a one standard deviation move, as a multiple of the monthly odds
    return np.exp(table).round(3)


def by_month(df, p):
    out = pd.DataFrame({
        "period": df["period"],
        "actual_default": (df["outcome"] == 2).astype(float),
        "model_default": p["p_default"],
        "actual_prepay": (df["outcome"] == 1).astype(float),
        "model_prepay": p["p_prepay"],
    }).groupby("period").mean()
    for c in ["actual_prepay", "model_prepay"]:
        out[c.replace("prepay", "cpr")] = 100 * (1 - (1 - out[c]) ** 12)
    for c in ["actual_default", "model_default"]:
        out[c.replace("default", "cdr")] = 100 * (1 - (1 - out[c]) ** 12)
    return out


def scores(df, p):
    return pd.Series({
        "default_auc": roc_auc_score(df["outcome"] == 2, p["p_default"]),
        "prepay_auc": roc_auc_score(df["outcome"] == 1, p["p_prepay"]),
        "actual_default_rate": (df["outcome"] == 2).mean(),
        "model_default_rate": p["p_default"].mean(),
        "actual_prepay_rate": (df["outcome"] == 1).mean(),
        "model_prepay_rate": p["p_prepay"].mean(),
    })


def plot(monthly, title, path):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ax[0].plot(monthly.index, monthly["actual_cdr"], label="Actual")
    ax[0].plot(monthly.index, monthly["model_cdr"], label="Model")
    ax[0].set(title=title + ": default rate (CDR)", ylabel="Annualized %")
    ax[0].legend()
    ax[1].plot(monthly.index, monthly["actual_cpr"], label="Actual")
    ax[1].plot(monthly.index, monthly["model_cpr"], label="Model")
    ax[1].set(title=title + ": prepayment rate (CPR)", ylabel="Annualized %")
    ax[1].legend()
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


if __name__ == "__main__":
    import sys
    folder = sys.argv[1]
    path = os.path.join(folder, "model_data.parquet")
    train = prepare(load(path, train_vintages))

    fitted = fit(sample(train))
    with open(os.path.join(folder, "hazard_model.pkl"), "wb") as f:
        pickle.dump(fitted, f)

    results = {"train 2005-06": scores(train, predict(fitted, train))}
    del train
    tests = [("2007-08", crisis_test, "hazard_test"), ("2012-17", recent_test, "hazard_test_recent")]
    for name, years, file in tests:
        test = prepare(load(path, years))
        p_test = predict(fitted, test)
        results["test " + name] = scores(test, p_test)
        monthly = by_month(test, p_test)
        monthly.to_csv(os.path.join(folder, file + "_by_month.csv"))
        plot(monthly, name + " loans, out of sample", os.path.join(folder, file + ".png"))
    results = pd.DataFrame(results)

    print("Odds multipliers for a one standard deviation increase")
    print(coefficients(fitted).to_string())
    print()
    print(results.round(4).to_string())
