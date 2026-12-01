import os
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
import model_data

# Loss given default, measured at the same default event as stage 1: the first month 180+ days delinquent.
# LGD = loss eventually realized / balance at that month, with cures and payoffs counting as zero loss.
# It is split in two parts: the chance the loan is liquidated, and the loss as a share of balance if it is.
# Trained on the SFLLD samples (2005-08 and 2012-17), tested on 2018-DNA1.

default_codes = ["02", "03", "09", "15", "16"]
judicial_states = ["CT", "DE", "FL", "HI", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "NJ", "NM", "NY",
                   "ND", "OH", "OK", "PA", "SC", "SD", "VT", "WI"]
# COVID forbearance: delinquent borrowers could pause payments with no foreclosure
forbearance_start = "2020-03-01"
forbearance_end = "2022-01-01"

# crisis_vintage marks loans made before 2009: at the same LTV they were liquidated far more often
# and lost more, so the flag keeps them from setting the level for post-crisis loans like the STACR pools
liq_features = ["current_ltv", "hpa_12m", "judicial", "forbearance", "log_upb", "crisis_vintage"]
sev_features = ["current_ltv", "hpa_12m", "judicial", "mi", "log_upb", "crisis_vintage"]


# state HPI by month (each month takes its quarter's value), used for 12 month house price growth
def monthly_hpi(hpi):
    wide = hpi.pivot_table(index="quarter_start", columns="state", values="hpi")
    months = pd.date_range(wide.index.min(), wide.index.max() + pd.DateOffset(months=2), freq="MS")
    return wide.reindex(months, method="ffill")


def hpa_12m(hpi_monthly, states, periods):
    # growth over the year to last month, so nothing is taken from the future
    prev = periods - pd.DateOffset(months=1)
    year_ago = periods - pd.DateOffset(months=13)
    stacked = hpi_monthly.stack()
    now = stacked.reindex(list(zip(prev, states))).values
    then = stacked.reindex(list(zip(year_ago, states))).values
    return now / then - 1


# one row per default event, with what happened to the loan afterwards
def resolve(events, panel, losses, static):
    panel = panel.sort_values(["loan_id", "period"])
    last = panel.groupby("loan_id").last()[["dlq_status", "zero_balance_code"]]
    last.columns = ["last_dlq", "last_code"]
    e = events.merge(last, left_on="loan_id", right_index=True, how="left")
    e = e.merge(losses[["loan_id", "loss"]], on="loan_id", how="left")
    e = e.merge(static[["loan_id", "state", "mi_pct"]], on="loan_id", how="left")
    code = e["last_code"].astype(str)
    dlq = pd.to_numeric(e["last_dlq"].astype(str).replace("RA", "99"), errors="coerce")
    liquidated = code.isin(default_codes) & e["loss"].notna()
    zero_loss = (code == "01") | (e["last_code"].isna() & (dlq <= 1))
    # dropped: note sales with no loss figure, loans removed from the data, and loans still delinquent at the end
    e = e[liquidated | zero_loss].copy()
    e["liquidated"] = liquidated[liquidated | zero_loss].astype(int)
    e["loss"] = np.where(e["liquidated"] == 1, e["loss"], 0.0)
    e["lgd"] = e["loss"] / e["start_upb"]
    return e


def add_features(e, hpi_monthly):
    e["hpa_12m"] = hpa_12m(hpi_monthly, e["state"].values, e["period"])
    e["judicial"] = e["state"].isin(judicial_states).astype(int)
    e["forbearance"] = ((e["period"] >= forbearance_start) & (e["period"] < forbearance_end)).astype(int)
    e["mi"] = (e["mi_pct"].fillna(0) > 0).astype(int)
    e["log_upb"] = np.log(e["start_upb"])
    e["crisis_vintage"] = e["source"].isin(["2005", "2006", "2007", "2008"]).astype(int)
    return e.dropna(subset=["current_ltv", "hpa_12m"])


def sflld_events(folder, years):
    parts = []
    for year in years:
        events = pd.read_parquet(os.path.join(folder, "model_data.parquet"),
                                 filters=[("vintage", "=", year), ("outcome", "=", 2)],
                                 columns=["loan_id", "period", "start_upb", "current_ltv"])
        panel = pd.read_parquet(os.path.join(folder, "sflld", "panel_" + str(year) + ".parquet"),
                                columns=["loan_id", "period", "dlq_status", "zero_balance_code"])
        losses = pd.read_parquet(os.path.join(folder, "sflld", "losses_" + str(year) + ".parquet"))
        static = pd.read_parquet(os.path.join(folder, "sflld", "static_" + str(year) + ".parquet"))
        part = resolve(events, panel, losses, static)
        part["source"] = str(year)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def stacr_events(folder, deal):
    data = model_data.build_stacr(folder, deal)
    events = data[data["outcome"] == 2][["loan_id", "period", "start_upb", "current_ltv"]]
    deal_folder = os.path.join(folder, "stacr", deal)
    panel = pd.read_parquet(os.path.join(deal_folder, "panel.parquet"),
                            columns=["loan_id", "period", "dlq_status", "zero_balance_code"])
    losses = pd.read_parquet(os.path.join(deal_folder, "losses.parquet"))
    static = pd.read_parquet(os.path.join(deal_folder, "static.parquet"))
    out = resolve(events, panel, losses, static)
    out["source"] = deal
    return out


def fit(e):
    liq = LogisticRegression(max_iter=2000)
    liq.fit(e[liq_features], e["liquidated"])
    sold = e[e["liquidated"] == 1]
    sev = LinearRegression()
    sev.fit(sold[sev_features], (sold["loss"] / sold["start_upb"]).clip(-0.5, 1.5))
    return {"liq": liq, "sev": sev}


def predict(fitted, e):
    p_liq = fitted["liq"].predict_proba(e[liq_features])[:, 1]
    severity = np.clip(fitted["sev"].predict(e[sev_features]), 0, 1)
    return p_liq * severity


def coefficients(fitted):
    liq = pd.Series(np.exp(fitted["liq"].coef_[0]), index=liq_features, name="liquidation odds per unit")
    sev = pd.Series(fitted["sev"].coef_, index=sev_features, name="severity change per unit")
    return pd.concat([liq, sev], axis=1).round(4)


def compare(e, lgd_hat):
    e = e.assign(model=lgd_hat, era=np.where(e["source"].isin(["2005", "2006", "2007", "2008"]), "crisis loans",
                                              np.where(e["source"].str.isnumeric(), "post-crisis loans", e["source"])))
    e["covid"] = np.where(e["forbearance"] == 1, "COVID", "normal")
    out = e.groupby(["era", "covid"]).agg(events=("lgd", "size"), actual_lgd=("lgd", "mean"), model_lgd=("model", "mean"),
                                          actual_liquidated=("liquidated", "mean"))
    return out.round(3)


if __name__ == "__main__":
    import sys
    folder = sys.argv[1]
    hpi_monthly = monthly_hpi(model_data.read_market(folder)[2])
    train = add_features(sflld_events(folder, model_data.vintages), hpi_monthly)
    test = add_features(stacr_events(folder, "2018-DNA1"), hpi_monthly)
    fitted = fit(train)
    with open(os.path.join(folder, "lgd_model.pkl"), "wb") as f:
        pickle.dump(fitted, f)
    print("Train (SFLLD samples)")
    print(compare(train, predict(fitted, train)).to_string())
    print()
    print("Test (2018-DNA1)")
    print(compare(test, predict(fitted, test)).to_string())
    print()
    print(coefficients(fitted).to_string())
