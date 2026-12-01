import os
import pickle
import pandas as pd
import model_data
import hazard_model

# Applies the model trained on 2005-06 crisis loans to a STACR deal's actual loan history,
# month by month, and compares predicted with actual default and prepayment rates.

if __name__ == "__main__":
    import sys
    folder = sys.argv[1]
    deal = sys.argv[2] if len(sys.argv) > 2 else "2018-DNA1"
    with open(os.path.join(folder, "hazard_model.pkl"), "rb") as f:
        fitted = pickle.load(f)
    data = model_data.build_stacr(folder, deal)
    for c in hazard_model.base:
        data[c] = data[c].astype("float32")
    data = hazard_model.prepare(data)
    p = hazard_model.predict(fitted, data)
    monthly = hazard_model.by_month(data, p)
    monthly.to_csv(os.path.join(folder, "hazard_" + deal + "_by_month.csv"))
    hazard_model.plot(monthly, deal + " out of time", os.path.join(folder, "hazard_" + deal + ".png"))
    print(hazard_model.scores(data, p).round(4).to_string())
