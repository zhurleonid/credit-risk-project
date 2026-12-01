import glob
import os
import re
import pandas as pd
from stacr_loader import read_month

deals = ["2017-DNA1", "2017-DNA2", "2017-DNA3", "2018-DNA1", "2018-DNA2", "2018-DNA3",
         "2019-DNA1", "2019-DNA2", "2019-DNA3", "2019-DNA4"]

classes = ["M-1", "M-2", "B-1", "B-2"]


def split_classes(text):
    out = {}
    for part in str(text).split("\n"):
        m = re.match(r"\s*([A-Z]+)-?([0-9A-Z]+)\s*:?\s*(.+)", part.strip())
        if m:
            out[m.group(1) + "-" + m.group(2)] = m.group(3).strip()
    return out


# returns None for text with no number, such as "Retained" for classes Freddie Mac kept
def to_number(text):
    digits = re.sub(r"[^0-9.]", "", text)
    return float(digits) if digits else None


def read_pricing(path):
    raw = pd.read_excel(path, header=None)
    labels = [str(v).strip() for v in raw[0]]
    # the class ratings sit on the unlabelled row under "Rating", which only names the agencies
    labels[labels.index("Rating") + 1] = "Class Rating"
    raw.index = labels
    raw.columns = [str(v).replace("STACR", "").strip() for v in raw.iloc[0]]
    rows = []
    for deal in deals:
        col = raw[deal]
        sizes = split_classes(col["Bond Issuance"])
        spreads = split_classes(col["Spread"])
        enhancement = split_classes(col["Initial Credit Enhancement"])
        ratings = split_classes(col["Class Rating"])
        ladder = ["A-H"] + classes
        for c in classes:
            above = ladder[ladder.index(c) - 1]
            rows.append({
                "deal": deal,
                "class": c,
                "closing_date": col["Closing Date"],
                "benchmark": str(col["Benchmark"]).strip(),
                "issued": to_number(sizes[c]) if c in sizes else None,
                "spread_bps": 100 * to_number(spreads[c]) if c in spreads else None,
                "attach": to_number(enhancement[c]) / 100 if c in enhancement else None,
                "detach": to_number(enhancement[above]) / 100 if above in enhancement else None,
                "rating": ratings.get(c),
            })
    return pd.DataFrame(rows)


def pool_stats(folder):
    files = glob.glob(os.path.join(folder, "issuance", "*_lld.txt"))
    files += glob.glob(os.path.join(folder, "stacr", "*", "*_lld.txt"))
    first = {}
    for path in sorted(files):
        prefix = os.path.basename(path)[:6]
        if prefix not in first:
            first[prefix] = path
    rows = []
    for prefix, path in first.items():
        loans = read_month(path)
        w = loans["upb_at_issuance"]
        rows.append({
            "deal": "20" + prefix[:2] + "-" + prefix[2:],
            "loans": len(loans),
            "pool_upb": w.sum(),
            "wa_fico": (loans["fico"] * w).sum() / w[loans["fico"].notna()].sum(),
            "wa_ltv": (loans["orig_ltv"] * w).sum() / w.sum(),
            "wa_dti": (loans["orig_dti"] * w).sum() / w[loans["orig_dti"].notna()].sum(),
            "wa_rate": (loans["orig_rate"] * w).sum() / w.sum(),
            "pct_fico_below_700": 100 * w[loans["fico"] < 700].sum() / w.sum(),
            "pct_dti_above_43": 100 * w[loans["orig_dti"] > 43].sum() / w.sum(),
            "pct_cashout_refi": 100 * w[loans["purpose"] == "C"].sum() / w.sum(),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import sys
    folder = sys.argv[1]
    pricing = read_pricing(os.path.join(folder, "stacr-pricing.xlsx"))
    pools = pool_stats(folder)
    table = pricing.merge(pools, on="deal", how="left")
    table.to_csv(os.path.join(folder, "deal_table.csv"), index=False)
    print(pools.round(2).to_string(index=False))
    print()
    print(table[["deal", "class", "attach", "detach", "spread_bps", "rating"]].to_string(index=False))
