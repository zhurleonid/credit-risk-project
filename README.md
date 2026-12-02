# From Mortgage-Level Default Risk to Structured Credit

MF772 Credit Risk final project (BU, Fall 2026). Ross Cunningham, Ethan Davis, Leonid Zhuravlev.

We model when Freddie Mac mortgages prepay or default, project losses on the reference pools of ten STACR DNA deals (2017-DNA1 to 2019-DNA4), run those losses through each deal's waterfall, and compare the modeled risk with the spreads the tranches priced at.

## Run

```
python -m pip install -r requirements.txt
python data.py data
python stage1_model.py data
python stage2_3_losses.py data
python stage4_trading.py data
```

Results (tables and charts) go to `results/`. `data.py` takes about 10 minutes, the others a few minutes each.

| Script | What it does |
|---|---|
| `data.py` | Reads every raw file and writes clean tables to `data/clean/`: loan-month tables with model variables, default events for LGD, the ten issuance pools, each deal's actual history rebuilt from its latest file, and the tranche table |
| `stage1_model.py` | Competing risks model (multinomial logit: stay, prepay or default each month), trained on 2005–06 loans, tested on 2007–08, 2012–17 and 2018-DNA1, and benchmarked against a FICO + LTV model and constant rates |
| `stage2_3_losses.py` | LGD (regression on current LTV, crisis and post-crisis), pool projections for 150 months under 11 macro scenarios, 2018-DNA1 validation, and the STACR waterfall (write-downs bottom up, principal top down, three performance tests, call) |
| `stage4_trading.py` | Modeled spread for each tranche, the relative value signal, the realized backtest against benchmark strategies, and the strategy stress test |

## Data

The raw data is not in this repo (Freddie Mac's terms, and several GB). Put it in `data/`:

| File | Where to get it | Folder |
|---|---|---|
| SFLLD sample files 2005–2008 and 2012–2017 (`sample_orig_YYYY.txt`, `sample_perf_YYYY.txt`) | Freddie Mac Clarity, Single Family Loan Level Dataset | `data/sflld/` |
| Every monthly file of 2018-DNA1 | Clarity, CRT Data, Custom Download | `data/stacr/2018-DNA1/` |
| First monthly file of the other nine DNA deals | Same page | `data/issuance/` |
| Nov 2026 file of all ten deals | Same page | `data/latest/` |
| STACR pricing sheet (`stacr-pricing.xlsx`) | Freddie Mac STACR page | `data/` |
| `hpi_master.csv` | FHFA House Price Index datasets | `data/` |
| `MORTGAGE30US.csv`, `UNRATE.csv` | FRED | `data/` |

## Definitions

Default is the first month a loan is 180+ days delinquent or leaves through a default code. LGD is the eventual loss divided by the balance at that month, with cures counted as zero loss. Pool and tranche losses are shares of original balance.
