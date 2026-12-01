# From Mortgage-Level Default Risk to Structured Credit

MF772 Credit Risk final project (BU, Fall 2026). Ross Cunningham, Ethan Davis, Leonid Zhuravlev.

We model default and prepayment on Freddie Mac loans, project losses on the reference pools of ten STACR DNA deals (2017-DNA1 to 2019-DNA4), push those losses through the tranche structure, and compare the modeled risk with the spreads the tranches priced at.

## Status

| Step | Status |
|---|---|
| 1 to 4. Data, variables, competing risks model, in and out of sample tests | Done |
| 5. Pool loss projection and stress scenarios | Done |
| 6. Tranche loss allocation | Done |
| 7. Modeled risk against market spreads | Done |
| 8. Relative value signal and backtest | Done |
| 9. Stress tests on tranches and strategy | Done |

## Setup

```
python -m pip install -r requirements.txt
```

The raw data is not in this repo. Freddie Mac's terms do not allow us to redistribute it, and the files are several GB. Everyone downloads their own copy into `data/`:

| File | Where | Put it in |
|---|---|---|
| STACR 2018-DNA1 monthly loan files, Feb 2018 to latest | Freddie Mac Clarity, CRT Data, Custom Download, deal 2018-DNA1 | `data/stacr/2018-DNA1/` |
| First monthly file of the other nine DNA deals | Same page, one deal at a time | `data/issuance/` |
| Latest monthly file (Nov 2026) of all 10 DNA deals | Same Custom Download page, one deal at a time, start and end period both Nov 2026 | `data/latest/` |
| SFLLD sample files 2005 to 2008 and 2012 to 2017 | Clarity, Single Family Loan Level Dataset | `data/sflld/` (unzipped) |
| FHFA HPI master file | fhfa.gov, House Price Index datasets | `data/hpi_master.csv` |

`data/MORTGAGE30US.csv`, `data/UNRATE.csv`, `data/stacr-pricing.xlsx` and `data/deal_table.csv` are small public files and are committed.

## Run order

Run everything from the repo root.

```
python stacr_loader.py data/stacr/2018-DNA1
python sflld_loader.py data/sflld
python sflld_loader.py data/sflld 2012 2013 2014 2015 2016 2017
python deal_table.py data
python model_data.py data
python hazard_model.py data
python validate_stacr.py data 2018-DNA1
python lgd_model.py data
python validate_pool.py data 2018-DNA1
python project_pool.py data
python tranche_waterfall.py data
python benchmark_models.py data
python realized_deals.py data
python relative_value.py data
```

The loaders take a few minutes each and `project_pool.py` takes about 15 to 20 minutes. Everything else is quick.

## Scripts

| Script | What it does |
|---|---|
| `stacr_loader.py` | Reads STACR loan files into a loan panel and rebuilds actual losses |
| `sflld_loader.py` | Same for the SFLLD samples |
| `deal_table.py` | Tranche attach and detach points, spreads and ratings for the 40 tranches, plus pool statistics |
| `model_data.py` | Loan-month table: borrower, loan, house price and rate variables, and the monthly outcome |
| `hazard_model.py` | Competing risks model of default and prepayment (multinomial logit), trained on 2005 to 2006 loans |
| `validate_stacr.py` | Tests the hazard model on 2018-DNA1 |
| `lgd_model.py` | Loss given default, as the chance of liquidation times the loss if liquidated |
| `project_pool.py` | Projects each deal's pool for 150 months under 11 macro scenarios |
| `validate_pool.py` | Projects 2018-DNA1 under the macro path that actually happened and compares it with the real pool |
| `benchmark_models.py` | Compares the hazard model with a FICO and LTV only model and with constant historical rates |
| `realized_deals.py` | Rebuilds each deal's actual pool history from its latest monthly file and runs it through the waterfall |
| `relative_value.py` | Modeled spread per tranche, relative value signal, realized backtest against benchmark strategies, and the strategy stress test |
| `tranche_waterfall.py` | Runs each pool path through the STACR waterfall (loss write-downs, principal tests, call and maturity) to get each tranche's loss and life |

## Key outputs (written to `data/`)

| File | Contents |
|---|---|
| `pool_paths.csv` | One row per deal, scenario and month: balance, prepayments, defaults and losses. Input for the tranche stage. |
| `pool_loss_by_scenario_post-crisis.csv`, `pool_loss_by_scenario_crisis.csv` | Lifetime pool loss by deal and scenario under each severity assumption |
| `tranche_losses.csv` | One row per deal, scenario, severity case and class: loss to call and to maturity, average life, loss per year in bp |
| `tranche_paths.csv` | Monthly balance, principal and write-down for every class (large, not committed, rebuilt in seconds) |
| `benchmark_models.csv` | Model benchmark: AUC, tracking error and default level for each model and test set |
| `rv_signal.csv` | Each tranche's spread, modeled spread, relative value and picks |
| `rv_backtest.csv`, `rv_stress_test.csv` | Strategy returns, realized and under each scenario |
| `deal_table.csv` | Tranche structure and issuance spreads |
| `hazard_*.png`, `pool_*.png` | Validation and scenario charts |

## Definitions

Default is the first month a loan is 180 or more days delinquent, or leaves the pool through a default exit code. Loss given default is the eventual loss divided by the balance at that month, with cures counted as zero loss. All losses are reported as a share of the original pool balance.
