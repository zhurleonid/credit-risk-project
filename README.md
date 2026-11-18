# Credit Risk Project

MF 772 final project: modeling mortgage default and prepayment, pool losses, and STACR tranche risk. See [PLAN.md](PLAN.md) for the phases and [Credit_Risk_Project_Proposal.pdf](Credit_Risk_Project_Proposal.pdf) for the proposal.

## Setup

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Getting the data

Data files are not committed. Everything lives under `data/`, which is git-ignored.

1. **Freddie Mac sample files (manual, needs a free account).** Register for the Single-Family Loan-Level Dataset at <https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset>, sign in to Clarity, and download `sample_YYYY.zip` for 2005–2019. Put the zip files (or the extracted `.txt` files) in `data/raw/freddie/`.
2. **Macro data (automatic).** `.venv/bin/python -m crt.macro` downloads state house price indices, state unemployment rates and the 30-year mortgage rate from FRED. No API key is needed.

## Building the panel

```
.venv/bin/python -m crt.panel            # all vintages
.venv/bin/python -m crt.panel 2006 2007  # selected vintages
```

This writes, under `data/processed/`:

| File | Contents |
|---|---|
| `loans/YYYY.parquet` | One row per loan: origination fields, final outcome, realised loss fields |
| `panel/YYYY.parquet` | One row per loan per month up to the first event |
| `panel_summary.csv` | Default and prepayment rates per vintage, for a sanity check |

Load all vintages at once with `pd.read_parquet("data/processed/panel")`.

### Panel columns

| Column | Meaning |
|---|---|
| `status` | 0 = active, 1 = prepaid this month, 2 = defaulted this month |
| `age` | Months since first payment, starting at 1 |
| `upb_lag`, `rate_lag`, `dq_lag` | Balance, note rate and months delinquent at the end of the previous month |
| `forbearance_lag` | Loan was in forbearance or flagged for disaster hardship in the previous month |
| `modified` | Loan has been modified by this month |
| `cur_ltv` | Original LTV × (balance ÷ original balance) ÷ (state house price index now ÷ at origination) |
| `hpi_ratio`, `hpi_yoy` | State house price index relative to origination, and its 12-month change |
| `unemp`, `unemp_chg_12m` | State unemployment rate and its 12-month change, in percentage points |
| `mortgage_rate` | National 30-year mortgage rate |
| `refi_incentive` | Loan rate minus market rate, in percentage points |
| `burnout` | Number of earlier months with `refi_incentive` above 0.5 |

Static loan fields (FICO, DTI, original LTV, purpose, occupancy, state and so on) are in the loans table; join on `loan_id`.

### Definitions

- **Default:** the first month a loan is 180+ days delinquent, in REO, or removed with a credit-related zero balance code (third-party sale, short sale or charge-off, REO disposition, whole-loan sale).
- **Forbearance rule:** delinquency does not count as default in months where the servicer reports a forbearance plan or a disaster-related hardship (the flag used for COVID), or in the three months after the last such report. REO and credit-related removals always count. Without this rule, 70% of defaults in the 2013–2019 vintages fall in April 2020–December 2021 and almost none of them lead to a loss.
- **Prepayment:** zero balance code 01 with no earlier default.
- **Censored:** loans that are repurchased, moved into a reperforming-loan securitisation, or still active at the data cutoff end with status 0.
- **Origination month:** two months before the first payment date, because the dataset does not disclose the origination date.
- **Loan filter:** original term of 241–360 months, matching the STACR 2019-DNA4 eligibility rule.
- **Territories** (Puerto Rico, Guam, Virgin Islands) use national house price and unemployment series.

Thresholds are in [crt/config.py](crt/config.py). The tranche structure used in later phases is in [crt/deal.py](crt/deal.py).

## Models, pool losses and tranches

```
.venv/bin/python -m crt.model      # about 1 minute
.venv/bin/python -m crt.simulate   # about 2 minutes
```

`crt.model` fits two things and writes them to `models/`:

- **Hazard model:** a multinomial logit on loan-months with three outcomes (active, prepay, default). Features are in [crt/features.py](crt/features.py). It is tested three ways (forward in time with the split at the end of 2012 and of 2015, and on later vintages) and then fitted on all data for the simulator.
- **Severity model:** loss given default as a function of current LTV, mortgage insurance and the local house price trend, fitted on resolved defaults through 2019. Defaults that later cured or prepaid count as zero loss.

`crt.simulate` builds a reference pool from the sample using the STACR 2019-DNA4 eligibility rules as of September 2019, projects it for 120 months under each macro path, and allocates cumulative losses to the tranches. Scenario definitions are in [crt/scenarios.py](crt/scenarios.py).

| File in `results/` | Contents |
|---|---|
| `model_validation.csv` | AUC and predicted-to-actual event counts for each test, in and out of sample |
| `calibration_by_vintage.csv` | Actual versus predicted annual rates by origination year (later-vintage test) |
| `calibration_by_year_oot.csv` | Actual versus predicted annual rates by calendar year (forward-in-time test) |
| `calibration_by_year_final.csv` | The same for the final model, in sample |
| `model_coefficients.csv` | Final hazard model coefficients |
| `severity_by_ltv.csv`, `severity_by_regime.csv` | Actual versus modeled loss severity, by house price trend and by era |
| `pool_summary.csv` | Reference pool composition |
| `backtest_realised.csv` | Model run on the realised 2019–2026 macro path versus what happened |
| `scenario_pool.csv`, `scenario_tranches.csv` | Pool and tranche losses under the deterministic stress scenarios |
| `mc_paths.csv`, `mc_pool_distribution.csv`, `mc_tranches.csv` | 2,000 simulated macro paths: pool loss distribution, tranche expected loss and impairment probability |
| `mc_macro_summary.csv` | Distribution of the simulated house price, unemployment and rate paths |

## Visualizing results

```
.venv/bin/python -m crt.visualize
```

This reads the tables in `results/` and writes seven charts to `figures/`. Rerun it after `crt.model` or `crt.simulate` to refresh them.

| Figure | Shows | Source table |
|---|---|---|
| `1_calibration_by_vintage.png` | Actual versus modeled default and prepayment rates by origination year | `calibration_by_vintage.csv` |
| `2_scenario_pool_losses.png` | Pool loss under each stress scenario, with tranche attachment points | `scenario_pool.csv` |
| `3_pool_loss_distribution.png` | Distribution of pool loss across simulated macro paths | `mc_paths.csv` |
| `4_tranche_losses_by_scenario.png` | Share of each tranche lost under each scenario | `scenario_tranches.csv` |
| `5_tranche_risk.png` | Expected loss and probability of any loss per tranche | `mc_tranches.csv` |
| `6_loss_severity.png` | Loss severity by current LTV and house price trend, data versus model | `severity_by_ltv.csv` |
| `7_calibration_out_of_time.png` | Actual versus modeled rates by calendar year, model fitted through 2012 | `calibration_by_year_oot.csv` |

Chart code and styling are in [crt/visualize.py](crt/visualize.py).

### Modeling choices and limits

- **No delinquency state in the hazard model.** Lagged delinquency would predict default far better, but the simulator would then have to simulate delinquency transitions. The model uses only loan characteristics, age and macro conditions.
- **April 2020–December 2021 is left out of estimation and testing.** Including it makes unemployment look harmless, because unemployment rose ten points and forbearance prevented defaults.
- **Underwriting regime.** Loans made before 2009 default about 2.5 times as often as later loans with the same recorded characteristics. The model has an indicator for this; without it, post-crisis defaults are over-predicted twofold.
- **Stability over time is limited.** Fitted on months through 2012, the model predicts 1.34 times the actual defaults and 1.58 times the actual prepayments from 2013 on. With the split at the end of 2015 the ratios are 0.82 and 0.86. Prepayment on old, burned-out crisis loans is the worst case. The model ranks loans well (default AUC 0.79–0.83 out of sample) but its level depends on the estimation window.
- **Losses are still overstated in benign conditions.** The backtest projects a 0.21% pool loss for October 2019–June 2026 against 0.01% realised. Reasons: the realised path includes the COVID unemployment spike and the model has no forbearance; and many recent defaults are not yet resolved, so the realised figure is understated.
- **Population.** Estimation includes relief-refinance loans and loans with mortgage insurance, which the reference deal excludes.
- **Static tranche allocation.** Tranches are written down against fixed attachment points. The real deal pays down senior tranches from prepayments, which changes the credit enhancement over time.
- **Loss timing.** Losses are recognised 14 months after default (the median in the data) and only up to the October 2029 early redemption date.
- **Macro paths.** Simulated paths come from a quarterly VAR(2) on national house price growth and the logs of unemployment and the mortgage rate, estimated on 1991 to the projection start only, with resampled historical shocks. Every state follows the national path from its own starting level. The simulated house price tail is thinner than 2007–2011: the 1st-percentile trough is −11% and only 3 of 2,000 paths fall 20% or more, so the deterministic −20% scenario sits at the far edge of the simulated range.

## Tests

```
.venv/bin/python -m pytest
```

The tests build a panel from small hand-made files in the Freddie Mac layout, so they run without the real data.
