# Implementation Plan

MF 772 final project: *From Mortgage-Level Default Risk to Structured Credit: Modeling and Trading GSE Credit Risk Transfer Securities*.

This plan turns the nine-step workflow in [Credit_Risk_Project_Proposal.pdf](Credit_Risk_Project_Proposal.pdf) into dated phases. Submission is due **9 December 2026**. Everything is implemented in Python.

## Decisions made so far

| Topic | Decision |
|---|---|
| Loan data | Freddie Mac Single-Family Loan-Level Dataset, **sample** version (50,000 loans per origination year) |
| CRT securities | STACR, to match the Freddie Mac loan data |
| Market data | Bloomberg, but coverage of CRT bonds is **not yet confirmed**; a fallback is defined in Phase 5 |
| Scope | The whole proposal, at moderate depth |
| Write-up format | Not decided yet (see Phase 6) |

## Timeline at a glance

| Phase | What | Dates | Proposal steps |
|---|---|---|---|
| 0 | Setup and gating checks | Nov 11–13 | – |
| 1 | Data and features | Nov 13–19 | 1–2 |
| 2 | Default and prepayment models | Nov 19–25 | 3–4 |
| 3 | Pool losses | Nov 25–Dec 1 | 5 |
| 4 | Tranches and stress tests | Dec 1–3 | 6, 9 |
| 5 | Relative value and backtest | Market data from Nov 11; analysis Dec 1–5 | 7–8 |
| 6 | Write-up | Dec 4–8 | – |

Thanksgiving (Nov 26) falls inside Phase 3. Phase 5 market-data collection runs in parallel with Phases 1–4 so it does not become a last-week surprise.

## Phase 0 — Setup and gating checks (Nov 11–13)

1. Register for the Freddie Mac Single-Family Loan-Level Dataset and download the sample files. Each year has an origination file and a monthly performance file.
2. Check Bloomberg CRT coverage. Try to pull monthly spread (or discount margin), price and spread duration for 10–20 STACR bonds across the capital structure. The result decides which version of Phase 5 we do.
3. Pick one real STACR deal. Take its attachment and detachment points and its reference-pool eligibility rules from the offering documents.

**Done when:** sample files are on disk, we know whether Bloomberg has bond-level history, and the tranche structure is written down.

## Phase 1 — Data and features (Nov 13–19)

1. **Vintages.** Use 2005–2008 (the only real housing stress in the data) plus 2013–2019 (the CRT era).
2. **Loan-month panel.** One row per loan per month, with a three-way outcome: active, prepaid, or defaulted.
3. **Default definition.** The first time a loan is 180 days delinquent, or a credit-related termination (short sale, REO). This mirrors the STACR credit-event idea.
4. **Macro data from FRED.** State-level FHFA house price index, state unemployment rate, and the 30-year mortgage rate.
5. **Derived variables.**
   - Current LTV: amortised balance divided by the home value updated with the house price index.
   - Refinancing incentive: the loan's note rate minus the current market mortgage rate.
   - Burnout: cumulative months the loan could have refinanced profitably but did not.
   - Loan age, FICO, DTI, and changes in house prices and unemployment.

**Done when:** a single cleaned panel file exists that the modeling code can load directly.

## Phase 2 — Default and prepayment models (Nov 19–25)

1. **Baseline model.** Multinomial logit on the loan-month panel. This is a discrete-time competing-hazards model in the spirit of Deng, Quigley and Van Order (2000): each month a loan can stay active, prepay, or default.
2. **Optional benchmark.** Gradient boosting, only if time allows.
3. **Validation.** Out-of-time, not a random split: train on earlier periods and test on later ones. Report AUC, calibration, and predicted versus actual default and prepayment rates by cohort.
4. **Loss severity (LGD).** A simple model from Freddie Mac's realised-loss fields, mainly as a function of current LTV.

**Done when:** given a loan and a macro path, we can produce monthly default probability, prepayment probability and loss severity.

## Phase 3 — Pool losses (Nov 25–Dec 1)

1. **Reference pool.** Draw loans from the sample that match the chosen deal's eligibility rules.
2. **Scenario paths.**
   - Deterministic stresses from the proposal: house prices −10% and −20%, unemployment +2 and +4 points, rates ±100–200 bps.
   - Simulated macro paths for a full loss distribution.
3. **Loss projection.** Run the loans forward month by month under each path and accumulate PD × LGD × EAD. Loans share the same macro path, and that is what creates default correlation, so no separate copula is needed.

**Done when:** we have a cumulative pool-loss number per deterministic scenario and a loss distribution from the simulated paths.

## Phase 4 — Tranches and stress tests (Dec 1–3)

1. Apply the tranche loss formula to each cumulative loss path:
   `tranche loss = min(max(pool loss − attachment, 0), detachment − attachment)`.
2. Report, by tranche:
   - expected loss;
   - probability of impairment;
   - sensitivity to house prices, unemployment and mortgage rates.

**Done when:** one table and a small set of charts compare subordinate, mezzanine and senior tranches under the same shocks.

## Phase 5 — Relative value and backtest (data from Nov 11; analysis Dec 1–5)

1. **Signal.** The model produces real-world expected losses, which will sit far below market spreads because market spreads include risk premia. So the signal is not the raw difference. It is the residual from regressing market spread on model risk across bonds, expressed as a z-score. Positive means cheap, negative means rich.
2. **Tests.**
   - Do large residuals mean-revert?
   - A paper portfolio that is long cheap bonds and short rich bonds, matched on spread duration.
   - Metrics from the proposal: average excess return, volatility, Sharpe ratio, maximum drawdown, hit rate, and performance under the Phase 3 stress scenarios.
3. **Fallback if Bloomberg has no bond-level history.** Use spreads at issuance or a public CRT index, and reduce this section to a signal study with no backtest.
4. **Caveats to state in the report.** Few bonds, monthly data, a short history, and shorting CRT bonds is not practical in reality.

**Done when:** signal series, backtest results (or the reduced signal study) and the caveats are ready for the write-up.

## Phase 6 — Write-up (Dec 4–8)

To be planned once the required format (report, presentation, or both) and any length limits are known. Keep one day of buffer before 9 December.

## Suggested split of work

| Person | Owns | Notes |
|---|---|---|
| A | Phases 1–2 | Data, features, models |
| B | Phases 3–4 | Can start against placeholder probabilities before Phase 2 finishes |
| C | Phase 0 Bloomberg check, Phase 5 | Then leads the write-up |

Names are not assigned yet.

## Open items

- Result of the Bloomberg coverage check (Phase 0).
- Which STACR deal to use as the stylised capital structure (Phase 0).
- Write-up format and length limits (Phase 6).
- Who takes which workstream.
