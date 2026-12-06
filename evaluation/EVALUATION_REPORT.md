# Evaluation of the credit-risk project: code, methodology and results

Branch `ethan-version`, commit `5ce5e8a`. Reviewed 6 December 2026.

**How this review was done.** I read the four scripts (718 lines), the README, PLAN.md, the proposal and every file in `results/`. I recomputed summary figures from the committed result tables and checked the tranche table against the Freddie Mac pricing sheet for five deals. I could not rerun the pipeline, because the raw Freddie Mac files and `data/clean/` are not in the repository. For the same reason I could not check the column positions used to read the raw files. No existing file was changed.

## 1. Summary

The pipeline is complete and compact. It goes from loan-level data to tranche cash flows for ten real deals and runs with four commands. The loan-level model ranks default risk well: the default AUC is 0.79 to 0.82 on loans it was not trained on, against 0.67 to 0.71 for a FICO and LTV model.

Three of the headline results do not hold up:

1. **The relative-value strategy does not beat the simple benchmarks.** Realized to November 2026 it earned 530 bp a year, against 586 bp for buying the highest spreads and 539 bp for buying everything. Fifteen of its 18 picks are the same tranches the highest-spread rule picks.
2. **Projected losses are too high.** On 2018-DNA1, run under the economy that actually happened, the model's cumulative loss is about three times the actual one (about 0.066% of the pool against 0.023%). The pricing step then gives half the weight to crisis-era loss severity. In that half, the baseline scenario writes off the B-2 tranche in all ten deals and 20% to 91% of B-1. In reality no B-1 has lost anything and B-2 losses are between 0% and 3.3%.
3. **The series labelled "actual" are reconstructions.** They use a different default definition from the model and scheduled balances in place of reported ones. This affects the validation chart and the backtest.

There are also two modelling problems that distort specific outputs: the interest-rate scenarios (section 3, E2) and the use of data from after each deal was issued (E3). Several items promised in the proposal are missing (section 4, W7).

For the write-up, the defensible framing is: the model ranks credit risk well, its loss levels are not calibrated to the post-crisis period, and the trading test is a small signal study with a negative result.

## 2. Strengths

- **The whole chain exists and is short.** Data cleaning, hazard model, loss severity, pool projection, waterfall and trading test fit in four scripts. Results are committed next to the code, so every figure can be traced.
- **A real competing-risks model.** One multinomial logit gives stay, prepay and default probabilities each month, as in Deng, Quigley and Van Order. The 10% down-sampling of non-events is offset with weights of 10 ([stage1_model.py:31-35](../stage1_model.py#L31-L35)), so the intercepts stay calibrated to the training data.
- **Training and projection build features the same way.** Macro variables are lagged one month in both, and the clips, age buckets and burnout threshold match ([data.py:80-92](../data.py#L80-L92), [stage2_3_losses.py:83-89](../stage2_3_losses.py#L83-L89)).
- **Honest benchmarks.** The model is compared with a FICO and LTV model and with constant rates, and tested on an actual STACR pool from a different data source.
- **Real deals, not a stylised structure.** The ten reference pools are used loan by loan. Attachment points, spreads, call dates and minimum credit enhancement are parsed from Freddie Mac's sheet. I checked the parse for 2017-DNA1, 2017-DNA3, 2018-DNA1, 2018-DNA3 and 2019-DNA4 and it is correct, including the exclusion of retained B-2 classes.
- **The waterfall goes beyond the proposal's formula.** It writes losses bottom-up, pays principal sequentially, applies three performance tests, and stops at the call date or the 10% clean-up call.
- **Severity uncertainty is shown, not hidden.** Every result is reported under both post-crisis and crisis severity.
- **Ranking within class.** The signal compares M-1 with M-1 and B-2 with B-2, which avoids comparing tranches with different risk premia.

## 3. Errors and inconsistencies

| # | Issue | Where | Importance |
|:--|:------------------------------------------|:------------------------|:-----------|
| E1 | "Actual" deal history uses a different default definition and scheduled balances | [data.py:123-152](../data.py#L123-L152) | High |
| E2 | Rate scenarios are driven by an uncapped burnout term in the default equation | [stage2_3_losses.py:104](../stage2_3_losses.py#L104) | High |
| E3 | The signal uses data from after each deal was issued | [stage1_model.py:64](../stage1_model.py#L64), [stage2_3_losses.py:25-31](../stage2_3_losses.py#L25-L31) | High |
| E4 | Severity is estimated on resolved defaults only | [data.py:99-106](../data.py#L99-L106) | Medium |
| E5 | Default reacts to unemployment after one month, but a 180-day default takes six | [data.py:80-82](../data.py#L80-L82) | Medium |
| E6 | One row of the severity table is wrong and two are in-sample by construction | [stage2_3_losses.py:199-200](../stage2_3_losses.py#L199-L200) | Low |
| E7 | Waterfall details: hard-coded triggers, no balance check | [stage2_3_losses.py:123-153](../stage2_3_losses.py#L123-L153) | Low to medium |
| E8 | `.venv` is committed; PLAN.md no longer describes the code | repository | Low |

### E1. The "actual" deal history is not measured the way the model is

The model counts a default in the first month a loan is 180 or more days delinquent and books the loss in that month ([data.py:75](../data.py#L75), [stage2_3_losses.py:101](../stage2_3_losses.py#L101)). The realized history counts a default only when the loan is removed with a default code, and books the loss at removal ([data.py:136](../data.py#L136), [data.py:147](../data.py#L147)).

Realized balances are also not reported balances. Each loan is assumed to follow its scheduled amortization from the issuance balance until its exit date ([data.py:138-139](../data.py#L138-L139)). Partial prepayments and modifications are ignored.

Consequences:

- The validation chart compares losses with different timing.
- In the realized waterfall, the delinquency test sees only liquidations. It cannot fail the way it would have when delinquencies jumped in 2020. I believe several STACR deals of these vintages failed that test in 2020 and 2021, which stops principal going to the M and B classes. This is from memory and should be checked against the trustee reports.
- The realized tranche lives in the backtest inherit both problems.

**Change:** the monthly files for 2018-DNA1 are already downloaded. Build its true history from them (reported balance, date of 180-day delinquency) and measure how far the reconstruction is off. Compare the rebuilt tranche balances with Freddie Mac's published tranche factors on one or two dates. Until then, label these series "reconstructed".

### E2. The rate scenarios are driven by an artifact

For 2018-DNA1, post-crisis severity:

| Scenario | Cumulative defaults, % of pool | Lifetime loss, % of pool | Annual default rate in month 150 |
|:--|--:|--:|--:|
| Baseline | 2.60 | 0.147 | 0.45% |
| Rates −100 bp | 3.82 | 0.207 | 1.25% |
| Rates −200 bp | 2.78 | 0.157 | 1.30% |
| Rates +100 bp | 2.12 | 0.121 | 0.12% |

A 100 bp fall in rates raises losses by 41%, a 200 bp fall raises them by 7%, and a rise in rates lowers them. For 2019-DNA3 all four rate shocks lower losses. The pattern has no economic reading.

The cause is in the default equation. A one standard deviation increase in refinancing incentive multiplies default odds by 1.41 and in burnout by 1.73 ([results/stage1_odds.csv](../results/stage1_odds.csv)). Burnout grows by one every month a loan is 50 bp in the money, with no cap ([stage2_3_losses.py:104](../stage2_3_losses.py#L104)). When rates fall, the default rate of the surviving loans therefore keeps climbing for the whole projection.

In the 2005–06 training loans, high burnout marked borrowers who could not refinance because they were underwater or had damaged credit. The coefficient is a selection effect. The projection treats it as the effect of a rate move.

The "severe" scenario includes a 100 bp rate cut, so it inherits the problem. Its loss (0.608%) is far above house prices −20% alone (0.327%) or unemployment +4 alone (0.205%).

**Change:** cap burnout (for example at 24 to 36 months). In the default equation, replace the current incentive with the spread at origination (note rate minus market rate when the loan was made), which does not move with the scenario. Then check that the rate scenarios have a consistent sign.

### E3. The signal uses information from after issuance

The hazard model is fit on the whole history of 2005–06 loans through 2026. Post-crisis severity is fit on losses of 2012–17 loans through 2026. The signal is dated at each deal's issuance, between 2017 and 2019. Most post-crisis losses happened after those dates, so the effect on severity is material. It is smaller for the hazard model, since most 2005–06 loans had ended by 2017.

**Change:** for each deal, fit both models only on loan-months before its cut-off date. A cheap version is one fit per issuance year.

### E4. Severity is estimated on resolved defaults only

A default enters the severity sample only if it ended in a liquidation with a recorded loss, or cured ([data.py:102-104](../data.py#L102-L104)). Loans still delinquent, modified or in foreclosure are dropped. Cures resolve in months and liquidations take years, so recent defaults in the sample are tilted towards zero loss. The post-crisis average of 5.3% (1,453 events) is probably too low.

**Change:** report how many defaults are dropped. Estimate on defaults that happened at least three or four years before the end of the data, or model the chance of liquidation and the loss given liquidation separately.

### E5. Default timing against the economy

Unemployment enters with a one-month lag, but the default event needs six missed payments. In [results/stage1_dna1_fit.png](../results/stage1_dna1_fit.png) the model's default rate peaks in April–May 2020 at about 3.6%. The actual rate peaks in September–October 2020 at about 17.7%.

**Change:** lag unemployment and house prices by about six months in the default equation, or test several lags.

### E6. Severity table

Line 199 sets the modeled severity to zero for forbearance-period defaults. Line 200 then overwrites every crisis-era default, including those. The "crisis, forbearance" row therefore shows a model value of 0.281 against an actual 0.052.

The "normal" rows for crisis and post-crisis compare a least-squares fit with the mean of its own sample (0.414 against 0.415, 0.052 against 0.053). They match by construction. The only out-of-sample row is 2018-DNA1 (0.046 against 0.049, 729 events).

### E7. Waterfall details

- The cumulative loss test (10 bp a year, capped at 1.3%) and the delinquency test (50%) are hard-coded for all ten deals ([stage2_3_losses.py:139-140](../stage2_3_losses.py#L139-L140)). They are not in the pricing sheet. Check them against each offering circular.
- The senior share uses the pool balance from before the month's write-down (lines 132 and 138).
- In a month where the loss exceeds the defaulted balance, tranche balances fall by more than the pool (line 141). Nothing checks that tranche balances sum to the pool balance.
- Modification losses are not modelled. As far as I know, these deals pass them to noteholders.

### E8. Repository

`.venv` is tracked (861 files) although `.gitignore` lists it. PLAN.md still describes one stylised deal, the simple tranche formula, a regression-residual signal and simulated paths. The code does none of these.

## 4. Weaknesses of the approach

**W1. Severity is a 50/50 mix that ignores the scenario.** Crisis severity averages 41.5% and post-crisis 5.3%, so pool losses differ by a factor of six in every scenario. Giving each half the weight means that "baseline economy with crisis severity" carries 35% of the total. That state combines house prices rising 3% a year with 2008-style losses on sale. It is what pushes modeled spreads for the junior classes above the market:

| Class | Market spread, bp | Modeled, bp | Post-crisis only | Crisis only |
|:--|--:|--:|--:|--:|
| M-1 | 83 | 5 | 0 | 8 |
| M-2 | 244 | 76 | 0 | 126 |
| B-1 | 403 | 449 | 3 | 1,169 |
| B-2 | 924 | 1,245 | 322 | 5,382 |

All seven B-2 tranches and five of ten B-1 tranches have a modeled loss above their market spread. A negative risk premium on every first-loss bond points to miscalibration, not to rich bonds.

**W2. Six states are too few for thin tranches.** The expected loss comes from three scenarios times two severities. Tranches 50 bp thick are close to all-or-nothing: B-2 is fully written off in 53% of the deal-states and M-1 has zero loss in 97%. The modeled M-1 spread is exactly zero for eight of ten deals. There are no simulated paths, no loss distribution and no probability of impairment. The 70/20/10 weights are subjective and untested.

**W3. The model is trained on 2005–06 loans only.** It ranks well but its levels do not transfer:

- 2018-DNA1 cumulative loss under the actual economy is about 0.066% against 0.023% actual. This is after losses in the forbearance window were set to zero with hindsight. The figures are read from the chart below; the script prints them but does not save them.
- Before 2020 the model's default rate is about 0.3% to 0.6% a year against roughly 0.05% to 0.25% actual. It then misses the 2020 spike. The overall ratio of 0.67 in `stage1_scores.csv` hides these offsetting errors.
- Prepayment in the 2020–21 refinancing wave peaks near 30% a year in the model against about 50% actual. The model's pool factor in November 2026 is about 0.26 against 0.15.
- Tranche lives are too long as a result. For the 2017 deals, M-2 lasts 6.4 years in the model's baseline and 4.0 years in the reconstruction.

![2018-DNA1 projected from issuance under the actual economy. The model keeps more of the pool outstanding, under-predicts the refinancing wave and accumulates about three times the loss.](../results/stage2_validation.png)

**W4. The 2007–08 test is not out-of-time.** Those loans live through the same calendar years as the training loans. It is a test across vintages, which is weaker than the plan's "train on earlier periods and test on later ones".

**W5. The backtest is one cross-section, and not a contemporaneous one.** Thirty-seven tranches priced over three years are ranked against each other. Average M-2 spreads were 307 bp in 2017, 202 bp in 2018 and 228 bp in 2019. "Cheap" therefore mostly means "issued when spreads were wide". The strategy picks nothing from 2018-DNA1, 2019-DNA3 or 2019-DNA4. Only two tranches have any realized loss, so nothing can be inferred statistically.

**W6. The signal is close to the spread itself.** It is the raw difference between market and modeled spread, not the regression residual in the plan. Within M-1 and M-2 its rank correlation with the spread is 0.98 and 0.95, and the picks are identical to the highest-spread picks. If only post-crisis severity is used, all 18 picks equal the highest-spread picks.

**W7. The return measure cannot support the proposal's metrics.** Return is spread minus write-downs per year of balance held, from issuance, with no prices. So there is no volatility, Sharpe ratio, drawdown, hit rate, mean-reversion test or long-short portfolio. Weighting by balance-years lets the long-lived B-2 tranches dominate every portfolio average.

**W8. The stress test is circular.** The same model produces the losses and chooses the picks. Even so, the result is mixed (section 5).

**W9. No automated checks.** There are no tests, and the validation figures are printed but not saved.

## 5. What the results support

| Stage | Result | Assessment |
|:----------------|:------------------------------|:------------------------------------------|
| 1. Hazard model | Default AUC 0.795, 0.794, 0.816 against 0.697, 0.705, 0.673 for FICO and LTV | Supported. The model ranks loans well across vintages and on a real pool. Levels are not supported (W3). |
| 2. Severity | 41.5% crisis, 5.3% post-crisis | The two regimes are real. The post-crisis figure is biased low (E4) and uses later data (E3). |
| 2. Pool losses | Baseline 0.11% to 0.19% (post-crisis severity), 0.66% to 1.16% (crisis) | Too high against the one validation available. House price and unemployment scenarios move in the right direction. Rate scenarios are unreliable (E2). |
| 3. Waterfall | Sequential pay with triggers and call | The mechanics are plausible. They have not been tied to actual tranche balances (E1, E7). |
| 4. Trading | Strategy 530 bp, highest spread 586 bp, everything 539 bp | Negative. See below. |

**The trading result in detail.** The strategy and the highest-spread rule differ in three picks each. The strategy swapped higher-spread B tranches for lower-spread ones. It did avoid 2017-DNA2 B-2, which lost 3.3%, but that loss is worth about 36 bp a year and the spread given up was far larger. The model did give its two highest B-2 loss estimates to the only two tranches that lost money. Part of that is structural: those two deals have no first-loss piece below B-2.

In the stress test, the highest-spread rule beats the strategy in 10 of 11 scenarios under post-crisis severity. Under crisis severity the strategy wins in 7 of 11. It is slightly worse in the severe scenario (−1,464 bp against −1,462 bp). Under crisis severity the baseline return is negative for every portfolio, which the realized 530 to 586 bp contradicts.

## 6. Suggested changes

PLAN.md gives 9 December as the deadline, so these are split by cost. They are suggestions only. I changed no code.

### Before submission

1. **Report stage 4 as it is.** State that the strategy did not beat the benchmarks, that 15 of 18 picks overlap, and that 37 tranches with two loss events is a signal study. A clear negative result is a valid finding for this project.
2. **Relabel the "actual" series** as reconstructed and state both default definitions (E1).
3. **Cap burnout and rerun**, or drop the rate cut from the "severe" scenario and flag the rate scenarios as unreliable (E2).
4. **Tie severity to the scenario**: post-crisis severity in the baseline, crisis severity only where house prices fall. Report how the picks change with the weights (W1, W6).
5. **Fix the two lines in the severity table** and mark which rows are in-sample (E6).
6. **Add the probability of impairment** by class from the weighted states, and save the validation figures to a file (W2, W9).
7. **State the caveats**: later data in the signal (E3), tranches priced at different dates (W5), no prices (W7).
8. **Remove `.venv` from the index and update PLAN.md** (E8).

### If time allows, or as stated future work

9. **Fit point-in-time.** For each deal use only data before its cut-off, and add post-crisis loans to the training set so the levels match the period (E3, W3).
10. **Build the true 2018-DNA1 history** from the monthly files and tie the waterfall to published tranche factors (E1).
11. **Simulate macro paths** (a few hundred, from history or a small vector autoregression) to get a loss distribution (W2).
12. **Use the plan's signal**: regress spread on modeled loss with class effects and a control for the market level on the pricing date, then rank the residuals (W5, W6).
13. **Improve timing**: lag the macro variables in the default equation, and book losses some months after the 180-day default (E5, E1).
14. **Split severity in two parts**: the chance a default ends in liquidation, and the loss if it does (E4).
15. **Check the triggers per deal** against the offering circulars, and add a toy-case test for the waterfall (E7, W9).

## 7. Not checked

- Column positions for the raw Freddie Mac loan files and the STACR files, and the sign of the expense fields. The loan-file positions match the published layout as I remember it. The STACR positions I could not confirm.
- The trigger terms of each deal.
- Any rerun of the pipeline. All figures here come from the committed files in `results/`, or are read from the committed charts where noted.
