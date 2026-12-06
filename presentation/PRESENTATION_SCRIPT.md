# Presentation script: From mortgage defaults to structured credit

MF772 Credit Risk final project, 9 December 2026. Ross Cunningham, Ethan Davis, Leonid Zhuravlev.

This script goes with `MF772_Final_Presentation.pptx` (10 slides). It is about 1540 words, which is 12 to 13 minutes at a normal speaking pace. The same text is in the speaker notes of each slide.

| Slide | Title | Time |
|--:|:--|--:|
| 1 | From mortgage defaults to structured credit | 0:45 |
| 2 | How a STACR deal works, and what we built | 1:15 |
| 3 | The loan model ranks default risk well on unseen loans | 1:30 |
| 4 | On a real 2018 pool, ranking holds but levels miss | 1:15 |
| 5 | Two severity regimes; projected losses run 3× actual | 1:15 |
| 6 | Severity regime moves losses more than any macro shock | 1:10 |
| 7 | The waterfall puts losses in B-2 and B-1, not in M-1 | 1:10 |
| 8 | Mezzanine pays above modeled loss; junior pays below | 1:15 |
| 9 | The signal mirrors naive carry and did not beat it | 1:20 |
| 10 | What holds, what limits it, and what comes next | 1:15 |

## Slide 1. From mortgage defaults to structured credit (0:45)

Good afternoon. We are Ross, Ethan and Leonid. Our project follows credit risk from a single mortgage up to a traded bond. The bonds are Freddie Mac's STACR notes, which pass the credit losses of a mortgage pool to investors.

We asked two questions. Can a loan-level model predict defaults and losses on these pools? And can that model tell us which bonds are cheap?

Three numbers give the short answer. The loan model ranks default risk well: an AUC of 0.80 on loans it never saw, against 0.69 for a FICO and LTV screen. The safest traded class, M-1, pays 83 basis points for a modeled loss of 5. And our trading signal earned 530 basis points a year, against 586 for simply buying the highest spreads.

So the model works at the loan level, its loss levels run high, and the trading signal did not beat carry.

## Slide 2. How a STACR deal works, and what we built (1:15)

Here is how a deal works, using 2018-DNA1. The reference pool is about 35 billion dollars of Freddie Mac loans. Freddie keeps the senior 96 percent. Below it sit four thin classes. Losses are written off from the bottom up, so B-2 is hit first. Principal is paid from the top down. Three performance tests decide whether prepayments reach the lower classes, and Freddie can call the notes after ten years or at a ten percent pool factor.

All our data is public: Freddie Mac loan files for training, the loan files of ten STACR deals, Freddie's pricing sheet for tranche terms and spreads, and house prices, mortgage rates and unemployment.

The work has four stages, and each feeds the next: a loan model, pool losses, tranche losses, and relative value. The rest of the talk follows that order.

## Slide 3. The loan model ranks default risk well on unseen loans (1:30)

Stage one is the loan model. Each month a loan can stay, prepay or default, where default means the first month it is 180 days delinquent. One multinomial logit gives all three probabilities. We trained it on loans originated in 2005 and 2006.

The table shows how the odds change for a one standard deviation move in each driver. Current loan-to-value, marked to state house prices, is the strongest: it doubles default odds and cuts prepayment. FICO works the other way.

The chart is the test. On 2007–08 loans, on 2012–17 loans and on the 2018-DNA1 pool, default AUC is about 0.80, against about 0.70 for a model with only FICO and LTV. The level of defaults is also close on the first two sets.

One caution. Burnout and refinancing incentive both raise default odds. In 2005–06 the borrowers who did not refinance were the ones who could not. That is selection, and it matters later for our rate scenarios.

## Slide 4. On a real 2018 pool, ranking holds but levels miss (1:15)

This is the hardest test: a real STACR pool, from a different data source, twelve years after the training loans. The ranking holds, with an AUC of 0.82. The levels and the timing do not.

On the left, actual 180-day defaults spike to about 18 percent annualized in autumn 2020, when loans in COVID forbearance reached six missed payments. The model reacts in spring 2020, because unemployment enters with a one-month lag, and it peaks below 4 percent.

On the right, the model sees the 2020–21 refinancing wave, but only about half of it: 30 percent a year against about 50. So in the model the pool pays down more slowly than it really did, which leaves more balance exposed to loss. Before 2020 the model also predicts more defaults than occurred.

Keep this in mind for the next stages: good ranking, levels too high.

## Slide 5. Two severity regimes; projected losses run 3× actual (1:15)

Stage two turns defaults into losses. Loss given default is a straight line in current LTV, fitted separately for two regimes. Crisis-era loans lost 42 percent of their balance when they defaulted. Post-crisis loans lost 5 percent, with cures counted as zero loss. On 2018-DNA1, which was not used in the fit, we predict 4.6 percent against 4.9 actual.

Then the validation. We project 2018-DNA1 from issuance using the economy that actually happened. Cumulative loss to November 2026 is about 0.07 percent of the pool in the model, against about 0.02 percent in the history. That is roughly three times too high, mostly from early defaults that the model overpredicts.

Two caveats. The history is rebuilt from the latest loan file, with defaults counted at liquidation, so its timing differs from the model's. And severity is fitted on resolved defaults only, so the 5 percent is probably low.

## Slide 6. Severity regime moves losses more than any macro shock (1:10)

We then project each pool for 150 months under macro scenarios. The baseline has house prices rising 3 percent a year. The adverse case adds a 10 percent fall in house prices and two points of unemployment. The severe case doubles both and cuts rates by 100 basis points.

The charts show 2018-DNA1, and the table shows the range across all ten deals. Under post-crisis severity, lifetime loss goes from about 0.15 percent in the baseline to 0.6 percent in the severe case. Under crisis severity every number is five to six times larger. So the choice of severity regime moves losses more than any macro shock.

Post-crisis loans have never been through a fall in house prices, so we do not know which regime applies, and we show both.

One warning: our pure rate scenarios are not reliable. A 100 basis point cut raises losses by 41 percent through the burnout term, and the severe case includes that cut.

## Slide 7. The waterfall puts losses in B-2 and B-1, not in M-1 (1:10)

Stage three runs those pool losses through each deal's waterfall. The three panels show the remaining balance of each class of 2018-DNA1: the rebuilt history, our baseline, and the worst case. In the history, M-1 is paid off by early 2020 and M-2 by late 2022, and only a few percent of B-2 is written down.

The table gives the loss to call across all ten deals. With post-crisis severity, M-1 and M-2 never lose, and B-2 loses 4 to 28 percent in the baseline. With crisis severity, B-2 is wiped out in every scenario, including the baseline, and M-1 loses only in the severe case.

Now compare with what happened. To November 2026, no M or B-1 tranche has lost anything, and only two B-2 tranches have, about 3 percent each. So the crisis-severity baseline is already contradicted by seven to ten years of data.

## Slide 8. Mezzanine pays above modeled loss; junior pays below (1:15)

Stage four compares the model with the market. For each tranche we compute a modeled spread: the expected loss per year, weighting the baseline 70 percent, adverse 20 and severe 10, and the two severity regimes half each.

The scatter plots that against the spread at issuance for the 37 tradable tranches. Points above the diagonal pay more than their modeled loss. The mezzanine classes are far above it. M-1 pays 83 basis points for 5 of modeled loss, and in eight of ten deals its modeled loss is exactly zero. That spread is a premium for tail risk, not for expected loss.

The junior classes are the opposite. All seven B-2 tranches and five of ten B-1 have a modeled loss above their spread. We do not read that as the market being wrong. With post-crisis severity alone, B-2 modeled loss is 322 basis points against a spread of 924. The market priced close to the post-crisis regime, and so far it has been right.

## Slide 9. The signal mirrors naive carry and did not beat it (1:20)

Can we trade on it? Our signal is market spread minus modeled spread, and we buy the top half of each class by that signal. We compare it with naive carry, which buys the top half by spread alone, and with buying everything. Return is spread earned minus write-downs, per year of balance held.

From issuance to November 2026, our strategy earned 530 basis points a year, naive carry 586, and buying everything 539. So the signal lost to both. The reason is simple: 15 of our 18 picks are the same bonds that carry picks. The signal did avoid the one carry pick that took a loss, the 2017-DNA2 B-2, but it gave up more spread elsewhere.

The stress table gives the model's own view. With post-crisis severity, carry is ahead in 10 of 11 scenarios. With crisis severity, the signal is ahead in 7 of 11, but not in the severe case. And the same model picks the bonds and scores them, so this is not an independent test.

## Slide 10. What holds, what limits it, and what comes next (1:15)

To conclude. Three things hold. The loan model ranks default risk well, across vintages and on a real pool. Severity has two clear regimes, and the post-crisis estimate held out of sample. And mezzanine spreads pay for tail risk rather than expected loss.

Three things limit the results. Loss levels are about three times too high on the one pool we can check. The models were fitted on data through 2026, while the deals were priced in 2017 to 2019, so the signal has some hindsight. And 37 tranches priced over three years, with two loss events, cannot support a statistical claim about the strategy.

Next, we would fit the models point-in-time with post-crisis loans included, cap the burnout term and lag the macro drivers, tie severity to the scenario instead of a fixed half-and-half mix, and move from issuance spreads to secondary prices.

Thank you. We are happy to take questions.
