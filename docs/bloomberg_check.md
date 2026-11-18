# Bloomberg CRT coverage check

Goal: find out whether the university terminal has monthly history for STACR bonds. The answer decides whether Phase 5 is a full backtest or a reduced signal study.

## What to try

Start with the four STACR 2019-DNA4 notes (144A CUSIPs from the offering document). Load each as `<CUSIP> Mtge`.

| Class | CUSIP | Position in structure (% of pool) |
|---|---|---|
| M-1 | 35565AAA8 | 3.00–4.00 |
| M-2 | 35565AAH3 | 1.10–3.00 |
| B-1 | 35565ABD1 | 0.60–1.10 |
| B-2 | 35565ABE9 | 0.10–0.60 |

For each bond, check whether these have **history** back to issuance (October 2019), not just a current value:

1. Price (`PX_LAST`).
2. Discount margin or spread to the floating benchmark. Use `FLDS` on the bond to find the field name.
3. Spread duration or weighted average life. Also via `FLDS`.
4. Current factor or outstanding balance, to see paydowns and write-downs.

If these four work, repeat for 10–20 more bonds from other STACR DNA deals (2017–2021) so the cross-section is large enough for a relative-value regression. The pricing page at <https://capitalmarkets.freddiemac.com/crt/securities/pricing> lists the deals.

## Record the result here

| Question | Answer |
|---|---|
| Price history available? | |
| Spread or discount margin history available? | |
| Earliest date with data | |
| Number of bonds with usable history | |
| Can it be exported to Excel (`BDH`)? | |

## If coverage is missing

Fall back to spreads at issuance from the Freddie Mac pricing page above, or a public CRT index, and drop the backtest.
