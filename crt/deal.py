"""Stylised capital structure taken from Freddie Mac STACR REMIC Trust 2019-DNA4.

Source: Private Placement Memorandum, Table 3 "Classes of Reference Tranches"
and the glossary definitions of "Eligibility Criteria" and "Credit Event".
https://capitalmarkets.freddiemac.com/crt/docs/legal-documents/stacr/series-2019-dna4/stacr_2019_dna4_ppm_final.pdf

Attachment and detachment points are percentages of the cut-off date
reference pool balance. The A/B sub-classes (M-2A/M-2B, B-1A/B-1B, B-2A/B-2B)
are merged into their exchangeable parent classes.
"""
from dataclasses import dataclass

DEAL_NAME = "STACR 2019-DNA4"
CLOSING_DATE = "2019-10-22"
MATURITY = "2049-10"
POOL_BALANCE = 20_549_909_172  # sum of all reference tranche notionals, USD


@dataclass(frozen=True)
class Tranche:
    name: str
    attach: float  # percent of pool
    detach: float  # percent of pool
    sold: bool     # False = retained in full by Freddie Mac
    cusip: str | None = None


TRANCHES = [
    Tranche("B-3H", 0.00, 0.10, sold=False),
    Tranche("B-2", 0.10, 0.60, sold=True, cusip="35565ABE9"),
    Tranche("B-1", 0.60, 1.10, sold=True, cusip="35565ABD1"),
    Tranche("M-2", 1.10, 3.00, sold=True, cusip="35565AAH3"),
    Tranche("M-1", 3.00, 4.00, sold=True, cusip="35565AAA8"),
    Tranche("A-H", 4.00, 100.00, sold=False),
]

# Reference-pool eligibility rules that can be checked with the loan-level
# dataset. The deal also requires: securitised Jan-Mar 2019, originated on or
# after 1 Jan 2015, never 30+ days delinquent, no mortgage insurance, no
# relief-refinance loans.
ELIGIBILITY = {
    "orig_term_min": 241,
    "orig_term_max": 360,
    "ltv_gt": 60,
    "ltv_le": 80,
    "cltv_le": 97,
    "mi_pct": 0,
}

# This is an actual-loss deal. A credit event is a short sale, a sale of a
# seriously delinquent note, a third-party foreclosure sale, an REO
# disposition or a charge-off. Tranches are written down by realised losses,
# not by a fixed severity applied at 180 days delinquent.
LOSS_BASIS = "actual"
