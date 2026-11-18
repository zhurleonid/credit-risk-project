"""Project-wide paths and modeling choices."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_FREDDIE = ROOT / "data" / "raw" / "freddie"
RAW_MACRO = ROOT / "data" / "raw" / "macro"
PROCESSED = ROOT / "data" / "processed"

# Housing-crisis vintages through the CRT era, with no gap.
VINTAGES = list(range(2005, 2020))

# Same term range as the STACR 2019-DNA4 eligibility criteria.
MIN_TERM, MAX_TERM = 241, 360

# A loan counts as defaulted the first month it is 180+ days delinquent
# (status >= 6), is in REO, or leaves with a credit-related zero balance code.
D180_STATUS = 6
ZB_PREPAID = 1
ZB_CREDIT = (2, 3, 9, 15)  # third-party sale, short sale/charge-off, REO, whole-loan sale

# Forbearance rule: delinquency does not count as default while the servicer
# reports a forbearance plan or a disaster-related hardship (the COVID flag),
# or within this many months after the last such report. The grace period
# covers the gap before a payment deferral or modification is booked.
FORBEARANCE_GRACE_MONTHS = 3

# Loan-months left out of model estimation. Forbearance policy broke the
# usual link between unemployment and default in this window: unemployment
# rose by ten points and almost no one defaulted.
ESTIMATION_EXCLUDE = (202004, 202112)

# Months between origination and first payment (Freddie Mac does not
# disclose the origination date, so it is approximated).
ORIG_LAG_MONTHS = 2

# A loan is "in the money" to refinance when its rate exceeds the market
# rate by more than this many percentage points; used for burnout.
BURNOUT_THRESHOLD = 0.5
