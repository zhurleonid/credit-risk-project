"""End-to-end test of the panel builder on hand-made files in the Freddie Mac layout."""
import numpy as np
import pandas as pd
import pytest

from crt import freddie, panel


def orig_row(loan_id, term=360, ltv=80, rate=6.5, state="CA", first_payment=200603):
    r = dict.fromkeys(freddie.ORIG_COLS, "")
    r.update(fico=720, first_payment=first_payment, fthb="N", maturity=203602, mi_pct=0,
             units=1, occupancy="P", cltv=ltv, dti=35, orig_upb=200000, ltv=ltv,
             orig_rate=rate, channel="R", ppm="N", amort_type="FRM", state=state,
             property_type="SF", zip3="900", loan_id=loan_id, purpose="P",
             orig_term=term, num_borrowers=2, seller="OTHER", harp="N")
    return "|".join(str(r[c]) for c in freddie.ORIG_COLS)


def perf_row(loan_id, period, upb, dq="0", **kw):
    r = dict.fromkeys(freddie.PERF_COLS, "")
    r.update(loan_id=loan_id, period=period, upb=upb, delq_status=dq, current_rate=6.5, **kw)
    return "|".join(str(r[c]) for c in freddie.PERF_COLS)


def months(start, n):
    idx = panel.month_index(start) + np.arange(n)
    return [int(panel.from_month_index(i)) for i in idx]


@pytest.fixture
def built(tmp_path):
    origs = [orig_row("PREPAY"), orig_row("DEFAULT"), orig_row("ACTIVE", state="GU"),
             orig_row("SHORT15", term=180), orig_row("REPURCH"),
             orig_row("FORB_CURE"), orig_row("FORB_FAIL")]
    perf = []
    # Prepays in month 5.
    for i, p in enumerate(months(200603, 5)):
        last = i == 4
        perf.append(perf_row("PREPAY", p, 0 if last else 200000 - 200 * (i + 1),
                             zb_code="01" if last else "", zb_date=p if last else ""))
    # Goes delinquent, hits 180 days in month 8, REO disposition with a loss in month 14.
    dqs = ["0", "1", "2", "3", "4", "5", "5", "6", "7", "8", "RA", "RA", "RA", "RA"]
    for i, p in enumerate(months(200603, 14)):
        last = i == 13
        extra = dict(zb_code="09", zb_date=p, actual_loss=60000, zb_removal_upb=199000) if last else {}
        perf.append(perf_row("DEFAULT", p, 0 if last else 199000, dq=dqs[i], **extra))
    # Stays current for 12 months; property in a territory (falls back to national macro).
    for i, p in enumerate(months(200603, 12)):
        perf.append(perf_row("ACTIVE", p, 200000 - 200 * (i + 1)))
    # 15-year loan: excluded by the term filter.
    perf.append(perf_row("SHORT15", 200603, 199000))
    # Repurchased (code 96) in month 3: censored, not an event.
    for i, p in enumerate(months(200603, 3)):
        last = i == 2
        perf.append(perf_row("REPURCH", p, 0 if last else 199800,
                             zb_code="96" if last else "", zb_date=p if last else ""))

    # Forbearance: 8 months delinquent under a plan, then cured by a payment deferral.
    dqs = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "8", "0", "0"]
    for i, p in enumerate(months(200603, 12)):
        plan = dict(assistance_plan="F", disaster_delq="Y") if 1 <= i <= 8 else {}
        perf.append(perf_row("FORB_CURE", p, 199000, dq=dqs[i], **plan))
    # Forbearance ends after month 8 and the loan stays delinquent: default once
    # the 3-month grace period has passed (month 12).
    for i, p in enumerate(months(200603, 14)):
        plan = dict(assistance_plan="F") if 1 <= i <= 7 else {}
        perf.append(perf_row("FORB_FAIL", p, 199000, dq=str(i), **plan))

    (tmp_path / "sample_orig_2006.txt").write_text("\n".join(origs) + "\n")
    (tmp_path / "sample_perf_2006.txt").write_text("\n".join(perf) + "\n")

    periods = months(200501, 48)
    # House prices flat at 100 until 200606, then 80; market rate 6.5 then 5.5 from 200607.
    state = pd.DataFrame([
        dict(state=s, period=p, hpi=100.0 if p <= 200606 else 80.0, hpi_yoy=0.0,
             unemp=5.0, unemp_chg_12m=0.0)
        for s in ("CA", "US") for p in periods])
    national = pd.DataFrame(dict(period=periods,
                                 mortgage_rate=[6.5 if p <= 200606 else 5.5 for p in periods]))
    loans, pan = panel.build_vintage(2006, tmp_path, state, national)
    return loans.set_index("loan_id"), pan


def rows(pan, loan_id):
    return pan[pan.loan_id == loan_id].reset_index(drop=True)


def test_term_filter(built):
    loans, pan = built
    assert sorted(loans.index) == ["ACTIVE", "DEFAULT", "FORB_CURE", "FORB_FAIL",
                                   "PREPAY", "REPURCH"]
    assert "SHORT15" not in set(pan.loan_id)


def test_prepay(built):
    loans, pan = built
    r = rows(pan, "PREPAY")
    assert r.status.tolist() == [0, 0, 0, 0, 1]
    assert loans.loc["PREPAY", "event"] == 1
    assert loans.loc["PREPAY", "event_period"] == 200607
    assert loans.loc["PREPAY", "upb_at_event"] == 200000 - 800


def test_default_stops_at_d180_and_keeps_loss(built):
    loans, pan = built
    r = rows(pan, "DEFAULT")
    assert len(r) == 8 and r.status.tolist() == [0] * 7 + [2]
    assert r.dq_lag.tolist() == [0, 0, 1, 2, 3, 4, 5, 5]
    d = loans.loc["DEFAULT"]
    assert d.event == 2 and d.event_period == 200610
    assert d.zb_code == 9 and d.actual_loss == 60000 and d.zb_removal_upb == 199000


def test_censoring(built):
    loans, pan = built
    assert rows(pan, "ACTIVE").status.tolist() == [0] * 12
    assert rows(pan, "REPURCH").status.tolist() == [0, 0, 0]
    assert loans.loc["REPURCH", "event"] == 0 and loans.loc["REPURCH", "zb_code"] == 96


def test_forbearance_rule(built):
    loans, pan = built
    cure = rows(pan, "FORB_CURE")
    assert cure.status.tolist() == [0] * 12 and loans.loc["FORB_CURE", "event"] == 0
    assert cure.forbearance_lag.tolist() == [False] * 2 + [True] * 8 + [False] * 2
    fail = rows(pan, "FORB_FAIL")
    assert fail.status.tolist() == [0] * 11 + [2]
    assert loans.loc["FORB_FAIL", "event_period"] == 200702


def test_features(built):
    loans, pan = built
    r = rows(pan, "ACTIVE")
    assert r.age.tolist() == list(range(1, 13))
    assert not r.cur_ltv.isna().any()           # territory falls back to national series
    assert r.cur_ltv[0] == pytest.approx(80.0)  # original balance, flat prices
    # Month 5 (200607): balance 199,200 going in, prices down 20%.
    assert r.cur_ltv[4] == pytest.approx(80 * (199200 / 200000) / 0.8)
    assert r.refi_incentive.tolist() == pytest.approx([0] * 4 + [1.0] * 8)
    assert r.burnout.tolist() == [0] * 5 + list(range(1, 8))
    assert loans.loc["ACTIVE", "orig_period"] == 200601
    assert loans.loc["ACTIVE", "sato"] == pytest.approx(0.0)


def test_wrong_layout_fails_loudly(tmp_path):
    (tmp_path / "sample_orig_2006.txt").write_text("a|b|c\n")
    with pytest.raises(ValueError, match="columns"):
        freddie.load_orig(tmp_path, 2006)
