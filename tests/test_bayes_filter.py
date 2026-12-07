import pytest

from bayes_recovery.bayes_filter import (BayesFilterParams, Probe, fit_bayes_filter, next_call_success,
                                         recovery_rates, transient_belief)
from bayes_recovery.tool_status import ERROR_CATEGORIES, tool_group

TABLE1 = {"T": {e: 0.0 for e in ERROR_CATEGORIES}, "P": {e: 0.0 for e in ERROR_CATEGORIES}}
TABLE1["T"].update(timeout=0.65, server=0.35)
TABLE1["P"].update(timeout=0.35, server=0.65)


def params(q=0.7, prior=0.5):
    return BayesFilterParams(prior_transient=prior, likelihood=TABLE1, recovery_rate=[q, q],
                             recovery_counts={}, num_probes=0)


def test_worked_example_of_the_paper():
    # pi = 0.5, L_T(Timeout) = 0.65, L_P(Timeout) = 0.35: a first Timeout gives b_1 = 0.65 (Sect. 4.2).
    assert transient_belief(params(), "tool", ["timeout"]) == pytest.approx(0.65)
    # A failed re-call with q_g = 0.7 and the same error lowers the belief to about 0.51.
    b2 = 0.65 * 0.3 * 0.65 / (0.65 * 0.3 * 0.65 + 0.35 * 0.35)
    assert transient_belief(params(), "tool", ["timeout", "timeout"]) == pytest.approx(b2)
    assert round(b2, 2) == 0.51


def test_variants_of_the_belief():
    errors = ["timeout", "timeout", "server"]
    assert transient_belief(params(), "t", errors, use_errors=False) == 0.5                    # prior only
    assert transient_belief(params(), "t", errors, history_length=1) == pytest.approx(0.65)   # first error only
    # Without the (1 - q_g) factor, two Timeouts count as two identical observations.
    without = transient_belief(params(), "t", errors[:2], recovery_transition=False)
    assert without == pytest.approx(0.65 ** 2 / (0.65 ** 2 + 0.35 ** 2))
    assert transient_belief(params(), "t", errors[:2]) < without


def test_next_call_success_is_q_times_belief():
    p = params(q=0.3)
    assert next_call_success(p, "t", 0.5) == pytest.approx(0.15)


def test_fit_estimates_prior_likelihood_and_recovery_rates():
    probes = [
        Probe("a", "S0", 0, "x", tool_group("x"), True, ["timeout", "timeout"], True),   # recovered on 2nd re-call
        Probe("a", "S1", 0, "x", tool_group("x"), False, ["server", "server", "timeout"], False),
        Probe("b", "S0", 0, "y", tool_group("y"), True, ["server"], False),              # censored
    ]
    fitted = fit_bayes_filter(probes, kappa=6)
    assert fitted.prior_transient == pytest.approx((2 + 1) / (3 + 2))                           # Eq. (1)
    assert fitted.likelihood["T"]["timeout"] == pytest.approx((2 + 1) / (3 + 6))                # Eq. (2)
    assert fitted.likelihood["P"]["server"] == pytest.approx((2 + 1) / (3 + 6))
    for state in "TP":
        assert sum(fitted.likelihood[state].values()) == pytest.approx(1)
    # Transient probe "a" had two observed re-calls (fail, then success); "b" none.
    assert fitted.recovery_counts["all"] == [1, 2]
    pooled = (1 + 1) / (2 + 2)
    g = tool_group("x")
    assert fitted.recovery_rate[g] == pytest.approx((1 + 6 * pooled) / (2 + 6))                # Eq. (3)
    assert fitted.recovery_rate[1 - g] == pytest.approx(pooled)


def test_recovery_smoothing_strength():
    counts = {"all": [30, 100], "0": [5, 50], "1": [25, 50]}
    pooled = 31 / 102
    assert recovery_rates(counts, 0) == pytest.approx([0.1, 0.5])                               # no shrinkage
    assert recovery_rates(counts, 60) == pytest.approx([(5 + 60 * pooled) / 110, (25 + 60 * pooled) / 110])
