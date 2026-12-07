import pytest

from bayes_recovery.bayes_filter import BayesFilterParams
from bayes_recovery.recovery_policy import BayesRecoveryPolicy, ForcedAction, VARIANTS
from bayes_recovery.tool_status import ERROR_CATEGORIES

LIKELIHOOD = {"T": {e: 1e-3 for e in ERROR_CATEGORIES}, "P": {e: 1e-3 for e in ERROR_CATEGORIES}}
LIKELIHOOD["T"].update(timeout=0.65, server=0.35)
LIKELIHOOD["P"].update(timeout=0.35, server=0.65)
FILTER = BayesFilterParams(0.5, LIKELIHOOD, [0.7, 0.7], {"all": [7, 10], "0": [7, 10], "1": [7, 10]}, 0)


class FixedRates:
    """Completion rates of the illustration in Sect. 4.4 (subscripts g, r omitted)."""
    RATES = {("T", "retry"): 0.85, ("P", "retry"): 0.15, ("T", "alternative"): 0.55, ("P", "alternative"): 0.60}

    def rate(self, state, action, context, smoothing=16, conditional=True):
        return self.RATES[state, action]


class FakeAgent:
    def __init__(self, alternative=({"tool": "backup", "arguments": {"item": "v"}}, "valid")):
        self.alternative = alternative

    def last_call(self):
        return {"tool": "primary", "arguments": {"item": "v"}}

    def propose_alternative(self, failed_tool):
        return self.alternative


def decide(policy, errors, agent=None, remaining=18):
    return policy.on_error(agent or FakeAgent(), "primary", {"item": "v"}, errors, remaining)


def test_illustration_of_the_paper():
    policy = BayesRecoveryPolicy(FILTER, FixedRates())
    first = decide(policy, ["timeout"])
    assert first.info["belief"] == pytest.approx(0.65)
    assert first.info["scores"]["retry"] == pytest.approx(0.605)          # Q(retry) = 0.61
    assert first.info["scores"]["alternative"] == pytest.approx(0.5675)   # Q(alt) = 0.57
    assert first.kind == "retry"
    second = decide(policy, ["timeout", "timeout"])
    assert round(second.info["belief"], 2) == 0.51
    assert second.kind == "alternative"
    assert second.call == {"tool": "backup", "arguments": {"item": "v"}}


def test_ties_go_to_the_alternative():
    class Equal:
        def rate(self, *args, **kwargs):
            return 0.4
    assert decide(BayesRecoveryPolicy(FILTER, Equal()), ["timeout"]).kind == "alternative"


def test_retry_when_no_valid_alternative():
    action = decide(BayesRecoveryPolicy(FILTER, FixedRates()), ["timeout"] * 5, FakeAgent((None, "schema_mismatch")))
    assert action.kind == "retry"
    assert action.info["candidate_status"] == "schema_mismatch"
    assert "alternative" not in action.info["scores"]


def test_forced_branch_for_development():
    policy = BayesRecoveryPolicy(FILTER, FixedRates(), forced=ForcedAction(decision_index=1, action="alternative"))
    action = decide(policy, ["timeout"])
    assert action.kind == "alternative" and action.info["forced"]
    assert decide(policy, ["timeout", "timeout"]).info["forced"] is False


def test_prior_only_ignores_the_errors():
    policy = BayesRecoveryPolicy(FILTER, FixedRates(), VARIANTS["prior_only"])
    assert decide(policy, ["server", "server", "server"]).info["belief"] == 0.5


def test_kappa_variant_reestimates_the_recovery_rate():
    policy = BayesRecoveryPolicy(FILTER, FixedRates(), VARIANTS["kappa0"])
    assert policy.filter.recovery_rate == pytest.approx([0.7, 0.7])
    assert BayesRecoveryPolicy(FILTER, FixedRates(), VARIANTS["kappa60"]).filter.recovery_rate[0] == \
        pytest.approx((7 + 60 * 8 / 12) / 70)
