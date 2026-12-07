"""Recovery policy execution (paper Sect. 4.4, Eq. 7 and Algorithm 1).

After a service error on tool u:
  1. update the belief b_t that the fault of u is transient (bayes_filter, Eqs. 4-5);
  2. prepare two candidates: retry = a copy of the failed call, alternative = one call to a different
     tool proposed by the LLM and checked against the tool schemas;
  3. score each valid candidate a with   Q_t(a) = b_t mu_{T,a,g,r} + (1 - b_t) mu_{P,a,g,r};
  4. execute the call with the larger Q_t exactly as proposed (ties go to the alternative, so the
     policy tries a new path rather than repeating a call that has just failed).
The LLM proposes the alternative and continues the task; the choice itself is made here.
"""
from dataclasses import dataclass, field

from .bayes_filter import BayesFilterParams, next_call_success, transient_belief
from .completion_rates import ACTIONS, CompletionTable, DecisionContext, budget_bin
from .config import experiment
from .tool_status import FAULT_STATES, PERSISTENT, TRANSIENT, tool_group


@dataclass
class RecoveryAction:
    """What the episode loop does next after an error.

    kind: "retry"        re-execute the failed call
          "alternative"  execute `call` (a call to a different tool)
          "route"        let the LLM follow `route`, a list of tool names (baselines)
          "continue"     let the LLM choose the next action (baselines)
    """
    kind: str
    call: dict | None = None
    route: list | None = None
    info: dict = field(default_factory=dict)


@dataclass(frozen=True)
class PolicyVariant:
    """Ablations (Table 3) and hyperparameter settings (Table 4) of the proposed policy."""
    use_errors: bool = True                  # False: "Prior only" (b = pi)
    history_length: int | None = None        # H; 1 = "First error only"
    recovery_transition: bool = True         # False: "w/o (1 - q_g)"
    conditional_completion: bool = True      # False: "w/o tool group & budget"
    completion_smoothing: float = 16         # lambda
    recovery_smoothing: float = 6            # kappa


VARIANTS = {
    "bayes_recovery": PolicyVariant(),
    # ablations (paper Table 3)
    "prior_only": PolicyVariant(use_errors=False),
    "first_error_only": PolicyVariant(history_length=1),
    "no_recovery_transition": PolicyVariant(recovery_transition=False),
    "no_group_budget": PolicyVariant(conditional_completion=False),
    # hyperparameter sweep (paper Table 4); defaults: lambda=16, H=all, kappa=6. H=1 is "first_error_only".
    "lambda4": PolicyVariant(completion_smoothing=4),
    "lambda64": PolicyVariant(completion_smoothing=64),
    "history2": PolicyVariant(history_length=2),
    "kappa0": PolicyVariant(recovery_smoothing=0),
    "kappa60": PolicyVariant(recovery_smoothing=60),
}


@dataclass(frozen=True)
class ForcedAction:
    """Development branching: force `action` at the `decision_index`-th decision of an episode."""
    decision_index: int
    action: str


class BayesRecoveryPolicy:
    """The proposed method: belief-weighted action completion rates select retry vs. alternative."""

    def __init__(self, filter_params: BayesFilterParams, completion: CompletionTable,
                 variant: PolicyVariant = VARIANTS["bayes_recovery"], forced: ForcedAction | None = None):
        if variant.recovery_smoothing != experiment()["hyperparameters"]["recovery_smoothing"]:
            filter_params = filter_params.with_recovery_smoothing(variant.recovery_smoothing)
        self.filter, self.completion, self.variant, self.forced = filter_params, completion, variant, forced
        self.num_decisions = 0

    def belief(self, tool: str, errors: list) -> float:
        v = self.variant
        return transient_belief(self.filter, tool, errors, history_length=v.history_length,
                                recovery_transition=v.recovery_transition, use_errors=v.use_errors)

    def expected_completion(self, belief: float, action: str, context: DecisionContext):
        """Q_t(a) = b_t mu_{T,a,g,r} + (1 - b_t) mu_{P,a,g,r}  (Eq. 7)."""
        rates = {state: self.completion.rate(state, action, context, self.variant.completion_smoothing,
                                             self.variant.conditional_completion) for state in FAULT_STATES}
        return belief * rates[TRANSIENT] + (1 - belief) * rates[PERSISTENT], rates

    def on_error(self, agent, tool: str, arguments, errors: list, remaining_calls: int) -> RecoveryAction:
        self.num_decisions += 1
        belief = self.belief(tool, errors)
        candidates = {"retry": agent.last_call()}
        candidates["alternative"], candidate_status = agent.propose_alternative(tool)
        context = DecisionContext(tool_group(tool), remaining_calls, budget_bin(remaining_calls))
        scores, rates = {}, {}
        for action in ACTIONS:
            if candidates[action] is not None:
                scores[action], rates[action] = self.expected_completion(belief, action, context)
        selected = "retry"
        if candidates["alternative"] is not None and scores["alternative"] >= scores["retry"]:
            selected = "alternative"
        forced = self.forced is not None and self.forced.decision_index == self.num_decisions
        if forced:
            selected = self.forced.action
            assert candidates[selected] is not None, "a forced branch needs a valid candidate"
        info = dict(tool=tool, errors=list(errors), belief=belief,
                    next_call_success=next_call_success(self.filter, tool, belief),
                    context=vars(context), candidates=candidates, candidate_status=candidate_status,
                    completion_rates=rates, scores=scores, selected=selected, forced=forced,
                    decision_index=self.num_decisions)
        if selected == "retry":
            return RecoveryAction("retry", info=info)
        return RecoveryAction("alternative", call=candidates["alternative"], info=info)
