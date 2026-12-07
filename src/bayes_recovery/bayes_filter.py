"""Bayes filter over the hidden tool status (paper Sect. 4.2, Eqs. 1-5).

Parameters, estimated from development probe runs in which a failed tool is called repeatedly with
the same arguments:

* prior_transient  pi      P(first error comes from a transient fault)                 Eq. (1)
* likelihood       L_z(e)  P(error category e | state z), Laplace-smoothed over six
                           categories                                                   Eq. (2)
* recovery_rate    q_g     P(a transient fault recovers on a re-call), tool group g,
                           shrunk toward the pooled rate with strength kappa            Eq. (3)

Belief b_t = P(z = T | e_1..e_t) for the errors observed on one tool:

    b_1 = pi L_T(e_1) / (pi L_T(e_1) + (1 - pi) L_P(e_1))                               Eq. (4)
    b_t = b_{t-1} (1 - q_g) L_T(e_t) / (b_{t-1} (1 - q_g) L_T(e_t) + (1 - b_{t-1}) L_P(e_t))   Eq. (5)

The factor (1 - q_g) encodes "a transient fault had a chance to recover on this re-call but did not".
The first call to the faulty tool fails regardless of its state, so Eq. (4) has no such factor.
"""
from collections import Counter
from dataclasses import asdict, dataclass

from .tool_status import ERROR_CATEGORIES, PERSISTENT, TOOL_GROUPS, TRANSIENT, tool_group

POOLED_PRIOR_MEAN = 0.5        # Beta(1, 1) prior of the pooled recovery rate q_bar
POOLED_PRIOR_STRENGTH = 2


@dataclass
class Probe:
    """One development probe: repeated calls to a failed tool with the same arguments.

    `errors` lists the error categories in order; `recovered` is True when a later re-call
    succeeded, and False when the call budget ran out first (a censored probe).
    """
    task_id: str
    condition: str
    repeat: int
    tool: str
    tool_group: int
    transient: bool
    errors: list
    recovered: bool


@dataclass
class BayesFilterParams:
    prior_transient: float                    # pi
    likelihood: dict                          # L_z(e): {"T": {category: p}, "P": {...}}
    recovery_rate: list                       # q_g for g = 0, 1
    recovery_counts: dict                     # {"all"|"0"|"1": [recoveries, re-call opportunities]}
    num_probes: int

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "BayesFilterParams":
        return cls(**data)

    def with_recovery_smoothing(self, kappa: float) -> "BayesFilterParams":
        """Re-estimate q_g with another shrinkage strength kappa (hyperparameter sweep)."""
        return BayesFilterParams(self.prior_transient, self.likelihood,
                                 recovery_rates(self.recovery_counts, kappa), self.recovery_counts,
                                 self.num_probes)


def recovery_opportunities(probe: Probe):
    """(attempt, error, recovered_on_next_call) for every re-call whose outcome was observed."""
    for index, error in enumerate(probe.errors):
        if index + 1 < len(probe.errors):
            yield index + 1, error, False
        elif probe.recovered:
            yield index + 1, error, True


def recovery_rates(counts: dict, kappa: float) -> list:
    """q_g = (s_g + kappa * q_bar) / (n_g + kappa), with q_bar = (s + 1) / (n + 2) over all groups (Eq. 3)."""
    recovered, opportunities = counts.get("all", (0, 0))
    pooled = (recovered + POOLED_PRIOR_STRENGTH * POOLED_PRIOR_MEAN) / (opportunities + POOLED_PRIOR_STRENGTH)
    rates = []
    for group in TOOL_GROUPS:
        recovered, opportunities = counts.get(str(group), (0, 0))
        rates.append((recovered + kappa * pooled) / (opportunities + kappa) if opportunities + kappa else pooled)
    return rates


def fit_bayes_filter(probes: list[Probe], kappa: float = 6) -> BayesFilterParams:
    """Estimate pi, L_z(e) and q_g from labelled development probes (Eqs. 1-3)."""
    state_counts = Counter()
    error_counts = {TRANSIENT: Counter(), PERSISTENT: Counter()}
    counts = {}
    for probe in probes:
        state = TRANSIENT if probe.transient else PERSISTENT
        state_counts[state] += 1
        error_counts[state].update(probe.errors)
        if not probe.transient:
            continue
        for _, _, recovered in recovery_opportunities(probe):
            for key in ("all", str(probe.tool_group)):
                cell = counts.setdefault(key, [0, 0])
                cell[0] += int(recovered)
                cell[1] += 1
    prior = (state_counts[TRANSIENT] + 1) / (sum(state_counts.values()) + 2)                       # Eq. (1)
    likelihood = {state: {e: (c[e] + 1) / (sum(c.values()) + len(ERROR_CATEGORIES)) for e in ERROR_CATEGORIES}
                  for state, c in error_counts.items()}                                           # Eq. (2)
    return BayesFilterParams(prior_transient=prior, likelihood=likelihood,
                             recovery_rate=recovery_rates(counts, kappa), recovery_counts=counts,
                             num_probes=len(probes))


def transient_belief(params: BayesFilterParams, tool: str, errors: list, *,
                     history_length: int | None = None, recovery_transition: bool = True,
                     use_errors: bool = True) -> float:
    """b_t: probability that the fault of `tool` is transient after observing `errors` (Eqs. 4-5).

    history_length    H, use only the first H errors (None = all errors).
    recovery_transition=False removes the (1 - q_g) factor ("w/o (1 - q_g)" ablation).
    use_errors=False returns the prior pi ("Prior only" ablation).
    """
    belief = params.prior_transient
    if not use_errors:
        return belief
    q = params.recovery_rate[tool_group(tool)] if recovery_transition else 0
    evidence = errors if history_length is None else errors[:history_length]
    for index, error in enumerate(evidence):
        transient = belief * (1 - q if index else 1) * params.likelihood[TRANSIENT][error]
        persistent = (1 - belief) * params.likelihood[PERSISTENT][error]
        belief = transient / max(transient + persistent, 1e-300)
    return belief


def next_call_success(params: BayesFilterParams, tool: str, belief: float) -> float:
    """P(the next re-call succeeds) = q_g * b_t; logged for diagnostics, not used for decisions."""
    return params.recovery_rate[tool_group(tool)] * belief
