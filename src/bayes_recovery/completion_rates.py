"""Action completion rates mu_{z,a,g,r} (paper Sect. 4.3, Eq. 6).

mu_{z,a} is the fraction of development episodes that eventually complete the task when action a
(retry or alternative) is taken at a failure point whose true fault state is z. It is measured by
branching: at the same failure point (same conversation, fault draws, candidates and remaining
budget) one branch is forced to retry and the other to execute the alternative call; both then
continue with the same policy to the end of the episode.

Outcomes are pooled in cells state z x action a x tool group g x remaining-budget bin r and smoothed
hierarchically (empirical-Bayes Beta shrinkage toward the level above):

    mu_{z,a}     = (s_{z,a} + 1) / (n_{z,a} + 2)
    mu_{z,a,g}   = (s_{z,a,g} + lambda * mu_{z,a}) / (n_{z,a,g} + lambda)
    mu_{z,a,g,r} = (s_{z,a,g,r} + lambda * mu_{z,a,g}) / (n_{z,a,g,r} + lambda)
"""
from dataclasses import dataclass

from .tool_status import FAULT_STATES

ACTIONS = ("retry", "alternative")
BUDGET_BINS = ((1, 5), (6, 10), (11, 15), (16, 19))      # remaining tool calls of each bin r


def budget_bin(remaining_calls: int) -> int:
    """Index r of the remaining-budget bin (0: 1-5, 1: 6-10, 2: 11-15, 3: 16-19 calls left)."""
    return (remaining_calls - 1) // 5


@dataclass(frozen=True)
class DecisionContext:
    tool_group: int        # g
    remaining_calls: int
    budget_bin: int        # r


@dataclass
class BranchPair:
    """Outcome of one retry/alternative branch pair at the same failure point."""
    state: str             # true fault state z (development label)
    tool_group: int
    budget_bin: int
    retry_success: bool
    alternative_success: bool


class CompletionTable:
    """Counts of branch outcomes; cell keys are "T", "T/<g>" and "T/<g>/<r>" (same for "P")."""

    def __init__(self, counts: dict | None = None):
        self.counts = counts or {}

    @classmethod
    def from_pairs(cls, pairs: list[BranchPair]) -> "CompletionTable":
        counts = {}
        for pair in pairs:
            for key in (pair.state, f"{pair.state}/{pair.tool_group}",
                        f"{pair.state}/{pair.tool_group}/{pair.budget_bin}"):
                cell = counts.setdefault(key, {"n": 0, "retry": 0, "alternative": 0})
                cell["n"] += 1
                cell["retry"] += int(pair.retry_success)
                cell["alternative"] += int(pair.alternative_success)
        return cls(counts)

    def rate(self, state: str, action: str, context: DecisionContext, smoothing: float = 16,
             conditional: bool = True) -> float:
        """Smoothed completion rate mu_{z,a,g,r} (Eq. 6).

        conditional=False uses the state-level rate mu_{z,a} only ("w/o tool group & budget").
        """
        root = self.counts.get(state, {})
        rate = (root.get(action, 0) + 1) / (root.get("n", 0) + 2)
        if not conditional:
            return rate
        for key in (f"{state}/{context.tool_group}", f"{state}/{context.tool_group}/{context.budget_bin}"):
            cell = self.counts.get(key, {})
            rate = (cell.get(action, 0) + smoothing * rate) / (cell.get("n", 0) + smoothing)
        return rate

    def num_pairs(self) -> int:
        return sum(self.counts.get(state, {}).get("n", 0) for state in FAULT_STATES)

    def to_dict(self) -> dict:
        return {"counts": self.counts}

    @classmethod
    def from_dict(cls, data: dict) -> "CompletionTable":
        return cls(data["counts"])
