"""Controlled service-fault injection (paper Sect. 5, "Benchmark and fault environment").

One fault per episode is placed on the first eligible tool that the agent calls validly; that first
call always fails. A transient fault recovers with probability q_g (0.3 or 0.7 by tool group) each
time the same tool is called again and then stays normal. A persistent fault never recovers. The
error message is "Timeout" with probability 0.65 (transient) or 0.35 (persistent), otherwise
"Service unavailable" (Table 1). All draws are deterministic functions of the task, condition, tool,
attempt and salt, so every method sees the same fault for the same task and condition.
"""
import random

from .config import experiment
from .tool_status import TRANSIENT, fault_state, tool_group
from .utils import stable_hash

TIMEOUT_MESSAGE = "Timeout"
UNAVAILABLE_MESSAGE = "Service unavailable"


def recovery_probability(group: int) -> float:
    return experiment()["fault_environment"]["recovery_probability_by_group"][group]


def timeout_probability(state: str) -> float:
    return experiment()["fault_environment"]["timeout_probability"][state]


def fault_draw(task_key: str, condition: str, tool: str, attempt: int, stream: str, salt: str) -> float:
    """Uniform(0, 1) draw for one (task, condition, tool, attempt, stream)."""
    return random.Random(stable_hash(salt, task_key, condition, tool, attempt, stream)).random()


class FaultInjector:
    """Simulator side of one episode. The agent never sees `state`, `target_tool` or `recovered`."""

    def __init__(self, task_key: str, condition: str, salt: str):
        self.task_key, self.condition, self.salt = task_key, condition, salt
        self.state = fault_state(condition)
        self.target_tool = None      # tool that carries the fault
        self.attempts = 0            # valid calls to the target tool so far
        self.recovered = False
        self.fault_reached = False

    def maybe_fail(self, tool: str, eligible: bool = True) -> dict | None:
        """Return an injected error for a valid call, or None to execute the real tool.

        `eligible` marks tools that may carry the fault (all tools in ToolBench-X; the branch-entry
        tools of a ToolMaze task).
        """
        if self.target_tool is None and eligible:
            self.target_tool = tool
        if tool != self.target_tool or self.recovered:
            return None
        self.attempts += 1
        self.recovered = (self.state == TRANSIENT and self.attempts > 1
                          and self._draw(tool, "recover") < recovery_probability(tool_group(tool)))
        if self.recovered:
            return None
        self.fault_reached = True
        timeout = self._draw(tool, "error") < timeout_probability(self.state)
        return {"error": TIMEOUT_MESSAGE if timeout else UNAVAILABLE_MESSAGE}

    def _draw(self, tool: str, stream: str) -> float:
        return fault_draw(self.task_key, self.condition, tool, self.attempts, stream, self.salt)
