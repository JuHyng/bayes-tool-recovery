"""Comparison methods (paper Sect. 5, "Comparison methods").

base_llm         the LLM reads the conversation including the error and chooses the next action
fixed_retry_k    re-execute the failed call up to k more times, then ask the LLM for an alternative route
self_reflection  after each error the LLM writes a one-sentence reflection (Reflexion-style)
btm              Bayesian Tool Memory (Bench2Robust) adapted to this environment: per-tool/error and
                 per-switch success statistics from the base LLM's development runs are added to the
                 conversation together with an LLM-proposed route and recovery guidelines; the LLM decides
"""
from .recovery_policy import RecoveryAction


class FixedRetryPolicy:
    def __init__(self, max_retries: int):
        self.max_retries = max_retries

    def on_error(self, agent, tool, arguments, errors, remaining_calls) -> RecoveryAction:
        info = {"tool": tool, "errors": list(errors)}
        if len(errors) <= self.max_retries:
            return RecoveryAction("retry", info=info)
        route = agent.propose_route(tool)
        info["route"] = route
        if not route:
            return RecoveryAction("continue", info=info)
        return RecoveryAction("route", route=route, info=info)


class SelfReflectionPolicy:
    def on_error(self, agent, tool, arguments, errors, remaining_calls) -> RecoveryAction:
        reflection = agent.reflect()
        return RecoveryAction("continue", info={"tool": tool, "errors": list(errors), "reflection": reflection})


# ---- Bayesian Tool Memory ----------------------------------------------------------------------

def build_tool_memory(base_runs: list[dict]) -> dict:
    """Success counts per (tool, error), per (any tool, error) and per tool switch.

    Each completed base-LLM development episode counts once per key it contains:
    {"error": {"tool/error": [successes, episodes]}, "switch": {"tool/next_tool": [...]}}.
    """
    memory = {"error": {}, "switch": {}}
    for run in base_runs:
        observations, switches = set(), set()
        events = run["events"]
        for index, event in enumerate(events):
            if event["error_type"] is None:
                continue
            observations.add((event["tool"], event["error_type"]))
            observations.add(("*", event["error_type"]))
            if index + 1 < len(events) and events[index + 1]["tool"] != event["tool"]:
                switches.add((event["tool"], events[index + 1]["tool"]))
        for table, keys in (("error", observations), ("switch", switches)):
            for key in keys:
                cell = memory[table].setdefault("/".join(key), [0, 0])
                cell[0] += int(run["success"])
                cell[1] += 1
    return memory


def tool_memory_note(memory: dict, tool: str, error: str, route: list) -> str:
    """Text added to the conversation; rates are Beta(1, 1) posterior means (s + 1) / (n + 2)."""
    def show(count):
        successes, episodes = count
        return f"{(successes + 1) / (episodes + 2):.2f} ({episodes} observed episodes)"
    error_count = memory["error"].get(f"{tool}/{error}", memory["error"].get(f"*/{error}", [0, 0]))
    route_text = ", ".join(route) or "no proposed route"
    switch_count = memory["switch"].get(f"{tool}/{route[0]}", [0, 0]) if route else [0, 0]
    return (f"Historical episode recovery after {tool} / {error}: {show(error_count)}. "
            f"Proposed alternate path: {route_text}. Historical episode recovery after the first switch: "
            f"{show(switch_count)}. "
            "Try the failed service at least once before switching. Verify the substitute supplies the "
            "needed information. Decide the next action from the observed history.")


class ToolMemoryPolicy:
    """BTM baseline."""

    def __init__(self, memory: dict):
        self.memory = memory

    def on_error(self, agent, tool, arguments, errors, remaining_calls) -> RecoveryAction:
        route = agent.propose_route(tool)
        agent.add_note(tool_memory_note(self.memory, tool, errors[-1], route))
        return RecoveryAction("continue", info={"tool": tool, "errors": list(errors), "route": route})
