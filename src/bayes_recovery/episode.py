"""One agent episode with fault injection and a recovery policy (Algorithm 1 inside the agent loop)."""
import copy
from collections import defaultdict

from .agent import ROUTE_STEP_HINT, ToolCallingAgent
from .config import experiment
from .llm_client import ContextLimitExceeded
from .tool_status import error_category, is_failed_call


def run_episode(env, client, policy=None, *, method: str, task_id: str, condition: str,
                budget: int | None = None) -> dict:
    """Run the agent until it answers, the tool budget is exhausted or the context is full.

    policy=None is the base LLM: errors are simply returned to the model. Otherwise the policy is
    called after every service error (except when the budget is already exhausted) and returns a
    RecoveryAction that decides the next step.
    """
    budget = budget or experiment()["tool_budget"]
    try:
        return _run(env, client, policy, method, task_id, condition, budget)
    finally:
        env.close()


def _run(env, client, policy, method, task_id, condition, budget) -> dict:
    agent = ToolCallingAgent(env.query, env.tools, client)
    errors = defaultdict(list)          # error categories per tool since its last success
    events, decisions, route = [], [], []
    forced_call, final_answer, stop = None, None, "budget"
    try:
        while len(events) < budget:
            if forced_call is not None:                       # retry / alternative chosen by the policy
                action, forced_call = forced_call, None
            elif route:                                       # baselines: follow an LLM-proposed route
                expected = route.pop(0)
                action, final_answer = agent.next_action(ROUTE_STEP_HINT.format(tool=expected), [expected])
            else:
                action, final_answer = agent.next_action()
            if action is None:
                stop = "final"
                break
            tool, arguments = action
            result, injected = env.call(tool, arguments)
            agent.record_call(tool, arguments, result)
            failed = is_failed_call(result)
            category = error_category(result) if failed else None
            events.append(dict(tool=tool, args=arguments, result=result, error_type=category, injected=injected))
            if not category:                                  # success, or an argument error
                if failed:
                    route = []
                else:
                    errors.pop(tool, None)
                continue
            errors[tool].append(category)
            route = []
            if policy is None or len(events) == budget:
                continue
            decision = policy.on_error(agent=agent, tool=tool, arguments=arguments, errors=errors[tool],
                                       remaining_calls=budget - agent.num_calls)
            decisions.append(dict(decision.info, call=len(events), action=decision.kind))
            if decision.kind == "retry":
                forced_call = (tool, arguments)
            elif decision.kind == "alternative":
                forced_call = (decision.call["tool"], copy.deepcopy(decision.call["arguments"]))
            elif decision.kind == "route":
                route = list(decision.route)
    except ContextLimitExceeded:
        stop = "context_limit"
    final_answer = final_answer or ""
    success = env.score(final_answer)
    return dict(task_id=task_id, condition=condition, method=method, success=bool(success),
                fault_reached=env.fault_reached, num_calls=len(events), stop=stop, final_answer=final_answer,
                events=events, decisions=decisions, usage=client.usage, requests=client.requests)
