from conftest import ScriptedClient, answer, call

from bayes_recovery.baselines import FixedRetryPolicy
from bayes_recovery.bayes_filter import BayesFilterParams
from bayes_recovery.completion_rates import CompletionTable
from bayes_recovery.episode import run_episode
from bayes_recovery.recovery_policy import BayesRecoveryPolicy
from bayes_recovery.tool_status import ERROR_CATEGORIES

LIKELIHOOD = {s: {e: 1 / len(ERROR_CATEGORIES) for e in ERROR_CATEGORIES} for s in "TP"}


def test_base_llm_sees_the_error_and_continues(lookup_env):
    env = lookup_env("S1")
    client = ScriptedClient([call("primary_lookup", {"item": "violet"}), call("backup_lookup", {"item": "violet"}),
                             answer("VX7492")])
    record = run_episode(env, client, None, method="base_llm", task_id="task-1", condition="S1")
    assert [e["tool"] for e in record["events"]] == ["primary_lookup", "backup_lookup"]
    assert record["events"][0]["injected"] and record["events"][0]["error_type"] in ("timeout", "server")
    assert record["success"] and record["stop"] == "final" and env.closed


def test_selected_alternative_is_executed_exactly(lookup_env):
    env = lookup_env("S1")
    # The empty completion table scores both actions 0.5; the tie goes to the alternative.
    policy = BayesRecoveryPolicy(BayesFilterParams(0.5, LIKELIHOOD, [0.5, 0.5], {}, 0), CompletionTable())
    client = ScriptedClient([call("primary_lookup", {"item": "violet"}),
                             call("backup_lookup", {"item": "violet"}),      # alternative proposal
                             answer("VX7492")])
    record = run_episode(env, client, policy, method="bayes_recovery", task_id="task-1", condition="S1")
    assert [e["tool"] for e in record["events"]] == ["primary_lookup", "backup_lookup"]
    assert record["decisions"][0]["selected"] == "alternative"
    # The alternative request offers only the other tools.
    assert client.asked[1]["tools"] == ["backup_lookup"]
    assert record["success"]


def test_fixed_retry_retries_then_asks_for_a_route(lookup_env):
    env = lookup_env("S1")                                       # persistent: every retry fails
    client = ScriptedClient([call("primary_lookup", {"item": "violet"}),
                             answer('["backup_lookup"]'),           # route after the 3rd failure (k = 2)
                             call("backup_lookup", {"item": "violet"}), answer("VX7492")])
    record = run_episode(env, client, FixedRetryPolicy(2), method="fixed_retry_2", task_id="task-1", condition="S1")
    assert [e["tool"] for e in record["events"]] == ["primary_lookup"] * 3 + ["backup_lookup"]
    assert [d["action"] for d in record["decisions"]] == ["retry", "retry", "route"]
    assert record["success"]


def test_budget_ends_the_episode(lookup_env):
    env = lookup_env("S1")
    policy = FixedRetryPolicy(100)
    client = ScriptedClient([call("primary_lookup", {"item": "violet"})])
    record = run_episode(env, client, policy, method="fixed_retry_100", task_id="task-1", condition="S1", budget=5)
    assert record["num_calls"] == 5 and record["stop"] == "budget" and not record["success"]
    assert len(record["decisions"]) == 4                         # no decision after the last call
