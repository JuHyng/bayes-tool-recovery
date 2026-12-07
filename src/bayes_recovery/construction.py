"""Recovery policy construction (paper Sect. 4.2-4.3, Fig. 2a): runs on development data only.

1. Base-LLM runs on the 350 development tasks under one transient (S0) and one persistent (S1) fault.
   They provide the BTM statistics and, for ToolBench-X, the calls that lead to the controlled fault.
2. Probes: after the controlled fault, the failed tool is called again with the same arguments until it
   succeeds or the budget runs out (4 fault conditions x 4 repeats per task). With the development
   fault labels the probes give pi, L_z(e) and q_g (bayes_filter.fit_bayes_filter).
3. Inner collection on the 280 fit tasks: the policy with an empty completion table runs each task
   (reference run). At the first two failure points with a valid alternative, the run is branched into a
   forced retry and a forced alternative that share the whole prefix; both continue with the same policy
   to the end of the episode (completion_rates.BranchPair).
4. Final collection on all 350 development tasks, with the inner policy frozen as collection policy;
   the filter is re-estimated on all 350 tasks.
5. The parameters are frozen; nothing is updated at test time.
"""
from itertools import product
from pathlib import Path

from .bayes_filter import Probe, fit_bayes_filter
from .baselines import build_tool_memory
from .completion_rates import BranchPair, CompletionTable
from .config import experiment
from .episode import run_episode
from .recovery_policy import BayesRecoveryPolicy, ForcedAction
from .runner import EnvironmentFactory, ModelParameters, default_run_dir, episode_path, load_episodes, run_jobs, salt
from .tasks import development_pool, split
from .tool_status import TRANSIENT, error_category, fault_state, is_failed_call, tool_group
from .utils import read_json, stable_hash, write_json

BRANCH_METHODS = ("first_retry", "first_alternative", "second_retry", "second_alternative")


def branch_points(reference: dict) -> list[dict]:
    """The first two decisions taken right after the controlled fault with a valid alternative."""
    return [d for d in reference["decisions"]
            if reference["events"][d["call"] - 1]["injected"] and d["candidates"]["alternative"] is not None][:2]


class Construction:
    def __init__(self, model: str, client_factory, run_dir=None, workers: int = 16):
        self.model = model
        self.client_factory = client_factory            # (action_tokens) -> LLMClient
        self.run_dir = default_run_dir(model) if run_dir is None else Path(run_dir)
        self.workers = workers
        self.tasks = development_pool()
        self.environment = EnvironmentFactory()
        settings = experiment()
        self.conditions = settings["fault_environment"]["development_conditions"]
        self.tokens = settings["generation"]["action_tokens"]["development"]
        self.kappa = settings["hyperparameters"]["recovery_smoothing"]

    def episode(self, task_id: str, condition: str, salt_name: str, policy, method: str) -> dict:
        env = self.environment(self.tasks[task_id], condition, salt(salt_name))
        return run_episode(env, self.client_factory(action_tokens=self.tokens), policy, method=method,
                           task_id=task_id, condition=condition)

    # ---- 1. base development runs -----------------------------------------------------------
    def base_runs(self, task_ids) -> list[dict]:
        run_jobs(self.run_dir, "development", task_ids, self.conditions, ["base_llm"],
                 lambda t, c, m: self.episode(t, c, "development", None, m), self.workers)
        return load_episodes(self.run_dir, "development", task_ids, self.conditions, "base_llm")

    # ---- 2. probes ----------------------------------------------------------------------------
    def probes(self, task_id: str) -> list[Probe]:
        path = self.run_dir / "probes" / f"{stable_hash(task_id)[:20]}.json"
        if not path.exists():
            write_json(path, [vars(p) for p in self.collect_probes(task_id)])
        return [Probe(**record) for record in read_json(path)]

    def collect_probes(self, task_id: str) -> list[Probe]:
        task, budget = self.tasks[task_id], experiment()["tool_budget"]
        prefix = None
        if task["dataset"] == "ToolBench-X":
            # The base run under S0 gives the calls that lead to the controlled fault.
            base = read_json(episode_path(self.run_dir, "development", "base_llm", task_id, "S0"))
            first_fault = next((i for i, e in enumerate(base["events"]) if e["injected"]), None)
            if first_fault is None:
                return []
            prefix = [(e["tool"], e["args"]) for e in base["events"][:first_fault + 1]]
        probes = []
        for condition, repeat in product(experiment()["fault_environment"]["test_conditions"],
                                         range(experiment()["probe_repeats"])):
            env = self.environment(task, condition, salt("probes", repeat=repeat))
            try:
                if task["dataset"] == "ToolMaze":     # follow one of the task's valid tool paths
                    paths = env.valid_paths()
                    prefix = [(step["tool_name"], step["arguments"])
                              for step in paths[repeat % len(paths)]["execution_trace"]]
                for calls, (tool, arguments) in enumerate(prefix, 1):
                    result, injected = env.call(tool, arguments)
                    if injected:
                        break
                else:
                    raise ValueError(f"no controlled fault on probe {task_id}/{condition}/{repeat}")
                errors, recovered = [error_category(result)], False
                while calls < budget:                  # re-call the failed tool with the same arguments
                    result, injected = env.call(tool, arguments)
                    calls += 1
                    if not injected:
                        recovered = not is_failed_call(result)
                        break
                    errors.append(error_category(result))
                assert all(errors), (task_id, condition, repeat)
                probes.append(Probe(task_id, condition, repeat, tool, tool_group(tool),
                                    fault_state(condition) == TRANSIENT, errors, recovered))
            finally:
                env.close()
        return probes

    def fit_filter(self, task_ids):
        return fit_bayes_filter([p for task_id in task_ids for p in self.probes(task_id)], self.kappa)

    # ---- 3-4. branch collection -----------------------------------------------------------------
    def reference_episode(self, task_id, condition, policy_params, salt_name) -> dict:
        return self.episode(task_id, condition, salt_name, BayesRecoveryPolicy(*policy_params), "reference")

    def branch_episode(self, reference: dict, method: str, policy_params, salt_name) -> dict:
        """Outcome of one forced branch ("first_retry", ..., "second_alternative") of a reference run."""
        ordinal, action = (1 if method.startswith("first") else 2), method.split("_")[1]
        points = branch_points(reference)
        if ordinal > len(points):
            return {"available": False}
        point = points[ordinal - 1]
        task_id, condition = reference["task_id"], reference["condition"]
        if action == point["selected"]:
            result = reference                         # the reference run already took this branch
        else:
            policy = BayesRecoveryPolicy(*policy_params, forced=ForcedAction(point["decision_index"], action))
            result = self.episode(task_id, condition, salt_name, policy, method)
            # Both branches share the whole prefix and the same candidates at the failure point.
            assert result["events"][:point["call"]] == reference["events"][:point["call"]], (task_id, condition)
            assert result["decisions"][point["decision_index"] - 1]["candidates"] == point["candidates"]
        return {"available": True, "success": result["success"], "state": fault_state(condition),
                "context": point["context"], "action": action}

    def collect_pairs(self, stage: str, task_ids, policy_params: tuple, salt_name: str) -> list[BranchPair]:
        run_jobs(self.run_dir, f"{stage}/reference", task_ids, self.conditions, ["reference"],
                 lambda t, c, m: self.reference_episode(t, c, policy_params, salt_name), self.workers)

        def branch(task_id, condition, method):
            reference = read_json(episode_path(self.run_dir, f"{stage}/reference", "reference", task_id, condition))
            return self.branch_episode(reference, method, policy_params, salt_name)

        run_jobs(self.run_dir, f"{stage}/pairs", task_ids, self.conditions, BRANCH_METHODS, branch, self.workers)
        pairs = []
        for task_id, condition, position in product(task_ids, self.conditions, ("first", "second")):
            retry, alternative = (read_json(episode_path(self.run_dir, f"{stage}/pairs", f"{position}_{action}",
                                                         task_id, condition)) for action in ("retry", "alternative"))
            if retry["available"]:
                pairs.append(BranchPair(retry["state"], retry["context"]["tool_group"], retry["context"]["budget_bin"],
                                        retry["success"], alternative["success"]))
        return pairs

    # ---- full stage -------------------------------------------------------------------------
    def run(self) -> ModelParameters:
        fit_ids, development_ids = split("fit"), split("development")
        base = self.base_runs(development_ids)
        filter_inner, filter_final = self.fit_filter(fit_ids), self.fit_filter(development_ids)
        inner_pairs = self.collect_pairs("inner", fit_ids, (filter_inner, CompletionTable()), "inner_collection")
        completion_inner = CompletionTable.from_pairs(inner_pairs)
        final_pairs = self.collect_pairs("development", development_ids, (filter_inner, completion_inner),
                                         "final_collection")
        params = ModelParameters(filter=filter_final, completion=CompletionTable.from_pairs(final_pairs),
                                 filter_inner=filter_inner, completion_inner=completion_inner,
                                 tool_memory=build_tool_memory(base))
        params.save(self.run_dir / "parameters")
        print(f"collected {len(inner_pairs)} inner and {len(final_pairs)} final branch pairs", flush=True)
        return params
