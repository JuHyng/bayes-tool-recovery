"""Test-time runs: main comparison and component analysis (paper Sect. 6.1-6.3) and the validation
sweep of the hyperparameters (Sect. 6.4).

* evaluation: 261 ToolBench-X tasks x 4 fault conditions (S0-S3) = 1,044 runs per method,
  512 output tokens, parameters frozen on the 350 development tasks.
* validation sweep: 70 validation tasks x 2 fault conditions (S0, S1) = 140 runs per setting,
  220 output tokens, parameters estimated on the 280 fit tasks.
"""
from pathlib import Path

from .config import experiment
from .episode import run_episode
from .runner import (BASELINES, EnvironmentFactory, ModelParameters, default_run_dir, make_policy, run_jobs, salt)
from .tasks import development_pool, evaluation_ids, evaluation_tasks, split

MAIN_METHODS = (*BASELINES, "bayes_recovery")                                               # Table 2
ABLATIONS = ("prior_only", "first_error_only", "no_recovery_transition", "no_group_budget")  # Table 3
SWEEP = {                                                                                   # Table 4
    "completion_smoothing": ("lambda4", "bayes_recovery", "lambda64"),       # lambda = 4 / 16 / 64
    "history_length": ("first_error_only", "history2", "bayes_recovery"),    # H = 1 / 2 / all
    "recovery_smoothing": ("kappa0", "bayes_recovery", "kappa60"),           # kappa = 0 / 6 / 60
}
SWEEP_SETTINGS = tuple(dict.fromkeys(name for names in SWEEP.values() for name in names))


class Evaluation:
    def __init__(self, model: str, client_factory, parameters_dir, run_dir=None, workers: int = 16):
        self.model = model
        self.client_factory = client_factory       # (action_tokens) -> LLMClient
        self.params = ModelParameters.load(Path(parameters_dir))
        self.run_dir = default_run_dir(model) if run_dir is None else Path(run_dir)
        self.environment = EnvironmentFactory()
        self.workers = workers

    def evaluate(self, methods=(*MAIN_METHODS, *ABLATIONS)) -> None:
        tasks, settings = evaluation_tasks(), experiment()
        tokens = settings["generation"]["action_tokens"]["evaluation"]

        def run_one(task_id, condition, method):
            env = self.environment(tasks[task_id], condition, salt("evaluation"))
            return run_episode(env, self.client_factory(action_tokens=tokens), make_policy(method, self.params),
                               method=method, task_id=task_id, condition=condition)

        run_jobs(self.run_dir, "evaluation", evaluation_ids(), settings["fault_environment"]["test_conditions"],
                 methods, run_one, self.workers)

    def validation_sweep(self, settings_to_run=SWEEP_SETTINGS) -> None:
        tasks, settings = development_pool(), experiment()
        tokens = settings["generation"]["action_tokens"]["development"]

        def run_one(task_id, condition, method):
            env = self.environment(tasks[task_id], condition, salt("validation"))
            policy = make_policy(method, self.params, inner=True)     # parameters from the 280 fit tasks
            return run_episode(env, self.client_factory(action_tokens=tokens), policy, method=method,
                               task_id=task_id, condition=condition)

        run_jobs(self.run_dir, "validation", split("validation"),
                 settings["fault_environment"]["development_conditions"], settings_to_run, run_one, self.workers)
