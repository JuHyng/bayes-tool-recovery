"""Resumable parallel execution of episodes.

Every episode is stored as runs/<model>/<stage>/<method>/<hash(task)>_<condition>.json. Finished files
are skipped, so an interrupted stage resumes where it stopped. Inference-server failures are retried;
task failures, argument errors and budget exhaustion are valid outcomes and are stored.
"""
import fcntl
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

from .baselines import FixedRetryPolicy, SelfReflectionPolicy, ToolMemoryPolicy
from .bayes_filter import BayesFilterParams
from .completion_rates import CompletionTable
from .config import REPO_ROOT, experiment
from .environments.toolbench_x import ToolBenchXEnv, ToolExecutor
from .llm_client import InferenceServerError
from .recovery_policy import VARIANTS, BayesRecoveryPolicy
from .tasks import DEVELOPMENT_TASKS, EVALUATION_TASKS
from .utils import read_json, stable_hash, write_json

BASELINES = ("base_llm", "fixed_retry_3", "fixed_retry_2", "self_reflection", "btm")


@dataclass
class ModelParameters:
    """Everything the methods need, frozen after recovery policy construction."""
    filter: BayesFilterParams                # estimated on the 350 development tasks
    completion: CompletionTable              # collected on the 350 development tasks
    filter_inner: BayesFilterParams          # estimated on the 280 fit tasks
    completion_inner: CompletionTable        # collected on the 280 fit tasks
    tool_memory: dict = field(default_factory=dict)   # BTM statistics from base-LLM development runs

    def save(self, directory) -> None:
        directory = Path(directory)
        write_json(directory / "filter.json", self.filter.to_dict())
        write_json(directory / "completion.json", self.completion.to_dict())
        write_json(directory / "filter_inner.json", self.filter_inner.to_dict())
        write_json(directory / "completion_inner.json", self.completion_inner.to_dict())
        write_json(directory / "tool_memory.json", self.tool_memory)

    @classmethod
    def load(cls, directory) -> "ModelParameters":
        directory = Path(directory)
        return cls(filter=BayesFilterParams.from_dict(read_json(directory / "filter.json")),
                   completion=CompletionTable.from_dict(read_json(directory / "completion.json")),
                   filter_inner=BayesFilterParams.from_dict(read_json(directory / "filter_inner.json")),
                   completion_inner=CompletionTable.from_dict(read_json(directory / "completion_inner.json")),
                   tool_memory=read_json(directory / "tool_memory.json"))


def make_policy(method: str, params: ModelParameters | None, *, inner: bool = False, forced=None):
    """Policy object of a method name; None is the base LLM."""
    if method == "base_llm":
        return None
    if method.startswith("fixed_retry_"):
        return FixedRetryPolicy(int(method.rsplit("_", 1)[1]))
    if method == "self_reflection":
        return SelfReflectionPolicy()
    if method == "btm":
        return ToolMemoryPolicy(params.tool_memory)
    if method in VARIANTS:
        filter_params = params.filter_inner if inner else params.filter
        completion = params.completion_inner if inner else params.completion
        return BayesRecoveryPolicy(filter_params, completion, VARIANTS[method], forced=forced)
    raise ValueError(f"unknown method {method}")


class EnvironmentFactory:
    """Creates the environment of a task; one ToolBench-X executor per task file."""

    def __init__(self):
        self._executors = {}

    def __call__(self, task: dict, condition: str, salt: str):
        if task["dataset"] == "ToolMaze":
            from .environments.toolmaze import ToolMazeEnv
            return ToolMazeEnv(task, condition, salt)
        task_file = DEVELOPMENT_TASKS if task["hazards_disabled"] else EVALUATION_TASKS
        if task_file not in self._executors:
            self._executors[task_file] = ToolExecutor(task_file)
        return ToolBenchXEnv(task, condition, salt, self._executors[task_file])


def episode_path(run_dir, stage: str, method: str, task_id: str, condition: str) -> Path:
    return Path(run_dir) / stage / method / f"{stable_hash(task_id)[:20]}_{condition}.json"


def run_jobs(run_dir, stage: str, task_ids, conditions, methods, run_one, workers: int = 16) -> None:
    """Run every (task, condition, method) that has no stored result yet.

    run_one(task_id, condition, method) -> episode record (dict).
    """
    jobs = [job for job in product(task_ids, conditions, methods)
            if not episode_path(run_dir, stage, job[2], job[0], job[1]).is_file()]
    print(f"{stage}: {len(jobs)} episodes to run", flush=True)

    def execute(job):
        task_id, condition, method = job
        path = episode_path(run_dir, stage, method, task_id, condition)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.exists():
                return
            for attempt in range(4):
                try:
                    write_json(path, run_one(task_id, condition, method))
                    return
                except InferenceServerError:
                    if attempt == 3:
                        raise
                    time.sleep(2 ** attempt)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for done, future in enumerate(as_completed([pool.submit(execute, job) for job in jobs]), 1):
            future.result()
            if done % 100 == 0 or done == len(jobs):
                print(f"{stage}: {done}/{len(jobs)}", flush=True)


def load_episodes(run_dir, stage, task_ids, conditions, method) -> list[dict]:
    return [read_json(episode_path(run_dir, stage, method, t, c)) for t in task_ids for c in conditions]


def default_run_dir(model: str) -> Path:
    return REPO_ROOT / "runs" / model


def salt(name: str, **kwargs) -> str:
    return experiment()["salts"][name].format(**kwargs)
