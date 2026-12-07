"""ToolMaze C2-C4 tasks (development pool only) with the same controlled service faults.

Uses the official ToolMaze execution engine and judge (pinned commit, downloaded to
third_party/ToolMaze by scripts/prepare_data.py). The fault is placed on the first valid call to a
branch-entry tool of the task; for C4 tasks one branch slot is fixed per task. Success is judged with
the official judge against the fault-free (P0) task paths.
"""
import copy
import os
import sys
from functools import lru_cache
from pathlib import Path

from ..config import REPO_ROOT
from ..faults import FaultInjector
from ..tool_status import TRANSIENT, fault_state
from ..utils import read_json, stable_hash

TOOLMAZE_HOME = Path(os.environ.get("TOOLMAZE_HOME", REPO_ROOT / "third_party/ToolMaze"))
TOOLMAZE_DATA = Path(os.environ.get("TOOLMAZE_DATA", REPO_ROOT / "data/raw/toolmaze"))
INVALID_CALL = {"error": "Invalid tool name or arguments"}


@lru_cache(maxsize=1)
def _toolmaze():
    """Import the official engine lazily (only the development stage needs ToolMaze)."""
    sys.path.insert(0, str(TOOLMAZE_HOME))
    from evaluation.core import sandbox
    from evaluation.core.judge import JudgeSystem
    # Tool metadata and plugin registries are immutable; cache them across episodes.
    sandbox.ToolLoader = lru_cache(maxsize=4)(sandbox.ToolLoader)
    sandbox.ToolExecutor = lru_cache(maxsize=4)(sandbox.ToolExecutor)
    return sandbox, JudgeSystem


@lru_cache(maxsize=1024)
def load_task(task_id: str, mode: str) -> dict:
    """ToolMaze task file; mode P0 = fault-free paths, P1/P2 = transient/persistent variants."""
    level = task_id.split("_")[0].lower()
    return read_json(TOOLMAZE_DATA / "perturbed_tasks" / level / f"{task_id}_{mode}.json")


class ToolMazeEnv:
    def __init__(self, task: dict, condition: str, salt: str):
        sandbox, _ = _toolmaze()
        self.task_id = task["task_id"]                   # e.g. "C2_task_001"
        self.condition = condition
        self.mode = "P1" if fault_state(condition) == TRANSIENT else "P2"
        self.sample = load_task(self.task_id, self.mode)
        self.engine = sandbox.ExecutionEngine(self.sample, None)
        if task["workflow"] == "C4":
            slots = sorted(self.engine._c4_slots)
            # One branch carries the fault, fixed across all conditions and methods of the task.
            slot = slots[int(stable_hash("pooled-slot", self.task_id)[:8], 16) % len(slots)]
            self.engine._multi_path_activation_tools = self.engine._c4_slots[slot]
        self.query = self.engine.task_description
        self.tools = sorted(({"type": "function", "function": d["paradigms"]["function_call"]["spec"]}
                             for d in self.engine.tool_definitions), key=lambda t: t["function"]["name"])
        self.names = {t["function"]["name"] for t in self.tools}
        self.trace = self.engine.logger
        self.trace.log_user_message(self.query)
        self.calls = 0
        self.faults = FaultInjector(self.task_id, condition, salt)

    @property
    def fault_reached(self) -> bool:
        return self.faults.fault_reached

    def valid_paths(self):
        return self.sample["valid_paths"]

    def call(self, tool: str, arguments):
        engine = self.engine
        self.calls += 1
        arguments = copy.deepcopy(arguments)
        if tool not in self.names or not isinstance(arguments, dict):
            result, status = dict(INVALID_CALL), "clean"
        else:
            executor = engine.tool_executor
            invalid = executor._validate(tool, executor._coerce_types(tool, arguments))
            error = None if invalid else self.faults.maybe_fail(
                tool, eligible=tool in engine._multi_path_activation_tools)
            if error is not None:
                result, status = error, "perturbed"
                engine.context.record(self.calls, tool, arguments, result, "error", is_perturbed=True)
            else:
                result, status = executor.execute(tool, arguments, engine.context, self.calls), "clean"
        self.trace.log_round(self.calls, {"type": "tool_call", "tool_name": tool, "arguments": arguments},
                             result, status)
        return result, status == "perturbed"

    def score(self, final_answer: str) -> bool:
        _, JudgeSystem = _toolmaze()
        self.trace.log_round(self.calls + 1, {"type": "final_answer", "content": final_answer}, None)
        judge = JudgeSystem(template_dir=str(TOOLMAZE_DATA / "templates"))
        verdict = judge.judge(load_task(self.task_id, "P0"), self.trace.to_dict())
        return bool(verdict["pass"])

    def close(self):
        pass
