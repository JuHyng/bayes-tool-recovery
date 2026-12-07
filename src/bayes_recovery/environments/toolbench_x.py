"""ToolBench-X tasks with executable Python tools and controlled service faults.

Evaluation uses 261 ToolBench-X tasks that were not used during development (data/splits/
evaluation_261.csv) with the publicly released *normal* tool implementations (tools.zip). The 200
ToolBench-X development tasks use the hazard versions (tools_exception.zip) with the benchmark's own
fault hook disabled, so that only our controlled fault is active. Success is exact match of the final
answer after stripping leading and trailing whitespace.
"""
import ast
import atexit
import itertools
import json
import os
import subprocess
import sys
import threading
import uuid

from ..faults import FaultInjector

ANSWER_INSTRUCTION = "\nReturn only the requested final answer, without introductory text or formatting."
INVALID_CALL = {"error": "Invalid tool name or arguments"}
INVALID_ARGUMENTS = {"error": "Missing or unexpected tool arguments"}


# ---- Tool schemas from the published Python sources ----------------------------------------------

def _json_type(node) -> dict:
    simple = {"str": "string", "int": "integer", "float": "number", "bool": "boolean", "list": "array",
              "dict": "object"}
    if isinstance(node, ast.Subscript):
        label = ast.unparse(node.value).split(".")[-1]
        if label == "Optional":
            return _json_type(node.slice)
        if label in ("List", "list"):
            return {"type": "array", "items": _json_type(node.slice)}
        if label in ("Dict", "dict"):
            return {"type": "object"}
        if label == "Union":
            variants = [_json_type(n) for n in node.slice.elts]
            if all(v.get("type") in ("integer", "number") for v in variants):
                return {"type": "number"}
            return {"anyOf": variants}
    name = simple.get(ast.unparse(node) if node is not None else "")
    return {"type": name} if name else {}


def tool_schemas(source: bytes | str, public_tools: set) -> dict:
    """OpenAI-style function schemas of the public tools, derived from signatures and docstrings."""
    schemas = {}
    for function in ast.parse(source).body:
        if not isinstance(function, ast.FunctionDef) or function.name not in public_tools:
            continue
        args = function.args.args
        required = [a.arg for a in args[:len(args) - len(function.args.defaults)]]
        properties = {a.arg: _json_type(a.annotation) for a in args}
        description = (ast.get_docstring(function) or function.name.replace("_", " ")).split("\n\n", 1)[0].strip()
        schemas[function.name] = {"type": "function", "function": {
            "name": function.name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required}}}
    if schemas.keys() != public_tools:
        raise ValueError(f"missing public tool definitions: {sorted(public_tools - schemas.keys())}")
    return schemas


# ---- Sandboxed tool execution ------------------------------------------------------------------

class ToolWorker:
    """One sandboxed worker process (toolbench_worker.py) serving tool calls over stdin/stdout."""

    def __init__(self, task_file):
        self.lock = threading.Lock()
        environment = dict(os.environ, PYTHONHASHSEED="2026", PYTHONDONTWRITEBYTECODE="1",
                           PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
        self.process = subprocess.Popen([sys.executable, "-u", "-m", "bayes_recovery.environments.toolbench_worker",
                                         str(task_file)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                        env=environment)
        if json.loads(self.process.stdout.readline()) != {"ready": True}:
            raise RuntimeError("tool worker did not start")

    def request(self, message: dict):
        with self.lock:
            self.process.stdin.write(json.dumps(message) + "\n")
            self.process.stdin.flush()
            line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("tool worker exited")
        reply = json.loads(line)
        if "infrastructure_error" in reply:
            raise RuntimeError(reply["infrastructure_error"])
        return reply["result"]

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            self.process.wait(timeout=15)


class ToolExecutor:
    """A small pool of workers shared by concurrent episodes (one module instance per episode)."""

    def __init__(self, task_file, num_workers: int = 4):
        self.task_file, self.num_workers = task_file, num_workers
        self._workers, self._lock, self._next = [], threading.Lock(), itertools.count()
        atexit.register(self.close)

    def worker(self) -> ToolWorker:
        with self._lock:
            index = next(self._next) % self.num_workers
            if index == len(self._workers):
                self._workers.append(ToolWorker(self.task_file))
            return self._workers[index]

    def close(self):
        for worker in self._workers:
            worker.close()
        self._workers.clear()


# ---- Environment -------------------------------------------------------------------------------

class ToolBenchXEnv:
    def __init__(self, task: dict, condition: str, salt: str, executor: ToolExecutor):
        self.task_id = task["uid"]
        self.query = task["prompt"] + ANSWER_INSTRUCTION
        self.schemas = task["tools"]
        self.tools = [self.schemas[name] for name in sorted(self.schemas)]
        self.answer = task["answer"]
        self.faults = FaultInjector(self.task_id, condition, salt)
        self.executor = executor
        self.session = uuid.uuid4().hex
        self.worker = None

    @property
    def fault_reached(self) -> bool:
        return self.faults.fault_reached

    def call(self, tool: str, arguments):
        if tool not in self.schemas or not isinstance(arguments, dict):
            return dict(INVALID_CALL), False
        parameters = self.schemas[tool]["function"]["parameters"]
        if not set(parameters["required"]) <= arguments.keys() or not arguments.keys() <= parameters["properties"].keys():
            return dict(INVALID_ARGUMENTS), False
        error = self.faults.maybe_fail(tool)
        if error is not None:
            return error, True
        if self.worker is None:
            self.worker = self.executor.worker()
        return self.worker.request({"uid": self.task_id, "session": self.session, "name": tool, "args": arguments}), False

    def score(self, final_answer: str) -> bool:
        return final_answer.strip() == self.answer.strip()

    def close(self):
        if self.worker is not None:
            self.worker.request({"session": self.session, "close": True})
