"""Task sets (paper Sect. 5, "Development data" and "Benchmark and fault environment").

* development pool: 500 tasks = ToolMaze C2/C3/C4 (300) + ToolBench-X (200)
    - fit         280 tasks   internal estimation (inner completion table, filter for validation)
    - validation   70 tasks   validation runs / hyperparameter sweep
    - development 350 tasks   fit + validation; final parameters are re-estimated on these
    - previous_test 150 tasks evaluation set of earlier experiments; not used in the paper
* evaluation: 261 ToolBench-X tasks not used in development or earlier experiments

data/splits/*.csv store only task identifiers; scripts/prepare_data.py downloads the public
benchmarks and writes the full task records to data/tasks/*.jsonl.
"""
import csv
import json
from functools import lru_cache

from .config import REPO_ROOT

SPLITS_DIR = REPO_ROOT / "data/splits"
TASKS_DIR = REPO_ROOT / "data/tasks"
DEVELOPMENT_TASKS = TASKS_DIR / "development_pool.jsonl"
EVALUATION_TASKS = TASKS_DIR / "evaluation_261.jsonl"


def _read_csv(name: str) -> list[dict]:
    with (SPLITS_DIR / name).open() as handle:
        return list(csv.DictReader(handle))


@lru_cache(maxsize=2)
def _read_jsonl(path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `python scripts/prepare_data.py` first")
    with path.open() as handle:
        return {task["uid"]: task for task in map(json.loads, handle)}


def development_pool() -> dict:
    return _read_jsonl(DEVELOPMENT_TASKS)


def evaluation_tasks() -> dict:
    return _read_jsonl(EVALUATION_TASKS)


def split(name: str) -> list[str]:
    """Task identifiers of a development split: fit, validation or development (= fit + validation)."""
    rows = _read_csv("development_pool.csv")
    roles = {"fit": {"fit"}, "validation": {"validation"}, "development": {"fit", "validation"}}[name]
    return sorted(row["uid"] for row in rows if row["role"] in roles)


def evaluation_ids() -> list[str]:
    return sorted(row["uid"] for row in _read_csv("evaluation_261.csv"))


def workflows() -> dict:
    """Workflow of every task: sequential / parallel / mixture (ToolBench-X) or C2 / C3 / C4 (ToolMaze)."""
    return {row["uid"]: row["workflow"] for name in ("development_pool.csv", "evaluation_261.csv")
            for row in _read_csv(name)}
