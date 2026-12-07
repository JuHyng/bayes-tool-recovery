"""Tables and figure of the paper from per-episode results.

Results come either from the released CSV files (results/episodes/<model>.csv,
results/validation_sweep.csv) or from your own runs (runs/<model>/evaluation, runs/<model>/validation).

    Table 2   final task success rate (%) of the six methods
    Fig. 3    success-count difference to BTM by fault type (Ours - BTM)
    Table 3   component analysis (difference in percentage points from the full method)
    Table 4   validation successes per hyperparameter value
"""
import csv
from collections import defaultdict
from pathlib import Path

from .config import REPO_ROOT
from .evaluation import ABLATIONS, MAIN_METHODS, SWEEP
from .tasks import workflows
from .tool_status import PERSISTENT, TRANSIENT, fault_state
from .utils import read_json

MODELS = {"gemma4_e4b": "Gemma", "nemotron3_nano_4b": "Nemotron", "qwen35_4b": "Qwen3.5"}
METHOD_LABELS = {"base_llm": "Base LLM", "fixed_retry_3": "Fixed retry (3 times)",
                 "fixed_retry_2": "Fixed retry (2 times)", "self_reflection": "Self-reflection", "btm": "BTM",
                 "bayes_recovery": "Ours"}
ABLATION_LABELS = {"prior_only": "Prior only", "first_error_only": "First error only",
                   "no_recovery_transition": "w/o (1 - q_g)", "no_group_budget": "w/o tool group & budget"}
SWEEP_LABELS = {"completion_smoothing": ("lambda (completion smoothing)", "4/16/64"),
                "history_length": ("H (error-history length)", "1/2/all"),
                "recovery_smoothing": ("kappa (recovery smoothing)", "0/6/60")}
RESULTS_DIR = REPO_ROOT / "results"
EPISODE_FIELDS = ("model", "method", "task_id", "workflow", "condition", "fault_state", "success",
                  "fault_reached", "tool_calls", "llm_calls", "total_tokens", "stop")


# ---- loading ------------------------------------------------------------------------------------

def episode_row(model: str, record: dict, workflow: str) -> dict:
    """One CSV row of an episode record written by episode.run_episode."""
    usage = record["usage"]
    return dict(model=model, method=record["method"], task_id=record["task_id"], workflow=workflow,
                condition=record["condition"], fault_state=fault_state(record["condition"]),
                success=int(record["success"]), fault_reached=int(record["fault_reached"]),
                tool_calls=record["num_calls"], llm_calls=usage["llm_calls"], total_tokens=usage["total_tokens"],
                stop=record["stop"])


def rows_from_runs(model: str, run_dir, stage: str = "evaluation") -> list[dict]:
    """Collect the episode files of runs/<model>/<stage>/<method>/*.json as rows."""
    workflow = workflows()
    return [episode_row(model, record, workflow[record["task_id"]])
            for record in map(read_json, sorted(Path(run_dir, stage).glob("*/*.json")))]


def read_csv(path) -> list[dict]:
    with open(path) as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_episodes(source: str = "results", models=MODELS) -> dict:
    """{model: rows}; source is "results" (released CSV) or "runs" (runs/<model>/evaluation)."""
    if source == "results":
        return {m: read_csv(RESULTS_DIR / "episodes" / f"{m}.csv") for m in models
                if (RESULTS_DIR / "episodes" / f"{m}.csv").exists()}
    return {m: rows_from_runs(m, REPO_ROOT / "runs" / m) for m in models if (REPO_ROOT / "runs" / m / "evaluation").exists()}


def load_sweep(source: str = "results", models=MODELS) -> dict:
    """{model: {setting: successes}} of the validation sweep."""
    sweep = defaultdict(dict)
    if source == "results":
        for row in read_csv(RESULTS_DIR / "validation_sweep.csv"):
            sweep[row["model"]][row["setting"]] = int(row["successes"])
        return dict(sweep)
    for model in models:
        for row in rows_from_runs(model, REPO_ROOT / "runs" / model, "validation"):
            sweep[model][row["method"]] = sweep[model].get(row["method"], 0) + int(row["success"])
    return dict(sweep)


# ---- statistics -----------------------------------------------------------------------------------

def successes(rows, method: str, state: str | None = None) -> tuple[int, int]:
    selected = [r for r in rows if r["method"] == method and (state is None or r["fault_state"] == state)]
    return sum(int(r["success"]) for r in selected), len(selected)


def success_rate(rows, method: str) -> float:
    passed, total = successes(rows, method)
    return 100 * passed / total if total else float("nan")


def main_table(episodes: dict) -> dict:
    """Table 2: {method: {model: success rate (%)}}."""
    return {method: {m: success_rate(rows, method) for m, rows in episodes.items()} for method in MAIN_METHODS}


def fault_type_difference(episodes: dict) -> dict:
    """Fig. 3: {model: {"T": count difference, "P": count difference}} of Ours - BTM."""
    return {m: {state: successes(rows, "bayes_recovery", state)[0] - successes(rows, "btm", state)[0]
                for state in (TRANSIENT, PERSISTENT)} for m, rows in episodes.items()}


def ablation_table(episodes: dict) -> dict:
    """Table 3: {variant: {model: difference in percentage points from Ours}}."""
    return {variant: {m: success_rate(rows, variant) - success_rate(rows, "bayes_recovery")
                      for m, rows in episodes.items()} for variant in ABLATIONS}


def sweep_table(sweep: dict) -> dict:
    """Table 4: {hyperparameter: {model: [successes for each value]}}."""
    return {name: {m: [sweep[m].get(s, "-") for s in settings] for m in sweep} for name, settings in SWEEP.items()}


# ---- rendering ----------------------------------------------------------------------------------

def _markdown(header, rows) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def render(episodes: dict, sweep: dict | None = None) -> str:
    models = list(episodes)
    labels = [MODELS[m] for m in models]
    parts = []
    table = main_table(episodes)
    parts.append("Table 2. Final task success rate (%)\n\n" + _markdown(
        ["Method", *labels], [[METHOD_LABELS[k], *(_rate(table[k][m]) for m in models)] for k in MAIN_METHODS]))
    def available(methods):
        return all(successes(rows, method)[1] for rows in episodes.values() for method in methods)

    if available(("btm", "bayes_recovery")):
        difference = fault_type_difference(episodes)
        parts.append("Fig. 3. Success-count difference to BTM by fault type (Ours - BTM)\n\n" + _markdown(
            ["Fault type", *labels], [[name, *(f"{difference[m][state]:+d}" for m in models)] for name, state in
                                      (("Transient (T)", TRANSIENT), ("Persistent (P)", PERSISTENT))]))
    if available(("bayes_recovery", *ABLATIONS)):
        ablation = ablation_table(episodes)
        parts.append("Table 3. Component analysis (difference in percentage points from Ours)\n\n" + _markdown(
            ["Setting", *labels],
            [["Ours (full), success rate", *(_rate(table["bayes_recovery"][m]) for m in models)]] +
            [[ABLATION_LABELS[v], *(_signed(ablation[v][m]) for m in models)] for v in ABLATIONS]))
    if sweep:
        hyper = sweep_table(sweep)
        sweep_models = [m for m in MODELS if m in sweep]
        parts.append("Table 4. Validation successes (out of 140 runs) per hyperparameter value\n\n" + _markdown(
            ["Hyperparameter", "Values", *(MODELS[m] for m in sweep_models)],
            [[*SWEEP_LABELS[name], *("/".join(map(str, hyper[name][m])) for m in sweep_models)] for name in SWEEP]))
    return "\n\n".join(parts) + "\n"


def _rate(value: float) -> str:
    return "-" if value != value else f"{value:.1f}"          # NaN: method not run


def _signed(value: float) -> str:
    text = f"{value:+.1f}"
    return "-" if value != value else "0.0" if text in ("+0.0", "-0.0") else text
