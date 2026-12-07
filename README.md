# Failure Recovery for LLM Agents via Bayesian Tool-Status Estimation

Code, frozen parameters and per-episode results for the paper
*Failure Recovery for LLM Agents via Bayesian Tool-Status Estimation*.

When a tool call fails, an LLM agent has to decide whether to **retry** the same call or **switch** to another
tool. The right choice depends on a hidden tool status: a *transient* fault recovers if the call is repeated,
while a *persistent* fault only wastes the tool-call budget. Both can produce the same first error message.

![Problem setting](docs/figures/problem_setting.png)

We treat recovery as estimating this hidden status. After every service error, a **Bayes filter** updates
the belief that the fault is transient from the errors observed on the tool so far. The policy then
compares **action completion rates** for the two candidates, a retry of the failed call and a call to a
different tool proposed by the LLM. These rates are measured on development data by branching the same
episode at the same failure point. The candidate with the larger expected completion rate is executed
exactly as proposed. The LLM only proposes the alternative call and carries out the rest of the task.
No model weights are trained.

## Method in brief

Hidden tool status $z \in \{N, T, P\}$ (normal, transient, persistent). The errors $e_1, \dots, e_t$
observed on one tool are mapped to six categories (`tool_status.error_category`), and $g$ is the tool group.

**Bayes filter** (`bayes_filter.py`). The prior $\pi$, the likelihood $L_z(e)$ and the recovery rate
$q_g$ are estimated from development probes (Eqs. 1–3). The belief is then updated as

$$
b_1=\frac{\pi L_T(e_1)}{\pi L_T(e_1)+(1-\pi)L_P(e_1)},\qquad
b_t=\frac{b_{t-1}(1-q_g)L_T(e_t)}{b_{t-1}(1-q_g)L_T(e_t)+(1-b_{t-1})L_P(e_t)} .
$$

**Action completion rates** (`completion_rates.py`). $\hat\mu_{z,a,g,r}$ is the fraction of development
episodes that complete the task after action $a$ at a failure point with true state $z$. Here $g$ is the
tool group and $r$ is the remaining-budget bin. Rates are smoothed hierarchically with strength $\lambda$ (Eq. 6).

**Policy** (`recovery_policy.py`, Algorithm 1). The policy chooses

$$
Q_t(a)=b_t\,\hat\mu_{T,a,g,r}+(1-b_t)\,\hat\mu_{P,a,g,r},\qquad a^\ast=\arg\max_{a\in\{\text{retry},\,\text{alt}\}} Q_t(a).
$$

Ties go to the alternative. When no valid alternative exists, the policy retries.

## Main results

Final task success rate (%) on 261 ToolBench-X tasks × 4 fault conditions (1,044 runs per method).

| Method | Gemma 4 E4B | Nemotron 3 Nano 4B | Qwen3.5-4B |
|---|---:|---:|---:|
| Base LLM | 20.6 | 37.6 | 38.3 |
| Fixed retry (3 times) | 37.3 | 39.0 | 32.5 |
| Fixed retry (2 times) | 37.9 | 38.6 | 34.0 |
| Self-reflection | 22.4 | 33.7 | 28.6 |
| BTM | 46.4 | 38.4 | 37.5 |
| **Ours** | **47.1** | **40.0** | **42.7** |

`bayes-recovery report` recomputes this table, the fault-type breakdown (Fig. 3), the component analysis
(Table 3) and the hyperparameter sweep (Table 4) from the released per-episode results.

## Paper → code

| Paper | Code |
|---|---|
| tool status $z\in\{N,T,P\}$, fault conditions S0–S3 | `tool_status.py`: `NORMAL`, `TRANSIENT`, `PERSISTENT`, `FAULT_CONDITIONS` |
| error observation $e_t$, tool group $g$ | `tool_status.error_category`, `tool_status.tool_group` |
| $\pi$, $L_z(e)$, $q_g$ (Eqs. 1–3) | `bayes_filter.fit_bayes_filter` → `BayesFilterParams(prior_transient, likelihood, recovery_rate)` |
| belief $b_t$ (Eqs. 4–5) | `bayes_filter.transient_belief` |
| completion rate $\hat\mu_{z,a,g,r}$ (Eq. 6), budget bin $r$ | `completion_rates.CompletionTable.rate`, `completion_rates.budget_bin` |
| $Q_t(a)$ (Eq. 7), Algorithm 1 | `recovery_policy.BayesRecoveryPolicy.expected_completion`, `.on_error` |
| candidates $c_{\text{retry}}$, $c_{\text{alt}}$ | `agent.ToolCallingAgent.last_call`, `.propose_alternative` |
| probes, branching at the same failure point | `construction.Construction.collect_probes`, `.branch_episode` |
| $\lambda$, $H$, $\kappa$ | `PolicyVariant.completion_smoothing`, `.history_length`, `.recovery_smoothing` |
| controlled service faults | `faults.FaultInjector` |

Method names used in commands and result files:

| Paper | Name |
|---|---|
| Base LLM / Fixed retry (3, 2 times) / Self-reflection / BTM | `base_llm` / `fixed_retry_3`, `fixed_retry_2` / `self_reflection` / `btm` |
| Ours | `bayes_recovery` |
| Prior only / First error only ($H=1$) | `prior_only` / `first_error_only` |
| w/o $(1-q_g)$ / w/o tool group & budget | `no_recovery_transition` / `no_group_budget` |
| $\lambda=4, 64$ / $H=2$ / $\kappa=0, 60$ (validation sweep) | `lambda4`, `lambda64` / `history2` / `kappa0`, `kappa60` |

## Repository structure

```
configs/
  experiment.yaml          budget, token limits, fault environment, λ/H/κ, random-number salts, vLLM args
  models/*.yaml            Gemma 4 E4B, Nemotron 3 Nano 4B, Qwen3.5-4B: pinned revision and vLLM parser args
data/splits/               task identifiers: development pool (500) and evaluation set (261)
results/
  episodes/<model>.csv     one row per evaluation episode (10 methods × 1,044 runs)
  validation_sweep.csv     validation successes per hyperparameter setting (Table 4)
  parameters/<model>/      frozen parameters used in the paper
scripts/
  prepare_data.py          download the benchmarks at pinned revisions, build data/tasks/*.jsonl
  serve_vllm.py            start a vLLM server with the paper's settings
src/bayes_recovery/
  tool_status.py           z, fault conditions, error categories, tool groups
  bayes_filter.py          π, L_z(e), q_g and the belief b_t
  completion_rates.py      action completion rates μ_{z,a,g,r}
  recovery_policy.py       Q_t(a), Algorithm 1, ablation and hyperparameter variants
  agent.py                 tool-calling agent, prompts, alternative-call proposal
  baselines.py             fixed retry, self-reflection, BTM
  episode.py               one episode: agent loop + controlled fault + recovery policy
  faults.py                transient / persistent service faults
  environments/            ToolBench-X (sandboxed Python tools) and ToolMaze (development only)
  construction.py          recovery policy construction on development data
  evaluation.py            evaluation (Tables 2–3) and validation sweep (Table 4)
  reporting.py             tables and figure data from per-episode results
  runner.py                resumable parallel episode runner; method name → policy
  llm_client.py            OpenAI-compatible client with a deterministic response cache
  cli.py, config.py, tasks.py, utils.py
tests/                     unit tests; the reporting tests check the paper's numbers
```

## Installation

Python ≥ 3.10.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                          # CPU only, a few seconds
```

Serving the models needs vLLM 0.34.0. Install it in a separate environment, because it has its own
PyTorch/CUDA requirements:

```bash
python -m venv .venv-vllm && .venv-vllm/bin/pip install vllm==0.34.0
```

The ToolBench-X tools run in a sandboxed worker process. With `libseccomp` installed
(`apt install libseccomp2`), network, file and process system calls are blocked. Without it, the worker
prints a warning and runs without that isolation.

## Reproducing the paper

### 1. Tables from the released results (no GPU, no download)

```bash
bayes-recovery report                      # Tables 2–4 and the data of Fig. 3
```

### 2. Data

```bash
python scripts/prepare_data.py             # ~90 MB
```

This downloads ToolBench-X (`tasks.zip`, `tools.zip`, `tools_exception.zip`; SHA-256 checked), the ToolMaze
engine and judge, and the ToolMaze C2–C4 task files, all at pinned revisions. It then writes
`data/tasks/development_pool.jsonl` (350 tasks) and `data/tasks/evaluation_261.jsonl` (261 tasks).
`--evaluation-only` skips ToolMaze, which only the development stage uses.

### 3. Model servers

Run one server per GPU; the paper used two RTX 3090 GPUs. The weights are downloaded at the pinned revision
into `models/<model>/` on first start.

```bash
.venv-vllm/bin/python scripts/serve_vllm.py --model gemma4_e4b --gpu 0 --port 8000
.venv-vllm/bin/python scripts/serve_vllm.py --model gemma4_e4b --gpu 1 --port 8001
```

Models: `gemma4_e4b`, `nemotron3_nano_4b`, `qwen35_4b`.

### 4. Evaluation with the paper's frozen parameters

```bash
bayes-recovery evaluate --model gemma4_e4b \
    --endpoint http://127.0.0.1:8000 --endpoint http://127.0.0.1:8001
bayes-recovery report --source runs
```

This runs the six methods of Table 2 and the four variants of Table 3, 1,044 episodes each. Episodes are
written to `runs/<model>/evaluation/<method>/` and skipped when they already exist, so an interrupted
run resumes where it stopped. Use `--methods` to run a subset.

### 5. Full pipeline from development data

```bash
E="--endpoint http://127.0.0.1:8000 --endpoint http://127.0.0.1:8001"
bayes-recovery construct --model gemma4_e4b $E
bayes-recovery evaluate  --model gemma4_e4b $E --parameters runs/gemma4_e4b/parameters
bayes-recovery sweep     --model gemma4_e4b $E --parameters runs/gemma4_e4b/parameters
bayes-recovery report --source runs
```

`construct` performs recovery policy construction (Sect. 4.2–4.3) and uses only the 350 development tasks:

1. Base-LLM runs on the development tasks under one transient (S0) and one persistent (S1) fault
   (700 episodes). These give the BTM statistics and, for ToolBench-X, the calls that reach the fault.
2. Probes: after the fault, the failed tool is called again with the same arguments (4 conditions × 4
   repeats per task). With the fault-state labels, the probes give $\pi$, $L_z(e)$ and $q_g$.
3. Inner collection on the 280 fit tasks: a reference run with an empty completion table. At its first
   two failure points with a valid alternative, the run is branched into a forced retry and a forced
   alternative; both continue to the end of the episode.
4. Final collection on all 350 tasks, with the inner policy frozen as the collection policy. The filter
   is re-estimated on the 350 tasks.

The parameters are written to `runs/<model>/parameters/`. `sweep` runs the seven settings of Table 4 on the
70 validation tasks × S0, S1 with the parameters estimated on the 280 fit tasks.

### Determinism

Decoding is greedy (temperature 0, seed 2026). Fault draws, tool groups and cache keys are SHA-256 hashes
of their inputs, so every method sees the same fault for a given task and condition.

All model responses are cached in `runs/<model>/llm_cache/`, keyed by the full request. A finished run can
therefore be re-scored exactly, and methods share the conversation prefix up to the first fault.

vLLM outputs can still differ across GPU types, drivers or batch compositions. A new run can therefore
differ slightly from the paper's numbers. The released per-episode results reproduce them exactly.

This code was checked against the code that produced the paper. Replaying all 31,320 evaluation episodes
(3 models × 10 methods × 1,044 runs) from the original response caches gives identical requests, tool
calls, recovery decisions and outcomes.

## Experimental settings

| Setting | Value |
|---|---|
| Tool-call budget | 20 per episode |
| Context length | 8,192 tokens; thinking disabled |
| Decoding | temperature 0, seed 2026 |
| Output limit, actions and alternative proposals | 220 tokens (development, validation), 512 (evaluation) |
| Output limit, route proposal / reflection (baselines) | 160 / 96 tokens |
| Fault conditions | S0, S2 transient; S1, S3 persistent (development and validation use S0, S1) |
| Recovery probability of a transient fault | 0.3 or 0.7 by tool group |
| P(Timeout \| T), P(Timeout \| P) | 0.65, 0.35 (otherwise "Service unavailable") |
| Defaults | λ = 16, H = all, κ = 6 |

The fault is placed on the first tool the agent calls validly; in ToolMaze, only the task's branch-entry
tools are eligible. Argument errors are returned to the LLM without a recovery decision. The error history
of a tool is cleared when that tool succeeds.

Development ToolBench-X tasks use the benchmark's hazard implementations with its own fault injection
disabled. The evaluation uses the released normal implementations.

## Released files

`results/episodes/<model>.csv` has one row per episode:
`model, method, task_id, workflow, condition, fault_state, success, fault_reached, tool_calls, llm_calls,
total_tokens, stop`. The `stop` column is `final`, `budget` or `context_limit`.

`results/validation_sweep.csv` has one row per model and setting:
`setting, completion_smoothing, history_length, recovery_smoothing, episodes, successes, tool_calls,
llm_calls, total_tokens`.

`results/parameters/<model>/` holds the frozen parameters:

| File | Contents |
|---|---|
| `filter.json` | $\pi$, $L_z(e)$, $q_g$ and the recovery counts, from the 350 development tasks |
| `completion.json` | branch-outcome counts per cell `z`, `z/g`, `z/g/r`, from the 350 development tasks |
| `filter_inner.json`, `completion_inner.json` | the same from the 280 fit tasks (validation sweep; collection policy) |
| `tool_memory.json` | BTM statistics from the base-LLM development runs |

## Benchmarks and licenses

This repository contains task identifiers, per-episode outcomes and estimated parameters only. The
benchmarks are downloaded from their original sources by `scripts/prepare_data.py` and remain under
their own terms:

- [ToolBench-X](https://huggingface.co/datasets/Foreverskyou/ToolBench-X) may be used for academic research only and may not be redistributed.
- [ToolMaze](https://github.com/Zhudongsheng75/ToolMaze) ([data](https://huggingface.co/datasets/dongsheng/ToolMaze)): see the original repository.

The BTM baseline follows Bench2Robust's Bayesian Tool Memory, adapted to this fault environment.

No license has been chosen for this code yet.

## Citation

```bibtex
@misc{kim2026bayesrecovery,
  title  = {Failure Recovery for {LLM} Agents via Bayesian Tool-Status Estimation},
  author = {Kim, Juhyung},
  year   = {2026}
}
```
