"""Download the public benchmarks at the pinned revisions and build data/tasks/*.jsonl.

    python scripts/prepare_data.py            # everything (ToolBench-X, ToolMaze code and data, task files)
    python scripts/prepare_data.py --evaluation-only   # only what the 261-task evaluation needs

Downloads (nothing else is fetched):
  * ToolBench-X  huggingface.co/datasets/Foreverskyou/ToolBench-X   tasks.zip, tools.zip, tools_exception.zip
  * ToolMaze     github.com/Zhudongsheng75/ToolMaze (engine and judge, development only)
                 huggingface.co/datasets/dongsheng/ToolMaze  templates and perturbed tasks of C2-C4
Outputs:
  data/raw/toolbench_x/*.zip, data/raw/toolmaze/, third_party/ToolMaze/
  data/tasks/development_pool.jsonl   350 development tasks (fit + validation)
  data/tasks/evaluation_261.jsonl     261 evaluation tasks
"""
import argparse
import csv
import hashlib
import io
import json
import shutil
import sys
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from bayes_recovery.environments.toolbench_x import tool_schemas  # noqa: E402

RAW = REPO_ROOT / "data/raw"
TASKS = REPO_ROOT / "data/tasks"
SPLITS = REPO_ROOT / "data/splits"

TOOLBENCH_X = dict(repo="Foreverskyou/ToolBench-X", revision="faaf5e8f7b71206c7fe60d015460dc5433fc0185", files={
    "tasks.zip": "bd344e4d81a0afa13b6e599b6ca042f18abb8895eef5dec8017e2d1080a72dc9",
    "tools.zip": "a5faa1387f806d75e8ebddda9b40e9d5d85f58ccba8b7944b8011da158f23d62",
    "tools_exception.zip": "661416c9f0544316f5cc226089c6a68cd8f5edfc0e26ef68ff02b9396851166a"})
TOOLMAZE_CODE = dict(repo="Zhudongsheng75/ToolMaze", revision="f8620d841b67a72ac921caee9df87af6ab9befbb")
TOOLMAZE_DATA = dict(repo="dongsheng/ToolMaze", revision="08b0239a98b0b07839d673f5bc0ef7d836db9296",
                     levels=("c2", "c3", "c4"), modes=("P0", "P1", "P2"))


def fetch(url: str) -> bytes:
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                return response.read()
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 23), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---- downloads ----------------------------------------------------------------------------------

def download_toolbench_x() -> None:
    folder = RAW / "toolbench_x"
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in TOOLBENCH_X["files"].items():
        path = folder / name
        if not path.exists() or sha256(path) != expected:
            print("downloading ToolBench-X", name, flush=True)
            path.write_bytes(fetch(f"https://huggingface.co/datasets/{TOOLBENCH_X['repo']}/resolve/"
                                   f"{TOOLBENCH_X['revision']}/{name}"))
        if sha256(path) != expected:
            raise IOError(f"checksum mismatch: {path}")


def download_toolmaze_code() -> None:
    target, revision = REPO_ROOT / "third_party/ToolMaze", TOOLMAZE_CODE["revision"]
    if (target / ".revision").exists() and (target / ".revision").read_text() == revision:
        return
    print("downloading ToolMaze code", revision[:12], flush=True)
    archive = fetch(f"https://codeload.github.com/{TOOLMAZE_CODE['repo']}/tar.gz/{revision}")
    shutil.rmtree(target, ignore_errors=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(target.parent, filter="data")
    (target.parent / f"ToolMaze-{revision}").rename(target)
    (target / ".revision").write_text(revision)


def download_toolmaze_data() -> None:
    repo, revision = TOOLMAZE_DATA["repo"], TOOLMAZE_DATA["revision"]
    files = []
    for level in TOOLMAZE_DATA["levels"]:
        for folder in ("templates", "perturbed_tasks"):
            listing = fetch(f"https://huggingface.co/api/datasets/{repo}/tree/{revision}/{folder}/{level}?limit=1000")
            for entry in json.loads(listing):
                path = entry["path"]
                if path.endswith(".json") and (folder == "templates" or
                                               path.endswith(tuple(f"_{m}.json" for m in TOOLMAZE_DATA["modes"]))):
                    files.append((path, entry["size"]))

    def save(item):
        path, size = item
        target = RAW / "toolmaze" / path
        if target.exists() and target.stat().st_size == size:
            return
        blob = fetch(f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}")
        if len(blob) != size:
            raise IOError(f"size mismatch: {path}")
        json.loads(blob)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(blob)

    print(f"downloading {len(files)} ToolMaze task files", flush=True)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(save, files))


# ---- task files ---------------------------------------------------------------------------------

def toolbench_x_task(row: dict, tasks: ZipFile, tools: ZipFile, archive: str, development: bool) -> dict:
    member, task_id = row["task_source"].split("#")
    task, = (t for t in json.loads(tasks.read(member))["tasks"] if t["id"] == task_id)
    public = {t if isinstance(t, str) else t["tool_name"] for t in task["tools_used"]}
    return dict(uid=row["uid"], dataset="ToolBench-X", workflow=row["workflow"], group=row["group"],
                prompt=task["user_prompt"], answer=task["final_answer"],
                tools=tool_schemas(tools.read(row["tool_source"]), public),
                tool_source=f"{archive}!{row['tool_source']}", hazards_disabled=development)


def write_jsonl(path: Path, records) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    print("wrote", path.relative_to(REPO_ROOT), flush=True)


def build_tasks(evaluation_only: bool) -> None:
    raw = RAW.relative_to(REPO_ROOT)
    with ZipFile(RAW / "toolbench_x/tasks.zip") as tasks:
        with ZipFile(RAW / "toolbench_x/tools.zip") as tools, (SPLITS / "evaluation_261.csv").open() as handle:
            write_jsonl(TASKS / "evaluation_261.jsonl",
                        [toolbench_x_task(row, tasks, tools, f"{raw}/toolbench_x/tools.zip", False)
                         for row in csv.DictReader(handle)])
        if evaluation_only:
            return
        records = []
        with ZipFile(RAW / "toolbench_x/tools_exception.zip") as tools, \
                (SPLITS / "development_pool.csv").open() as handle:
            for row in csv.DictReader(handle):
                if row["role"] not in ("fit", "validation"):
                    continue          # the 150 tasks of earlier experiments are not used in the paper
                if row["dataset"] == "ToolBench-X":
                    records.append(toolbench_x_task(row, tasks, tools, f"{raw}/toolbench_x/tools_exception.zip",
                                                    True))
                else:
                    task_id = Path(row["task_source"]).name.removesuffix("_P0.json")
                    assert (RAW / "toolmaze" / row["task_source"]).exists(), row["task_source"]
                    records.append(dict(uid=row["uid"], dataset="ToolMaze", workflow=row["workflow"],
                                        group=row["group"], task_id=task_id))
        write_jsonl(TASKS / "development_pool.jsonl", records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--evaluation-only", action="store_true",
                        help="skip ToolMaze and the development task file (enough for `evaluate` and `report`)")
    args = parser.parse_args()
    download_toolbench_x()
    if not args.evaluation_only:
        download_toolmaze_code()
        download_toolmaze_data()
    build_tasks(args.evaluation_only)


if __name__ == "__main__":
    main()
