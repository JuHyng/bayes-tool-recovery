"""Start a vLLM OpenAI-compatible server for one model with the paper's settings.

    python scripts/serve_vllm.py --model gemma4_e4b --gpu 0 --port 8000
    python scripts/serve_vllm.py --model gemma4_e4b --gpu 1 --port 8001     # second server, same model

The model is downloaded at the pinned revision into models/<name>/ on first use (huggingface_hub).
vLLM 0.34.0 must be installed separately (see README); it is not a dependency of this package.
"""
import argparse
import fcntl
import os
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from bayes_recovery.config import available_models, experiment, load_model  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=available_models())
    parser.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES for this server")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--dry-run", action="store_true", help="only print the command")
    args = parser.parse_args()

    model = load_model(args.model)
    model_dir = REPO_ROOT / "models" / args.model
    if not args.dry_run:
        model_dir.parent.mkdir(parents=True, exist_ok=True)
        with open(model_dir.parent / f".{args.model}.lock", "a") as lock:   # two servers may start together
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not (model_dir / ".revision").exists():
                from huggingface_hub import snapshot_download
                snapshot_download(model.repo, revision=model.revision, local_dir=model_dir)
                (model_dir / ".revision").write_text(model.revision)
    # Prefer the vllm executable of the Python environment running this script.
    vllm = shutil.which("vllm", path=str(Path(sys.executable).parent)) or "vllm"
    command = [vllm, "serve", str(model_dir), "--served-model-name", model.repo, "--host", "127.0.0.1",
               "--port", str(args.port), *experiment()["serve_args"],
               *(arg.format(model_dir=model_dir) for arg in model.serve_args)]
    print(" ".join(command), flush=True)
    if not args.dry_run:
        os.execvpe(command[0], command, dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, VLLM_NO_USAGE_STATS="1"))


if __name__ == "__main__":
    main()
