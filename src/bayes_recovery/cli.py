"""Command-line interface.

    bayes-recovery construct --model gemma4_e4b --endpoint http://127.0.0.1:8000
    bayes-recovery evaluate  --model gemma4_e4b --endpoint http://127.0.0.1:8000 [--methods ...]
    bayes-recovery sweep     --model gemma4_e4b --endpoint http://127.0.0.1:8000
    bayes-recovery report    [--source results|runs] [--output tables.md]

Start the vLLM servers first (scripts/serve_vllm.py); several --endpoint values spread the episodes
over several servers of the same model.
"""
import argparse
from pathlib import Path

from .config import REPO_ROOT, available_models, load_model
from .llm_client import ClientFactory


def client_factory(model_name: str, endpoints, run_dir: Path) -> ClientFactory:
    model = load_model(model_name)
    return ClientFactory(endpoints, model=model.repo, namespace=model.cache_namespace,
                         cache_dir=run_dir / "llm_cache", chat_template_kwargs=model.chat_template_kwargs)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="bayes-recovery", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def add_run_options(command, parameters: bool):
        command.add_argument("--model", required=True, choices=available_models())
        command.add_argument("--endpoint", action="append", required=True,
                             help="OpenAI-compatible server URL; repeat for several servers")
        command.add_argument("--workers", type=int, default=16, help="episodes run in parallel")
        command.add_argument("--run-dir", type=Path, help="output directory (default: runs/<model>)")
        if parameters:
            command.add_argument("--parameters", type=Path,
                                 help="frozen parameters (default: results/parameters/<model>, the paper's; "
                                      "use runs/<model>/parameters after `construct`)")

    add_run_options(commands.add_parser("construct", help="recovery policy construction on development data"), False)
    evaluate = commands.add_parser("evaluate", help="main comparison and component analysis (261 tasks x S0-S3)")
    add_run_options(evaluate, True)
    evaluate.add_argument("--methods", nargs="+", help="default: the six methods of Table 2 and the ablations")
    add_run_options(commands.add_parser("sweep", help="validation sweep of lambda, H and kappa (Table 4)"), True)
    report = commands.add_parser("report", help="print Tables 2-4 and the data of Fig. 3")
    report.add_argument("--source", choices=("results", "runs"), default="results",
                        help="released per-episode results, or your own runs/ (also writes runs/<model>/episodes.csv)")
    report.add_argument("--output", type=Path, help="also write the tables to this file")
    args = parser.parse_args(argv)

    if args.command == "report":
        from .reporting import EPISODE_FIELDS, load_episodes, load_sweep, render, write_csv
        episodes = load_episodes(args.source)
        if args.source == "runs":        # same per-episode format as results/episodes/<model>.csv
            for model, rows in episodes.items():
                write_csv(REPO_ROOT / "runs" / model / "episodes.csv", rows, EPISODE_FIELDS)
        text = render(episodes, load_sweep(args.source))
        print(text)
        if args.output:
            args.output.write_text(text)
        return

    run_dir = args.run_dir or REPO_ROOT / "runs" / args.model
    clients = client_factory(args.model, args.endpoint, run_dir)
    if args.command == "construct":
        from .construction import Construction
        Construction(args.model, clients, run_dir, args.workers).run()
        return
    from .evaluation import Evaluation
    parameters = args.parameters or REPO_ROOT / "results/parameters" / args.model
    evaluation = Evaluation(args.model, clients, parameters, run_dir, args.workers)
    if args.command == "evaluate":
        evaluation.evaluate(*([args.methods] if args.methods else []))
    else:
        evaluation.validation_sweep()


if __name__ == "__main__":
    main()
