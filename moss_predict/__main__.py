"""Command line entrypoints for the feature-only paper reproduction."""
import argparse
import json
from pathlib import Path
from .data import experiment, read_json, unpack, validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare-data")
    prepare.add_argument("--archive", required=True)
    prepare.add_argument("--destination", default="data/features")
    for name in ["validate", "list", "train", "baseline", "summarize", "shap", "external", "figures"]:
        child = commands.add_parser(name)
        child.add_argument("--data", default="data/features")
        if name not in ["validate", "list"]:
            child.add_argument("--output", default="results/paper")
        if name in ["train", "shap"]:
            child.add_argument("--experiment", default="IS_dft_without_mb")
        if name == "train":
            child.add_argument("--all", action="store_true")
            child.add_argument("--resume", action="store_true")
            child.add_argument("--retune", action="store_true")
            child.add_argument("--model-type", default="adaboost",
                               choices=["adaboost", "rf", "gb", "xgboost", "mlp", "svm", "svr"])
            child.add_argument("--jobs", type=int, default=1)
        if name == "baseline":
            child.add_argument("--mode", choices=["frozen", "ols-diagnostic"], default="frozen")
        if name in ["shap", "external", "summarize", "figures"]:
            child.add_argument("--runs", default="results/paper")
        if name == "shap":
            child.add_argument("--historical", action="store_true")
            child.add_argument("--subset", default="all")
            child.add_argument("--fold", type=int, choices=range(5))
            child.add_argument("--max-samples-per-fold", type=int)
            child.add_argument("--background-size", type=int, default=50)
            child.add_argument("--nsamples", type=int)
        if name == "external":
            child.add_argument("--mode", choices=["historical", "refit"], default="refit")
    args = parser.parse_args()
    if args.command == "prepare-data":
        manifest = unpack(args.archive, args.destination)
        print(json.dumps({"status": "passed", "schema": manifest["schema"]}))
        return
    manifest = validate(args.data)
    if args.command == "validate":
        print(json.dumps({"status": "passed", "files": len(manifest["files"])+2}))
    elif args.command == "list":
        for entry in manifest["experiments"]:
            print(entry["id"], entry["target"])
    elif args.command == "train":
        from .engine import run
        names = [entry["id"] for entry in manifest["experiments"]] if args.all else [args.experiment]
        for name in names:
            print("[train]", name, flush=True)
            record = run(args.data, name, args.output, args.resume, args.retune, args.jobs, args.model_type)
            print(name, record["status"], flush=True)
    elif args.command == "baseline":
        from .engine import baselines
        print(json.dumps(baselines(args.data, args.output, args.mode), indent=2))
    elif args.command == "summarize":
        from .engine import summarize
        summarize(args.data, args.runs, args.output)
    elif args.command == "shap":
        from .analysis import shap_analysis
        shap_analysis(args)
    elif args.command == "external":
        from .external import evaluate
        evaluate(args)
    elif args.command == "figures":
        from .analysis import figures
        figures(args)


if __name__ == "__main__":
    main()
