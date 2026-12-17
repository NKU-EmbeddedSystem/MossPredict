"""Plot saved SHAP values, compute Kernel SHAP, and visualize predictions."""
from pathlib import Path
import csv
import joblib
import numpy as np
from .data import experiment, load_npz, read_json, write_json


def plot_shap(values, names, output, feature_data=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    axes = tuple(i for i in range(values.ndim) if i != 1)
    importance = np.mean(np.abs(values), axis=axes)
    order = np.argsort(importance)[-20:]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(np.asarray(names)[order], importance[order])
    ax.set_xlabel("Mean absolute SHAP value")
    fig.tight_layout()
    fig.savefig(output / "shap_importance.png", dpi=180)
    plt.close(fig)
    if values.ndim == 2 and feature_data is not None:
        import shap
        explanation = shap.Explanation(values=values, data=feature_data, feature_names=names)
        shap.plots.beeswarm(explanation, max_display=20, show=False)
        plt.gcf().tight_layout()
        plt.gcf().savefig(output / "shap_beeswarm.png", dpi=180, bbox_inches="tight")
        plt.close()
    write_json(output / "shap_importance.json",
               [{"feature": names[i], "mean_absolute_shap": float(importance[i])}
                for i in np.argsort(importance)[::-1]])


def shap_analysis(args):
    output = Path(args.output) / (args.experiment + "_shap_" + args.subset)
    if output.exists():
        raise FileExistsError("SHAP output exists")
    output.mkdir(parents=True)
    if args.historical:
        folder = Path(args.data) / "historical_shap" / args.experiment / args.subset
        if not (folder / "shap_matrix.npz").exists():
            raise ValueError("No exactly bound historical SHAP artifact for this experiment/subset")
        arrays = load_npz(folder / "shap_matrix.npz")
        np.savez_compressed(output / "shap_matrix.npz", **arrays)
        key = "group_shap_values" if "group_shap_values" in arrays else "shap_values"
        names_key = "group_names" if "group_names" in arrays else "feature_names"
        feature_data = arrays.get("group_data") if key == "group_shap_values" else arrays["X_test"]
        plot_shap(arrays[key], arrays[names_key].tolist(), output, feature_data)
        write_json(output / "analysis.json", {"mode": "historical_artifact_regeneration",
                   "new_model_explanations": False})
        return
    import shap
    from src.infer.analysis.shap_analysis import (
        _build_group_column_indices, _aggregate_shap_by_group, _aggregate_shap_by_group_3d)
    contract, tasks = experiment(args.data, args.experiment)
    task = tasks[args.subset]
    x = task.selected_matrix()
    classification = contract["target"] not in {"IS", "QS"}
    np.random.seed(contract["model_seed"])
    values, bases, indices = [], [], []
    for fold, (train, test) in enumerate(task.split_folds.split()):
        if args.fold is not None and fold != args.fold:
            continue
        model = joblib.load(Path(args.runs) / args.experiment / args.subset / f"fold_{fold}.joblib")
        if args.max_samples_per_fold is not None:
            test = test[:args.max_samples_per_fold]
        background = shap.kmeans(x[train], min(args.background_size, len(train)))
        predict = model.predict_proba if classification else model.predict
        explainer = shap.KernelExplainer(predict, background)
        kwargs = {} if args.nsamples is None else {"nsamples": args.nsamples}
        raw = explainer.shap_values(x[test], **kwargs)
        raw = np.stack(raw, axis=-1) if isinstance(raw, list) else np.asarray(raw)
        values.append(raw)
        baseline = np.asarray(explainer.expected_value)
        bases.append(np.tile(baseline, (len(test), 1)) if classification
                     else np.full(len(test), float(baseline)))
        indices.append(test)
    sv, base, rows = np.concatenate(values), np.concatenate(bases), np.concatenate(indices)
    groups = _build_group_column_indices(task.manifest["feature_groups"],
                                        task.manifest["selected_extractors"], task)
    grouped = (_aggregate_shap_by_group_3d(sv, groups) if sv.ndim == 3
               else _aggregate_shap_by_group(sv, groups))
    names = task.manifest["selected_feature_names"]
    np.savez_compressed(output / "shap_matrix.npz", shap_values=sv, base_values=base,
                        sample_indices=rows, X_test=x[rows], feature_names=np.asarray(names),
                        compound_id=task.arrays["compound_id"][rows],
                        group_shap_values=grouped, group_names=np.asarray(list(groups)))
    smoke = args.fold is not None or args.max_samples_per_fold is not None or args.background_size != 50 or args.nsamples is not None
    write_json(output / "analysis.json",
               {"mode": "smoke_kernel_shap" if smoke else "full_kernel_shap_reanalysis",
                "is_exact_historical_replay": False, "fold": args.fold,
                "samples": len(rows), "background_size": args.background_size,
                "nsamples": args.nsamples or "auto", "seed": contract["model_seed"],
                "method": "original KernelExplainer approach with training-only kmeans background"})
    plot_shap(grouped, list(groups), output)


def figures(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    count = 0
    for path in sorted(Path(args.runs).glob("*/predictions.csv")):
        if not path.with_name("result.json").exists():
            continue
        with path.open() as handle:
            rows = list(csv.DictReader(handle))
        target = read_json(path.with_name("result.json"))["target"]
        # Odd and even spin subsets use different class encodings.
        for subset in sorted({r["subset"] for r in rows}):
            selected = [r for r in rows if r["subset"] == subset]
            truth = np.asarray([float(r["y_true"]) for r in selected])
            pred = np.asarray([float(r["y_pred"]) for r in selected])
            fig, ax = plt.subplots(figsize=(5, 5))
            if target in {"IS", "QS"}:
                ax.scatter(truth, pred, s=12, alpha=.65)
                lo, hi = min(truth.min(), pred.min()), max(truth.max(), pred.max())
                ax.plot([lo, hi], [lo, hi], "--", color="gray")
                ax.set_xlabel("Experimental " + target + " (mm/s)")
                ax.set_ylabel("Predicted " + target + " (mm/s)")
            else:
                from sklearn.metrics import ConfusionMatrixDisplay
                ConfusionMatrixDisplay.from_predictions(truth, pred, ax=ax, colorbar=False)
                ax.set_xlabel("Predicted encoded class")
                ax.set_ylabel("True encoded class")
            ax.set_title(path.parent.name + " / " + subset)
            fig.tight_layout()
            fig.savefig(output / (path.parent.name + "_" + subset + ".png"), dpi=180)
            plt.close(fig)
            count += 1
    for path in sorted(Path(args.runs).glob("external_*/predictions.csv")):
        with path.open() as handle:
            rows = list(csv.DictReader(handle))
        for target in ["IS", "QS"]:
            fig, ax = plt.subplots(figsize=(5, 5))
            values = []
            for source, marker in [("UMA", "o"), ("SCXRD", "s")]:
                chosen = [r for r in rows if r["target"] == target and r["source"] == source]
                truth = [float(r["y_true"]) for r in chosen]
                predicted = [float(r["y_pred"]) for r in chosen]
                ax.scatter(truth, predicted, label=source, marker=marker, alpha=.7)
                values.extend(truth + predicted)
            ax.plot([min(values), max(values)], [min(values), max(values)], "--", color="gray")
            ax.set_xlabel("Experimental " + target + " (mm/s)")
            ax.set_ylabel("Predicted " + target + " (mm/s)")
            ax.legend()
            fig.tight_layout()
            fig.savefig(output / (path.parent.name + "_" + target + ".png"), dpi=180)
            plt.close(fig)
            count += 1
    write_json(output / "figures.json", {"figures": count, "source": "explicitly separated refit and historical predictions"})
