"""Train fold models, evaluate calibration baselines, and summarize metrics."""
from __future__ import annotations
import contextlib
import csv
import io
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score
from .data import experiment, identifier, load_npz, read_json, sha256, write_json

FOLD_KEYS = ["fold_mae", "fold_rmse", "fold_r2", "fold_accuracies",
             "fold_f1_scores", "fold_precisions", "fold_recalls"]
MEAN_KEYS = {"fold_mae": "mean_fold_mae", "fold_rmse": "mean_fold_rmse",
             "fold_r2": "mean_fold_r2", "fold_accuracies": "mean_fold_accuracy",
             "fold_f1_scores": "mean_fold_f1", "fold_precisions": "mean_fold_precision",
             "fold_recalls": "mean_fold_recall"}


def fit(task, params, seed, feature_mask=None, retune=False, model_type="adaboost", jobs=1):
    from src.infer import ml_infer, ml_aug_infer
    from src.training import ml_trainer, ml_aug_trainer
    from src.training.utils.ml_helpers import train_ml_model
    ml_infer.ENABLE_SHAP = False
    ml_infer.ENABLE_IMPORTANCE = False
    for module in [ml_infer, ml_aug_infer, ml_trainer, ml_aug_trainer]:
        module.RANDOM_SEED = seed
    ml_trainer.N_JOBS = jobs
    ml_aug_trainer.N_JOBS = jobs
    mask = task.feature_mask() if feature_mask is None else feature_mask
    if retune:
        return train_ml_model(task, model_type, feature_mask=mask)
    if model_type != "adaboost":
        raise ValueError("Frozen paper contracts use AdaBoost; use --retune for algorithm comparisons")
    classification = task.target.value not in {"IS", "QS"}
    module = ml_aug_infer if task.augmentors else ml_infer
    name = "infer_adaboost_" + ("classifier" if classification else "regressor")
    if task.augmentors:
        name += "_aug"
    return getattr(module, name)(task, params, feature_mask=mask)


def run(root, name, output, resume=False, retune=False, jobs=1, model_type="adaboost"):
    contract, tasks = experiment(root, name)
    destination = Path(output) / identifier(name)
    identity = {"dataset_manifest": sha256(Path(root) / "manifest.json"),
                "contract": sha256(Path(root) / "experiments" / name / "experiment.json"),
                "retune": retune, "model_type": model_type}
    if (destination / "result.json").exists():
        old = read_json(destination / "result.json")
        if resume and old["identity"] == identity:
            return old
        raise FileExistsError("Output exists; use a new directory or --resume with the same inputs")
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError("Incomplete output exists; use a new directory")
    destination.mkdir(parents=True, exist_ok=True)
    subsets, predictions = [], []
    classification = contract["target"] not in {"IS", "QS"}
    for part, task in tasks.items():
        params = contract["best_params"]
        if part in params:
            params = params[part]
        with (destination / (part + ".training.log")).open("w") as log:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                result = fit(task, params, contract["model_seed"], retune=retune,
                             model_type=model_type, jobs=jobs)
        directory = destination / part
        directory.mkdir()
        x = task.selected_matrix() if not retune else np.hstack(
            [v["features"] for key, v in task.features.items()
             if key in result["selected_features"]])
        y = task.arrays["y_encoded"]
        for fold, (model, (_, test)) in enumerate(zip(result["models"], task.split_folds.split())):
            if result.get("scalers"):
                from sklearn.pipeline import make_pipeline
                model = make_pipeline(result["scalers"][fold], model)
            joblib.dump(model, directory / f"fold_{fold}.joblib")
            predicted = model.predict(x[test])
            predictions.extend({"subset": part, "fold": fold,
                                "compound_id": str(task.arrays["compound_id"][i]),
                                "fe_idx": int(task.arrays["fe_idx"][i]),
                                "y_true": float(y[i]), "y_pred": float(p)}
                               for i, p in zip(test, predicted))
        write_json(directory / "model_contract.json",
                   {"feature_names": result["feature_names"], "best_params": result["best_params"],
                    "label_mapping": None if task.label_mapping is None else
                    [{"label": float(k), "encoded": int(v)} for k, v in task.label_mapping.items()]})
        subsets.append({"subset": part, "n_samples": len(task.labels),
                        "metrics": {key: result[key] for key in FOLD_KEYS if key in result}})
    total = sum(s["n_samples"] for s in subsets)
    merged = {}
    for key in subsets[0]["metrics"]:
        values = (sum(np.asarray(s["metrics"][key]) * s["n_samples"] for s in subsets) / total).tolist()
        merged[key] = values
        merged[MEAN_KEYS[key]] = float(np.mean(values))
        merged[MEAN_KEYS[key] + "_std"] = float(np.std(values))
    comparison = {}
    for key in FOLD_KEYS:
        if key in merged and key in contract["reference_metrics"]:
            difference = np.max(np.abs(np.asarray(merged[key]) - contract["reference_metrics"][key]))
            comparison[key] = {"max_absolute_difference": float(difference), "matches": bool(difference <= 1e-10)}
    record = {"experiment": name, "target": contract["target"], "identity": identity,
              "mode": "historical_frozen_refit" if not retune else "new_hyperparameter_search",
              "subsets": subsets, "metrics": merged, "reference_comparison": comparison,
              "status": "matched" if comparison and all(c["matches"] for c in comparison.values()) else "requires_review"}
    write_json(destination / "result.json", record)
    with (destination / "predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    return record


def baselines(root, output, mode="frozen"):
    output = Path(output) / ("baselines_" + mode)
    if output.exists():
        raise FileExistsError("Baseline output exists")
    output.mkdir(parents=True)
    results = []
    for folder in sorted((Path(root) / "baselines").iterdir()):
        arrays = load_npz(folder / "features.npz")
        x, y, folds = arrays["feature_x"], arrays["y"], arrays["test_fold"]
        coeff = read_json(folder / "calibration_coefficients.json")
        predicted = np.empty_like(y, dtype=float)
        for k in range(5):
            keep = folds == k
            if mode == "frozen":
                row = next(row for row in coeff["folds"] if row["fold"] == k)
                predicted[keep] = row["slope"] * x[keep] + row["intercept"]
            else:
                from sklearn.linear_model import LinearRegression
                model = LinearRegression().fit(x[~keep, None], y[~keep])
                predicted[keep] = model.predict(x[keep, None])
        metrics = {key: [] for key in ["mae", "rmse", "r2"]}
        for k in range(5):
            keep = folds == k
            for key, value in [("mae", mean_absolute_error(y[keep], predicted[keep])),
                               ("rmse", np.sqrt(mean_squared_error(y[keep], predicted[keep]))),
                               ("r2", r2_score(y[keep], predicted[keep]))]:
                metrics[key].append(float(value))
        results.append({"baseline": folder.name, "mode": mode,
                        "metrics": metrics, "means": {k: float(np.mean(v)) for k, v in metrics.items()},
                        "fit_procedure_status": coeff["fit_procedure_status"],
                        "max_prediction_difference": float(np.max(np.abs(
                            predicted - arrays["reference_prediction"])))})
        np.savez_compressed(output / (folder.name + ".npz"), prediction=predicted,
                            y_true=y, compound_id=arrays["compound_id"], test_fold=folds)
    write_json(output / "results.json", results)
    return results


def summarize(root, runs, output):
    rows = []
    table = read_json(Path(__file__).resolve().parent / "configs/paper_tables.json")
    for row in table["ml_rows"]:
        path = Path(runs) / row["experiment"] / "result.json"
        contract = read_json(Path(root) / "experiments" / row["experiment"] / "experiment.json")
        reference = contract["reference_metrics"][row["metric"]]
        record = read_json(path) if path.exists() else None
        actual = record["metrics"][row["metric"]] if record else None
        rows.append({**row, "saved_result": reference, "retrained": actual,
                     "run_mode": record["mode"] if record else None,
                     "retrained_minus_saved": None if actual is None else actual-reference,
                     "retrained_minus_paper": None if actual is None else actual-row["paper_value"],
                     "status": "not_run" if actual is None else
                     "matches_paper_rounding" if round(actual, 4) == row["paper_value"] else "requires_review"})
    path = Path(output)
    path.mkdir(parents=True, exist_ok=True)
    write_json(path / "paper_comparison.json", rows)
    with (path / "paper_comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows
