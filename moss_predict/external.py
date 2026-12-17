"""Evaluate published predictions or predict external cases with saved fold models."""
from pathlib import Path
import csv
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score
from .data import load_npz, read_json, write_json


def majority(values):
    ordered = values.tolist()
    counts = {v: ordered.count(v) for v in ordered}
    return max(counts, key=lambda v: (counts[v], -ordered.index(v)))


def evaluate(args):
    output = Path(args.output) / ("external_" + args.mode)
    if output.exists():
        raise FileExistsError("External evaluation output exists")
    output.mkdir(parents=True)
    records = []
    historical = {r["paper_id"]: r for r in read_json(Path(args.data) / "external/historical_cases.json")}
    if args.mode == "historical":
        rows = read_json(Path(args.data) / "external/historical_cases.json")
        for row in rows:
            for source in ["UMA", "SCXRD"]:
                for target, column in [("IS", "IS"), ("QS", "QS"), ("OS", "FeOS"),
                                       ("SPFE", "SFe"), ("SP", "S")]:
                    prediction = row.get(column + "_pred_" + source)
                    if prediction is None:
                        continue
                    observed = row[target]
                    if target in {"SP", "SPFE"}:
                        observed = (observed - 1) / 2
                    flag = row.get(column + "_pred_" + source + "_correct")
                    records.append({"paper_id": row["paper_id"], "compound_id": row["compound_id"],
                                    "source": source, "target": target,
                                    "y_true": observed, "y_pred": prediction,
                                    "correct": None if target in {"IS", "QS"} else bool(np.isclose(observed, prediction)),
                                    "historical_correct_flag": None if flag is None else bool(flag),
                                    "reference_fold_difference": None})
    else:
        for path in sorted((Path(args.data) / "external/features").glob("*/*/*/features.npz")):
            source, target, part = path.parent.parent.parent.name, path.parent.parent.name, path.parent.name
            data = load_npz(path)
            meta = read_json(path.with_name("metadata.json"))
            model_dir = Path(args.runs) / meta["model_experiment"] / part
            model_meta = read_json(model_dir / "model_contract.json")
            if meta["feature_names"] != model_meta["feature_names"]:
                raise ValueError("External/trained feature order mismatch")
            predictions = []
            for fold in range(5):
                model = joblib.load(model_dir / f"fold_{fold}.joblib")
                predictions.append(model.predict(data["X"]))
            predictions = np.stack(predictions, axis=1)
            difference = np.max(np.abs(predictions-data["reference_fold_predictions"]), axis=1)
            for i, paper_id in enumerate(data["paper_id"]):
                regression = target in {"IS", "QS"}
                pred = float(np.mean(predictions[i])) if regression else int(majority(predictions[i]))
                truth = float(data["y_observed"][i]) if regression else int(data["y_encoded"][i])
                column = {"IS": "IS", "QS": "QS", "SP": "S", "SPFE": "SFe", "OS": "FeOS"}[target]
                original_prediction = historical[str(paper_id)].get(column + "_pred_" + source)
                if not regression and original_prediction is not None:
                    label = 2 * original_prediction + 1 if target in {"SP", "SPFE"} else original_prediction
                    mapping = {r["label"]: r["encoded"] for r in meta["label_mapping"]}
                    original_prediction = mapping.get(label)
                records.append({"paper_id": str(paper_id), "compound_id": str(data["compound_id"][i]),
                                "source": source, "target": target, "y_true": truth, "y_pred": pred,
                                "correct": None if regression or truth == -1 else bool(pred == truth),
                                "historical_correct_flag": None,
                                "reference_fold_difference": float(difference[i]),
                                "paper_prediction": original_prediction,
                                "prediction_minus_paper": None if original_prediction is None else float(pred-original_prediction)})
    if not records:
        raise ValueError("No verified external cases available")
    summaries = []
    overlap = {r["paper_id"] for r in records if r["source"] == "SCXRD"}
    for source in ["UMA", "SCXRD", "UMA_overlap"]:
        for target in ["IS", "QS", "OS", "SPFE", "SP"]:
            selected = [r for r in records if r["source"] == ("UMA" if source == "UMA_overlap" else source)
                        and r["target"] == target and (source != "UMA_overlap" or r["paper_id"] in overlap)]
            if not selected:
                continue
            item = {"source": source, "target": target, "n_predictions": len(selected)}
            if target in {"IS", "QS"}:
                truth = [r["y_true"] for r in selected]
                pred = [r["y_pred"] for r in selected]
                item.update({"mae": float(mean_absolute_error(truth, pred)),
                             "rmse": float(np.sqrt(mean_squared_error(truth, pred))),
                             "r2": float(r2_score(truth, pred))})
            else:
                judged = [r for r in selected if r["correct"] is not None]
                item.update({"n_scored": len(judged),
                             "accuracy": None if not judged else float(np.mean([r["correct"] for r in judged]))})
                flags = [r["historical_correct_flag"] for r in selected if r["historical_correct_flag"] is not None]
                if flags:
                    item["historical_flagged_accuracy"] = float(np.mean(flags))
            summaries.append(item)
    write_json(output / "summary.json", {"mode": args.mode, "metrics": summaries,
                "scope": "historical processed paper predictions" if args.mode == "historical"
                else "new public refit models on reconstructed external input contracts",
                "blocked_inputs": read_json(Path(args.data) / "external/metadata.json")["blocked_parts"]})
    with (output / "predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(summaries, flush=True)
