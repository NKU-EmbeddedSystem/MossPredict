"""SHAP (SHapley Additive exPlanations) analysis for model interpretation.

Supports group-level aggregation: when feature_groups is provided, SHAP values
within each group are summed per sample to produce group-level contributions.
This preserves SHAP's additivity property.
"""

import os
from typing import Any, Dict, List, Optional

import numpy as np
import shap

from src.task import TaskData, TargetType
from src.training.utils.ml_helpers import _select_and_concatenate_features
from src.utils.main_helpers import get_feature_type_to_class_name_mapping


# Tree-based model types that support TreeExplainer
_TREE_MODEL_TYPES = {"gb", "rf", "xgboost"}

# Model types that need KernelExplainer (TreeExplainer unsupported)
_KERNEL_MODEL_TYPES = {"adaboost"}

# All model types supported by SHAP analysis
_SUPPORTED_MODEL_TYPES = _TREE_MODEL_TYPES | _KERNEL_MODEL_TYPES


def _save_shap_matrix(
    output_dir: str,
    all_shap_values: np.ndarray,
    all_X_test: np.ndarray,
    all_base_values: np.ndarray,
    sample_indices: np.ndarray,
    feature_names: List[str],
    class_names: Optional[List[str]] = None,
    group_shap_values: Optional[np.ndarray] = None,
    group_data: Optional[np.ndarray] = None,
    group_names: Optional[List[str]] = None,
) -> str:
    """Save SHAP matrices to a .npz file.

    Args:
        output_dir: Directory to save the .npz file.
        all_shap_values: Concatenated SHAP values across folds.
            Regression: (n_samples, n_features)
            Classification: (n_samples, n_features, n_classes)
        all_X_test: Corresponding feature values (n_samples, n_features).
        all_base_values: Base values (expected values) from the explainer.
        sample_indices: Original dataset indices for each row, allowing
            reconstruction of the original sample order.
        feature_names: List of feature name strings.
        class_names: List of class name strings (classification only).
        group_shap_values: Group-aggregated SHAP values (optional).
        group_data: Group-aggregated feature data (optional).
        group_names: List of group name strings (optional).

    Returns:
        Path to the saved .npz file.
    """
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, "shap_matrix.npz")

    save_dict = {
        "shap_values": all_shap_values,
        "X_test": all_X_test,
        "base_values": all_base_values,
        "sample_indices": sample_indices,
        "feature_names": np.array(feature_names, dtype=object),
    }

    if class_names is not None:
        save_dict["class_names"] = np.array(class_names, dtype=object)

    if group_shap_values is not None:
        save_dict["group_shap_values"] = group_shap_values
    if group_data is not None:
        save_dict["group_data"] = group_data
    if group_names is not None:
        save_dict["group_names"] = np.array(group_names, dtype=object)

    np.savez(save_path, **save_dict)
    print(f"SHAP matrix saved to {save_path}")
    return save_path


def shap_analysis(
    infer_result: Dict[str, Any],
    task_data: TaskData,
    model_type: str,
    output_dir: Optional[str] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, Any]:
    """Run SHAP analysis on inference results.

    Args:
        infer_result: Dict returned by infer_* functions.
        task_data: TaskData object used for inference.
        model_type: Model type string (gb, rf, adaboost, xgboost, svr, mlp).
        output_dir: Optional directory to save SHAP plots.
        feature_groups: Optional group definitions from config. When provided,
            SHAP values are aggregated by group for plotting.

    Returns:
        Dict with SHAP analysis results.
    """
    if task_data._target in (TargetType.IS, TargetType.QS):
        return _shap_regression(
            infer_result, task_data, model_type, output_dir, feature_groups
        )
    elif task_data._target in (TargetType.OS, TargetType.SP, TargetType.SPFE):
        return _shap_classification(
            infer_result, task_data, model_type, output_dir, feature_groups
        )
    else:
        raise ValueError(f"Unsupported target type: {task_data._target}")


def _build_group_column_indices(
    feature_groups: Dict[str, List[str]],
    selected_extractors: List[str],
    task_data: TaskData,
) -> Dict[str, List[int]]:
    """Build mapping from group name to column indices in the feature matrix.

    Args:
        feature_groups: {group_name: [extractor_type_name, ...]}
        selected_extractors: List of extractor class names actually used.
        task_data: TaskData for looking up per-extractor feature counts.

    Returns:
        {group_name: [col_idx_0, col_idx_1, ...]}
    """
    type_to_class = get_feature_type_to_class_name_mapping()

    # Build class_name → column offset mapping
    col_offset = 0
    class_to_cols: Dict[str, List[int]] = {}
    for class_name in selected_extractors:
        n_feats = len(task_data.features[class_name]["feature_names"])
        class_to_cols[class_name] = list(range(col_offset, col_offset + n_feats))
        col_offset += n_feats

    # Map each group → column indices
    group_col_indices: Dict[str, List[int]] = {}
    for group_name, type_names in feature_groups.items():
        cols: List[int] = []
        for type_name in type_names:
            class_name = type_to_class.get(type_name)
            if class_name and class_name in class_to_cols:
                cols.extend(class_to_cols[class_name])
        if cols:
            group_col_indices[group_name] = cols

    return group_col_indices


def _aggregate_shap_by_group(
    shap_values: np.ndarray,
    group_col_indices: Dict[str, List[int]],
) -> np.ndarray:
    """Sum SHAP values within each group.

    Args:
        shap_values: (n_samples, n_features)
        group_col_indices: {group_name: [col indices]}

    Returns:
        (n_samples, n_groups) array of group-level SHAP values.
    """
    group_names = list(group_col_indices.keys())
    n_samples = shap_values.shape[0]
    n_groups = len(group_names)
    group_shap = np.zeros((n_samples, n_groups))

    for g_idx, group_name in enumerate(group_names):
        cols = group_col_indices[group_name]
        group_shap[:, g_idx] = shap_values[:, cols].sum(axis=1)

    return group_shap


def _aggregate_feature_data_by_group(
    feature_data: np.ndarray,
    group_col_indices: Dict[str, List[int]],
) -> np.ndarray:
    """Average each group's raw feature values per sample for SHAP plot colors."""
    group_names = list(group_col_indices.keys())
    n_samples = feature_data.shape[0]
    n_groups = len(group_names)
    group_data = np.zeros((n_samples, n_groups))

    for g_idx, group_name in enumerate(group_names):
        cols = group_col_indices[group_name]
        group_data[:, g_idx] = feature_data[:, cols].mean(axis=1)

    return group_data


_xgboost_shap_patched = False


def _fix_xgboost_base_score(model: Any) -> None:
    """Fix XGBoost 2.0+ base_score format for SHAP compatibility.

    XGBoost 2.0+ (especially with GPU training) stores base_score as
    '[value]' (e.g. '[1.771391E0]'), which SHAP's float() parsing cannot
    handle.  We monkey-patch SHAP's UBJ decoder to strip the brackets
    before the value reaches float().  The patch is applied once globally.
    """
    global _xgboost_shap_patched
    if _xgboost_shap_patched:
        return
    try:
        import json as _json
        config = _json.loads(model.save_config())
        raw = config["learner"]["learner_model_param"]["base_score"]
        if not (isinstance(raw, str) and raw.startswith("[")):
            return  # No fix needed
    except (AttributeError, KeyError, TypeError):
        return

    try:
        import shap.explainers._tree as _tree
        _orig_decode = _tree.decode_ubjson_buffer

        def _patched_decode(fd):
            result = _orig_decode(fd)
            try:
                bs = result["learner"]["learner_model_param"]["base_score"]
                if isinstance(bs, str) and bs.startswith("["):
                    result["learner"]["learner_model_param"][
                        "base_score"
                    ] = bs.strip("[]")
            except (KeyError, TypeError):
                pass
            return result

        _tree.decode_ubjson_buffer = _patched_decode
        _xgboost_shap_patched = True
    except (ImportError, AttributeError):
        pass


def _shap_regression(
    infer_result: Dict[str, Any],
    task_data: TaskData,
    model_type: str,
    output_dir: Optional[str] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, Any]:
    """SHAP analysis for regression tasks (IS, QS).

    For tree-based models (gb, rf, xgboost), uses TreeExplainer.
    For adaboost, uses KernelExplainer (TreeExplainer unsupported).
    Results are computed and plotted per fold. When feature_groups is provided,
    SHAP values are aggregated by group before plotting.
    """
    if model_type not in _SUPPORTED_MODEL_TYPES:
        raise NotImplementedError(
            f"SHAP regression analysis for model_type='{model_type}' "
            f"is not yet implemented. Supported: {_SUPPORTED_MODEL_TYPES}"
        )

    models = infer_result["models"]
    feature_mask = infer_result.get("feature_mask")
    feature_names = infer_result["feature_names"]
    selected_extractors = infer_result["selected_features"]

    # Reconstruct feature matrix using the same mask as inference
    feature_bundle = _select_and_concatenate_features(task_data, feature_mask)
    X = feature_bundle["X"]

    # Build group mapping if feature_groups provided
    group_col_indices = None
    group_names = None
    if feature_groups is not None:
        group_col_indices = _build_group_column_indices(
            feature_groups, selected_extractors, task_data
        )
        group_names = list(group_col_indices.keys())
        print(f"SHAP group aggregation enabled: {len(group_names)} groups")

    fold_idx_list, _ = task_data.get_split_index()

    # Fix XGBoost 2.0+ base_score format incompatibility with SHAP.
    # Newer XGBoost stores base_score as '[value]' which SHAP cannot parse.
    if models and model_type == "xgboost":
        _fix_xgboost_base_score(models[0])

    # Collect per-fold results
    fold_shap_values: List[np.ndarray] = []
    fold_X_test: List[np.ndarray] = []
    fold_base_values: List[np.ndarray] = []
    fold_group_shap: List[np.ndarray] = []
    fold_test_indices: List[np.ndarray] = []

    for fold_id, (model, (train_idx, test_idx)) in enumerate(
        zip(models, fold_idx_list)
    ):
        X_test = X[test_idx]

        if model_type in _KERNEL_MODEL_TYPES:
            X_train = X[train_idx]
            background = shap.kmeans(X_train, min(50, len(train_idx)))
            explainer = shap.KernelExplainer(model.predict, background)
            shap_values = explainer.shap_values(X_test)
            explanation = shap.Explanation(
                values=shap_values,
                base_values=np.full(len(X_test), explainer.expected_value),
                data=X_test,
            )
        else:
            explainer = shap.TreeExplainer(model)
            explanation = explainer(X_test)

        fold_shap_values.append(explanation.values)
        fold_X_test.append(X_test)
        fold_base_values.append(explanation.base_values)
        fold_test_indices.append(np.asarray(test_idx))

        print(
            f"Fold {fold_id + 1}: SHAP values computed for "
            f"{len(test_idx)} test samples"
        )

    # Aggregate across all folds
    all_shap_values = np.concatenate(fold_shap_values, axis=0)
    all_X_test = np.concatenate(fold_X_test, axis=0)
    all_base_values = np.concatenate(fold_base_values, axis=0)
    all_sample_indices = np.concatenate(fold_test_indices, axis=0)

    # Feature-level importance
    mean_abs_shap = np.mean(np.abs(all_shap_values), axis=0)
    importance_order = np.argsort(mean_abs_shap)[::-1]
    feature_importance = [
        {
            "feature": feature_names[i],
            "mean_abs_shap": float(mean_abs_shap[i]),
        }
        for i in importance_order
    ]

    result: Dict[str, Any] = {
        "feature_names": feature_names,
        "feature_importance": feature_importance,
        "fold_shap_values": fold_shap_values,
        "fold_X_test": fold_X_test,
    }

    # Build explanation and save plots
    if group_col_indices is not None:
        all_group_shap = _aggregate_shap_by_group(
            all_shap_values, group_col_indices
        )
        all_group_data = _aggregate_feature_data_by_group(
            all_X_test, group_col_indices
        )
        group_mean_abs = np.mean(np.abs(all_group_shap), axis=0)
        group_importance_order = np.argsort(group_mean_abs)[::-1]
        group_importance = [
            {
                "group": group_names[i],
                "mean_abs_shap": float(group_mean_abs[i]),
            }
            for i in group_importance_order
        ]

        print(f"\nTop-10 groups by mean |SHAP|:")
        for rank, item in enumerate(group_importance[:10], start=1):
            print(f"  {rank}. {item['group']}: {item['mean_abs_shap']:.4f}")

        result["group_names"] = group_names
        result["group_importance"] = group_importance
        result["group_shap_values"] = all_group_shap

        explanation = shap.Explanation(
            values=all_group_shap,
            base_values=all_base_values,
            data=all_group_data,
            feature_names=group_names,
        )
    else:
        print(f"\nTop-10 features by mean |SHAP|:")
        for rank, item in enumerate(feature_importance[:10], start=1):
            print(f"  {rank}. {item['feature']}: {item['mean_abs_shap']:.4f}")

        explanation = shap.Explanation(
            values=all_shap_values,
            base_values=all_base_values,
            data=all_X_test,
            feature_names=feature_names,
        )

    if output_dir is not None:
        _save_regression_shap_plots(explanation, output_dir)

        # Save SHAP matrix
        _save_shap_matrix(
            output_dir=output_dir,
            all_shap_values=all_shap_values,
            all_X_test=all_X_test,
            all_base_values=all_base_values,
            sample_indices=all_sample_indices,
            feature_names=feature_names,
            group_shap_values=all_group_shap if group_col_indices is not None else None,
            group_data=all_group_data if group_col_indices is not None else None,
            group_names=group_names,
        )

    return result


def _save_regression_shap_plots(
    explanation: shap.Explanation,
    output_dir: str,
) -> None:
    """Save SHAP summary plots (aggregated across all folds)."""
    import os

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(output_dir, exist_ok=True)

    n_features = explanation.values.shape[1]

    # Beeswarm plot
    plt.figure(figsize=(10, max(6, n_features * 0.3)))
    shap.plots.beeswarm(explanation, max_display=n_features, show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "shap_beeswarm.png"), dpi=200)
    plt.close()

    # Bar plot (mean |SHAP|)
    plt.figure(figsize=(10, max(6, n_features * 0.3)))
    shap.plots.bar(explanation, max_display=n_features, show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "shap_bar.png"), dpi=200)
    plt.close()

    print(f"SHAP plots saved to {output_dir}")


def _aggregate_shap_by_group_3d(
    shap_values: np.ndarray,
    group_col_indices: Dict[str, List[int]],
) -> np.ndarray:
    """Sum SHAP values within each group for multi-class (3D) arrays.

    Args:
        shap_values: (n_samples, n_features, n_classes)
        group_col_indices: {group_name: [col indices]}

    Returns:
        (n_samples, n_groups, n_classes) array of group-level SHAP values.
    """
    group_names = list(group_col_indices.keys())
    n_samples, _, n_classes = shap_values.shape
    n_groups = len(group_names)
    group_shap = np.zeros((n_samples, n_groups, n_classes))

    for g_idx, group_name in enumerate(group_names):
        cols = group_col_indices[group_name]
        group_shap[:, g_idx, :] = shap_values[:, cols, :].sum(axis=1)

    return group_shap


def _shap_classification(
    infer_result: Dict[str, Any],
    task_data: TaskData,
    model_type: str,
    output_dir: Optional[str] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, Any]:
    """SHAP analysis for classification tasks (OS, SP, SPFE).

    For multi-class classification, SHAP values are 3D:
    (n_samples, n_features, n_classes). Generates both global and per-class
    plots.
    """
    if model_type not in _SUPPORTED_MODEL_TYPES:
        raise NotImplementedError(
            f"SHAP classification analysis for model_type='{model_type}' "
            f"is not yet implemented. Supported: {_SUPPORTED_MODEL_TYPES}"
        )

    models = infer_result["models"]
    feature_mask = infer_result.get("feature_mask")
    feature_names = infer_result["feature_names"]
    selected_extractors = infer_result["selected_features"]

    # Build class names from label_mapping (int → original label)
    int_to_label = {v: k for k, v in task_data.label_mapping.items()}
    n_classes = len(int_to_label)
    class_names = [str(int_to_label[i]) for i in range(n_classes)]

    # Reconstruct feature matrix using the same mask as inference
    feature_bundle = _select_and_concatenate_features(task_data, feature_mask)
    X = feature_bundle["X"]
    y = np.array([task_data.label_mapping[label] for label in task_data.labels])

    # Build group mapping if feature_groups provided
    group_col_indices = None
    group_names = None
    if feature_groups is not None:
        group_col_indices = _build_group_column_indices(
            feature_groups, selected_extractors, task_data
        )
        group_names = list(group_col_indices.keys())
        print(f"SHAP group aggregation enabled: {len(group_names)} groups")

    fold_idx_list, _ = task_data.get_split_index()

    if models and model_type == "xgboost":
        _fix_xgboost_base_score(models[0])

    # Collect per-fold results
    fold_shap_values: List[np.ndarray] = []
    fold_X_test: List[np.ndarray] = []
    fold_base_values: List[np.ndarray] = []
    fold_test_indices: List[np.ndarray] = []

    for fold_id, (model, (train_idx, test_idx)) in enumerate(
        zip(models, fold_idx_list)
    ):
        X_test = X[test_idx]

        if model_type in _KERNEL_MODEL_TYPES:
            X_train = X[train_idx]
            background = shap.kmeans(X_train, min(50, len(train_idx)))
            explainer = shap.KernelExplainer(model.predict_proba, background)
            sv_raw = explainer.shap_values(X_test)
            # sv_raw may be a list of (n_samples, n_features) per class,
            # or a 3D ndarray (n_samples, n_features, n_classes) in newer SHAP
            if isinstance(sv_raw, list):
                shap_vals = np.stack(sv_raw, axis=-1)
            elif isinstance(sv_raw, np.ndarray) and sv_raw.ndim == 3:
                shap_vals = sv_raw
            else:
                shap_vals = sv_raw[..., np.newaxis]
            # expected_value may be a list or 1D array, one per class
            ev = explainer.expected_value
            if not isinstance(ev, np.ndarray):
                ev = np.array(ev)
            base_vals = np.tile(ev, (len(X_test), 1))  # (n_samples, n_classes)
        else:
            explainer = shap.TreeExplainer(model)
            explanation = explainer(X_test)
            shap_vals = explanation.values  # (n_samples, n_features, n_classes)
            base_vals = explanation.base_values  # (n_samples, n_classes)

        fold_shap_values.append(shap_vals)
        fold_X_test.append(X_test)
        fold_base_values.append(base_vals)
        fold_test_indices.append(np.asarray(test_idx))

        print(
            f"Fold {fold_id + 1}: SHAP values computed for "
            f"{len(test_idx)} test samples"
        )

    # Aggregate across all folds: (n_total, n_features, n_classes)
    all_shap_values = np.concatenate(fold_shap_values, axis=0)
    all_X_test = np.concatenate(fold_X_test, axis=0)
    all_base_values = np.concatenate(fold_base_values, axis=0)
    all_sample_indices = np.concatenate(fold_test_indices, axis=0)

    # Global feature importance: mean |SHAP| across samples and classes
    mean_abs_shap = np.mean(np.abs(all_shap_values), axis=(0, 2))
    importance_order = np.argsort(mean_abs_shap)[::-1]
    feature_importance = [
        {
            "feature": feature_names[i],
            "mean_abs_shap": float(mean_abs_shap[i]),
        }
        for i in importance_order
    ]

    # Per-class feature importance
    class_feature_importance: Dict[str, List[Dict[str, Any]]] = {}
    for c_idx, c_name in enumerate(class_names):
        class_mean_abs = np.mean(np.abs(all_shap_values[:, :, c_idx]), axis=0)
        c_order = np.argsort(class_mean_abs)[::-1]
        class_feature_importance[c_name] = [
            {
                "feature": feature_names[i],
                "mean_abs_shap": float(class_mean_abs[i]),
            }
            for i in c_order
        ]

    result: Dict[str, Any] = {
        "feature_names": feature_names,
        "class_names": class_names,
        "feature_importance": feature_importance,
        "class_feature_importance": class_feature_importance,
        "fold_shap_values": fold_shap_values,
        "fold_X_test": fold_X_test,
    }

    # Build explanation and save plots
    if group_col_indices is not None:
        all_group_shap = _aggregate_shap_by_group_3d(
            all_shap_values, group_col_indices
        )
        all_group_data = _aggregate_feature_data_by_group(
            all_X_test, group_col_indices
        )
        group_mean_abs = np.mean(np.abs(all_group_shap), axis=(0, 2))
        group_importance_order = np.argsort(group_mean_abs)[::-1]
        group_importance = [
            {
                "group": group_names[i],
                "mean_abs_shap": float(group_mean_abs[i]),
            }
            for i in group_importance_order
        ]

        print(f"\nTop-10 groups by mean |SHAP|:")
        for rank, item in enumerate(group_importance[:10], start=1):
            print(f"  {rank}. {item['group']}: {item['mean_abs_shap']:.4f}")

        result["group_names"] = group_names
        result["group_importance"] = group_importance
        result["group_shap_values"] = all_group_shap

        plot_explanation = shap.Explanation(
            values=all_group_shap,
            base_values=all_base_values,
            data=all_group_data,
            feature_names=group_names,
            output_names=class_names,
        )
    else:
        print(f"\nTop-10 features by mean |SHAP|:")
        for rank, item in enumerate(feature_importance[:10], start=1):
            print(f"  {rank}. {item['feature']}: {item['mean_abs_shap']:.4f}")

        plot_explanation = shap.Explanation(
            values=all_shap_values,
            base_values=all_base_values,
            data=all_X_test,
            feature_names=feature_names,
            output_names=class_names,
        )

    if output_dir is not None:
        _save_classification_shap_plots(
            plot_explanation, output_dir, class_names
        )

        # Save SHAP matrix
        _save_shap_matrix(
            output_dir=output_dir,
            all_shap_values=all_shap_values,
            all_X_test=all_X_test,
            all_base_values=all_base_values,
            sample_indices=all_sample_indices,
            feature_names=feature_names,
            class_names=class_names,
            group_shap_values=all_group_shap if group_col_indices is not None else None,
            group_data=all_group_data if group_col_indices is not None else None,
            group_names=group_names,
        )

    return result


def _save_classification_shap_plots(
    explanation: shap.Explanation,
    output_dir: str,
    class_names: List[str],
) -> None:
    """Save SHAP plots for multi-class classification.

    Generates global plots (bar, beeswarm) and per-class plots.
    """
    import os

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(output_dir, exist_ok=True)

    n_features = explanation.values.shape[1]
    fig_h = max(6, n_features * 0.3)

    # --- Global plots ---
    # Collapse multi-class to single-output for global plots:
    # mean |SHAP| across classes per sample per feature
    global_exp = shap.Explanation(
        values=np.abs(explanation.values).mean(axis=2),
        base_values=explanation.base_values.mean(axis=1)
        if explanation.base_values.ndim > 1
        else explanation.base_values,
        data=explanation.data,
        feature_names=explanation.feature_names,
    )

    # Bar plot (global mean |SHAP|)
    plt.figure(figsize=(10, fig_h))
    shap.plots.bar(global_exp, max_display=n_features, show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "shap_bar.png"), dpi=200)
    plt.close()

    # Beeswarm (global)
    plt.figure(figsize=(10, fig_h))
    shap.plots.beeswarm(global_exp, max_display=n_features, show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "shap_beeswarm.png"), dpi=200)
    plt.close()

    # --- Per-class plots ---
    for c_idx, c_name in enumerate(class_names):
        class_exp = explanation[:, :, c_idx]
        safe_name = c_name.replace("/", "_").replace(" ", "_")

        plt.figure(figsize=(10, fig_h))
        shap.plots.bar(class_exp, max_display=n_features, show=False)
        plt.title(f"Class {c_name}")
        plt.tight_layout()
        plt.savefig(
            os.path.join(output_dir, f"shap_bar_class_{safe_name}.png"),
            dpi=200,
        )
        plt.close()

        plt.figure(figsize=(10, fig_h))
        shap.plots.beeswarm(class_exp, max_display=n_features, show=False)
        plt.title(f"Class {c_name}")
        plt.tight_layout()
        plt.savefig(
            os.path.join(output_dir, f"shap_beeswarm_class_{safe_name}.png"),
            dpi=200,
        )
        plt.close()

    print(f"SHAP plots saved to {output_dir}")
