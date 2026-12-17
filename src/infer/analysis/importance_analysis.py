"""Native feature importance analysis for tree-based models.

Extracts model-native feature importance (e.g. impurity-based for AdaBoost,
total_gain for XGBoost) from each fold model, then aggregates across folds.

Results are optionally saved as JSON to disk.
"""

import json
import os
from typing import Any, Dict, List, Optional

import numpy as np


def _extract_single_model_importance(
    model,
    feature_names: List[str],
    model_type: str,
) -> np.ndarray:
    """Extract importance vector from a single trained model.

    Args:
        model: A trained sklearn/xgboost model instance.
        feature_names: Ordered list of feature names (length = n_features).
        model_type: One of 'adaboost', 'xgboost'.

    Returns:
        1-D numpy array of shape (n_features,) with importance values.
    """
    n_features = len(feature_names)

    if model_type == 'xgboost':
        # Support both sklearn wrappers (XGBRegressor/XGBClassifier) and
        # native xgboost.Booster objects returned by xgb.train(...).
        if hasattr(model, 'get_booster'):
            booster = model.get_booster()
        elif hasattr(model, 'get_score'):
            booster = model
        else:
            raise TypeError(
                "Unsupported XGBoost model object for native importance. "
                f"Expected sklearn wrapper or Booster, got {type(model)!r}."
            )
        score = booster.get_score(importance_type='total_gain')
        imp = np.zeros(n_features, dtype=np.float64)
        # XGBoost uses default feature names f0, f1, ... when not explicitly set
        name_to_idx = {name: idx for idx, name in enumerate(feature_names)}
        for fname, val in score.items():
            if fname in name_to_idx:
                imp[name_to_idx[fname]] = val
            elif fname.startswith('f') and fname[1:].isdigit():
                # Fallback: XGBoost default naming f0, f1, ...
                idx = int(fname[1:])
                if idx < n_features:
                    imp[idx] = val
        # Normalize to sum=1
        total = imp.sum()
        if total > 0:
            imp = imp / total
    elif model_type == 'adaboost':
        imp = np.array(model.feature_importances_, dtype=np.float64)
    else:
        raise ValueError(
            f"Unsupported model_type for native importance: {model_type}. "
            f"Expected 'adaboost' or 'xgboost'."
        )

    return imp


def _aggregate_importance_by_group(
    importance: np.ndarray,
    group_col_indices: Dict[str, List[int]],
) -> np.ndarray:
    """Sum importance values within each feature group.

    Args:
        importance: 1-D array of shape (n_features,).
        group_col_indices: Mapping from group name to column indices.

    Returns:
        1-D array of shape (n_groups,).
    """
    group_names = list(group_col_indices.keys())
    result = np.zeros(len(group_names), dtype=np.float64)
    for i, group_name in enumerate(group_names):
        cols = group_col_indices[group_name]
        result[i] = importance[cols].sum()
    return result


def _build_extractor_column_indices(
    selected_extractors: List[str],
    task_data,
) -> Dict[str, List[int]]:
    """Build mapping from extractor class name to column indices.

    Each extractor may produce multiple scalar features (e.g. SOAPv2 -> 6 PCA
    components). This mapping allows aggregating importance at the extractor
    level.

    Args:
        selected_extractors: Ordered list of extractor class names actually used.
        task_data: TaskData object with per-extractor feature info.

    Returns:
        {extractor_class_name: [col_idx_0, col_idx_1, ...]}
    """
    col_offset = 0
    extractor_col_indices: Dict[str, List[int]] = {}
    for class_name in selected_extractors:
        n_feats = len(task_data.features[class_name]["feature_names"])
        extractor_col_indices[class_name] = list(range(col_offset, col_offset + n_feats))
        col_offset += n_feats
    return extractor_col_indices


def compute_native_importance(
    models: List,
    feature_names: List[str],
    model_type: str,
    output_dir: Optional[str] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    task_data=None,
    selected_extractors: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compute native feature importance across fold models.

    Args:
        models: List of trained models (one per fold).
        feature_names: Ordered list of feature names.
        model_type: 'adaboost' or 'xgboost'.
        output_dir: If provided, save results JSON to this directory.
        feature_groups: Optional group definitions from config.
        task_data: TaskData object (needed for group column mapping).
        selected_extractors: List of selected extractor class names
            (needed for group column mapping).

    Returns:
        Dict with importance analysis results.
    """
    fold_importance = []
    for model in models:
        imp = _extract_single_model_importance(model, feature_names, model_type)
        fold_importance.append(imp)

    stacked = np.stack(fold_importance)  # (n_folds, n_features)
    mean_importance = stacked.mean(axis=0)
    std_importance = stacked.std(axis=0)

    # Build ranked feature importance list
    importance_order = np.argsort(mean_importance)[::-1]
    feature_importance_ranked = [
        {
            "feature": feature_names[i],
            "importance": float(mean_importance[i]),
            "std": float(std_importance[i]),
        }
        for i in importance_order
    ]

    importance_type = 'total_gain' if model_type == 'xgboost' else 'impurity'
    print(f"\nNative feature importance ({importance_type}):")
    for rank, item in enumerate(feature_importance_ranked[:10], start=1):
        print(f"  {rank}. {item['feature']}: {item['importance']:.4f} (std={item['std']:.4f})")

    result: Dict[str, Any] = {
        'importance_type': importance_type,
        'feature_names': feature_names,
        'fold_importance': [imp.tolist() for imp in fold_importance],
        'feature_importance': mean_importance.tolist(),
        'feature_importance_std': std_importance.tolist(),
        'feature_importance_ranked': feature_importance_ranked,
    }

    # Extractor-level aggregation (sum importance across sub-features of each extractor)
    if task_data is not None and selected_extractors is not None:
        extractor_col_indices = _build_extractor_column_indices(
            selected_extractors, task_data,
        )
        if extractor_col_indices:
            extractor_names = list(extractor_col_indices.keys())
            fold_ext_imp = []
            for imp in fold_importance:
                e_imp = _aggregate_importance_by_group(imp, extractor_col_indices)
                fold_ext_imp.append(e_imp)

            ext_stacked = np.stack(fold_ext_imp)  # (n_folds, n_extractors)
            ext_mean = ext_stacked.mean(axis=0)
            ext_std = ext_stacked.std(axis=0)

            ext_order = np.argsort(ext_mean)[::-1]
            extractor_importance_ranked = [
                {
                    "extractor": extractor_names[i],
                    "importance": float(ext_mean[i]),
                    "std": float(ext_std[i]),
                }
                for i in ext_order
            ]

            print(f"\nExtractor-level importance ({importance_type}):")
            for rank, item in enumerate(extractor_importance_ranked[:15], start=1):
                print(f"  {rank}. {item['extractor']}: {item['importance']:.4f} (std={item['std']:.4f})")

            result['extractor_names'] = extractor_names
            result['extractor_importance'] = ext_mean.tolist()
            result['extractor_importance_std'] = ext_std.tolist()
            result['extractor_importance_ranked'] = extractor_importance_ranked

    # Group-level aggregation
    if feature_groups is not None and task_data is not None and selected_extractors is not None:
        from src.infer.analysis.shap_analysis import _build_group_column_indices
        group_col_indices = _build_group_column_indices(
            feature_groups, selected_extractors, task_data,
        )
        if group_col_indices:
            group_names = list(group_col_indices.keys())
            fold_group_imp = []
            for imp in fold_importance:
                g_imp = _aggregate_importance_by_group(imp, group_col_indices)
                fold_group_imp.append(g_imp)

            group_stacked = np.stack(fold_group_imp)  # (n_folds, n_groups)
            group_mean = group_stacked.mean(axis=0)
            group_std = group_stacked.std(axis=0)

            group_order = np.argsort(group_mean)[::-1]
            group_importance_ranked = [
                {
                    "group": group_names[i],
                    "importance": float(group_mean[i]),
                    "std": float(group_std[i]),
                }
                for i in group_order
            ]

            print(f"\nGroup-level importance ({importance_type}):")
            for rank, item in enumerate(group_importance_ranked[:10], start=1):
                print(f"  {rank}. {item['group']}: {item['importance']:.4f} (std={item['std']:.4f})")

            result['group_names'] = group_names
            result['group_importance'] = group_mean.tolist()
            result['group_importance_std'] = group_std.tolist()
            result['group_importance_ranked'] = group_importance_ranked

    # Save to disk
    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, "native_importance.json")
        with open(out_path, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"Native importance saved to: {out_path}")

    return result
