"""Dispatch model training and assemble feature matrices from supplied masks."""

from typing import List, Dict, Any, Optional

import numpy as np

from src.task import TaskData


# ============================================================================
# Augment Detection & Flow Helpers
# ============================================================================

def _task_has_augment_data(task_data: TaskData) -> bool:
    """Return True when TaskData carries extracted augmentor payloads."""
    return bool(getattr(task_data, "augmentors", ())) and bool(
        getattr(task_data, "augmentor_features", {})
    )


def _train_ml_model_without_augment(
    trainer_func,
    task_data: TaskData,
    feature_mask: Optional[List[int]],
    feature_groups: Optional[Dict[str, List[str]]],
    feature_group_mask: Optional[List[int]],
) -> Dict[str, Any]:
    """Train on the original samples with the supplied feature settings."""
    return trainer_func(
        task_data=task_data,
        feature_mask=feature_mask,
        feature_groups=feature_groups,
        feature_group_mask=feature_group_mask,
    )


def _train_ml_model_with_augment(
    trainer_func,
    task_data: TaskData,
    feature_mask: Optional[List[int]],
    feature_groups: Optional[Dict[str, List[str]]],
    feature_group_mask: Optional[List[int]],
) -> Dict[str, Any]:
    """Train with augmented samples and the supplied feature settings."""
    return trainer_func(
        task_data=task_data,
        feature_mask=feature_mask,
        feature_groups=feature_groups,
        feature_group_mask=feature_group_mask,
    )


# ============================================================================
# Unified ML Training Entry Point
# ============================================================================

def train_ml_model(
    task_data: TaskData,
    model_type: str,
    feature_mask: Optional[List[int]] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    feature_group_mask: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Choose a trainer by target, model type, and availability of augmented data."""
    normalized_model_type = model_type.lower().strip()

    from src.task import TargetType
    from src.training.ml_trainer import (
        train_random_forest_classifier,
        train_adaboost_classifier,
        train_xgboost_classifier,
        train_svm_classifier,
        train_mlp_classifier,
        train_gradient_boosting_regressor,
        train_random_forest_regressor,
        train_adaboost_regressor,
        train_xgboost_regressor,
        train_svr_regressor,
        train_mlp_regressor,
    )
    from src.training.ml_aug_trainer import (
        train_random_forest_classifier_aug,
        train_adaboost_classifier_aug,
        train_xgboost_classifier_aug,
        train_svm_classifier_aug,
        train_mlp_classifier_aug,
        train_gradient_boosting_regressor_aug,
        train_random_forest_regressor_aug,
        train_adaboost_regressor_aug,
        train_xgboost_regressor_aug,
        train_svr_regressor_aug,
        train_mlp_regressor_aug,
    )

    has_augment_data = _task_has_augment_data(task_data)
    classification_targets = {TargetType.OS, TargetType.SP, TargetType.SPFE}

    if has_augment_data:
        if task_data.target in classification_targets:
            trainer_map = {
                "rf": train_random_forest_classifier_aug,
                "adaboost": train_adaboost_classifier_aug,
                "xgboost": train_xgboost_classifier_aug,
                "svm": train_svm_classifier_aug,
                "mlp": train_mlp_classifier_aug,
            }
            model_role = "classifier"
        else:
            trainer_map = {
                "gb": train_gradient_boosting_regressor_aug,
                "gradient_boosting": train_gradient_boosting_regressor_aug,
                "rf": train_random_forest_regressor_aug,
                "adaboost": train_adaboost_regressor_aug,
                "xgboost": train_xgboost_regressor_aug,
                "svr": train_svr_regressor_aug,
                "mlp": train_mlp_regressor_aug,
            }
            model_role = "regressor"

        trainer_func = trainer_map.get(normalized_model_type)
        if trainer_func is None:
            available = sorted(trainer_map.keys())
            raise ValueError(
                f"Unknown {model_role} type (aug): {model_type}. "
                f"Available options: {available}"
            )

        return _train_ml_model_with_augment(
            trainer_func=trainer_func,
            task_data=task_data,
            feature_mask=feature_mask,
            feature_groups=feature_groups,
            feature_group_mask=feature_group_mask,
        )
    else:
        if task_data.target in classification_targets:
            trainer_map = {
                "rf": train_random_forest_classifier,
                "adaboost": train_adaboost_classifier,
                "xgboost": train_xgboost_classifier,
                "svm": train_svm_classifier,
                "mlp": train_mlp_classifier,
            }
            model_role = "classifier"
        else:
            trainer_map = {
                "gb": train_gradient_boosting_regressor,
                "gradient_boosting": train_gradient_boosting_regressor,
                "rf": train_random_forest_regressor,
                "adaboost": train_adaboost_regressor,
                "xgboost": train_xgboost_regressor,
                "svr": train_svr_regressor,
                "mlp": train_mlp_regressor,
            }
            model_role = "regressor"

        trainer_func = trainer_map.get(normalized_model_type)
        if trainer_func is None:
            available = sorted(trainer_map.keys())
            raise ValueError(
                f"Unknown {model_role} type: {model_type}. "
                f"Available options: {available}"
            )

        return _train_ml_model_without_augment(
            trainer_func=trainer_func,
            task_data=task_data,
            feature_mask=feature_mask,
            feature_groups=feature_groups,
            feature_group_mask=feature_group_mask,
        )


# ============================================================================
# Feature Masks and Matrix Assembly
# ============================================================================

def _expand_group_mask_to_extractor_mask(
    feature_groups: Dict[str, List[str]],
    feature_group_mask: List[int],
    available_extractors: List[str]
) -> List[int]:
    """
    Expand coarse-grained group mask to fine-grained extractor mask.

    Args:
        feature_groups: {"group1": ["feat_type1", "feat_type2"], "group2": ["feat_type3"]}
                       where feat_type values are config 'type' names (e.g., "distortion_cshm_v2")
        feature_group_mask: [1, 0] (enable group1, disable group2)
        available_extractors: ["ClassName1", "ClassName2", "ClassName3"]
                             where values are class names (e.g., "CshmFeatureExtractorV2")

    Returns:
        [1, 1, 0] (extractor-level mask)
    """
    from src.utils import get_feature_type_to_class_name_mapping

    # Get type → class name mapping
    type_to_class = get_feature_type_to_class_name_mapping()

    group_names = list(feature_groups.keys())
    n_groups = len(group_names)

    # Validate group mask length
    if len(feature_group_mask) != n_groups:
        raise ValueError(
            f"feature_group_mask length ({len(feature_group_mask)}) must match "
            f"number of groups ({n_groups}). Groups: {group_names}"
        )

    # Validate group mask values
    if not all(x in [0, 1] for x in feature_group_mask):
        raise ValueError(
            f"feature_group_mask must contain only 0 or 1. Got {feature_group_mask}"
        )

    # Initialize extractor mask with all zeros
    extractor_mask = [0] * len(available_extractors)

    # Expand group mask to extractor mask
    for group_idx, use_group in enumerate(feature_group_mask):
        if use_group == 1:
            group_name = group_names[group_idx]
            type_names_in_group = feature_groups[group_name]

            # Convert type names to class names and set mask
            for type_name in type_names_in_group:
                # Convert type to class name
                class_name = type_to_class.get(type_name)
                if class_name is None:
                    print(f"Warning: Unknown feature type '{type_name}' in group '{group_name}'. "
                          f"Not found in type→class mapping. Skipping.")
                    continue

                # Find this class name in available extractors
                if class_name in available_extractors:
                    idx = available_extractors.index(class_name)
                    extractor_mask[idx] = 1
                else:
                    print(f"Warning: Feature type '{type_name}' (class '{class_name}') in group '{group_name}' "
                          f"not found in available extractors. Skipping.")

    # Check if at least one extractor is selected
    if sum(extractor_mask) == 0:
        raise ValueError(
            f"No extractors selected by group mask {feature_group_mask}. "
            f"At least one group must be enabled."
        )

    return extractor_mask


def _select_and_concatenate_features(
    task_data: TaskData,
    feature_mask: Optional[List[int]] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    feature_group_mask: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """
    Select feature extractors and concatenate results.

    Priority:
    1. If feature_groups is provided:
       - If feature_group_mask is also provided → use it
       - If feature_group_mask is None → use all groups (auto-generate [1, 1, ..., 1])
       Then expand group mask to extractor mask
    2. If only feature_mask is provided → use fine-grained extractor mask
    3. Otherwise → use all extractors
    """

    available_extractors = list(task_data.features.keys())
    n_extractors = len(available_extractors)

    # Priority 1: Use coarse-grained group mask
    if feature_groups is not None:
        # If group mask not provided, auto-generate to use all groups
        if feature_group_mask is None:
            n_groups = len(feature_groups)
            feature_group_mask = [1] * n_groups
            print(f"feature_groups defined but feature_group_mask not provided.")
            print(f"Auto-generating mask to use all groups: {feature_group_mask}")

        # Expand group mask to extractor mask
        feature_mask = _expand_group_mask_to_extractor_mask(
            feature_groups=feature_groups,
            feature_group_mask=feature_group_mask,
            available_extractors=available_extractors
        )
        print(f"Using coarse-grained feature group mask")
        print(f"Feature groups: {list(feature_groups.keys())}")
        print(f"Group mask: {feature_group_mask}")
        print(f"Expanded to extractor mask: {feature_mask}")

    # Priority 2: Use fine-grained extractor mask or default to all
    elif feature_mask is None:
        feature_mask = [1] * n_extractors

    # Validate feature_mask
    if not isinstance(feature_mask, list):
        raise TypeError(
            f"feature_mask must be None or List[int]. Got {type(feature_mask)}"
        )

    if len(feature_mask) != n_extractors:
        raise ValueError(
            f"feature_mask length ({len(feature_mask)}) must match "
            f"number of feature extractors ({n_extractors}). "
            f"Available extractors: {available_extractors}"
        )

    if not all(x in [0, 1] for x in feature_mask):
        raise ValueError(
            f"feature_mask must contain only 0 or 1. Got {feature_mask}"
        )

    # Select extractors based on mask
    selected_extractors = [
        extractor for extractor, use in zip(available_extractors, feature_mask)
        if use == 1
    ]

    if not selected_extractors:
        raise ValueError(
            f"No feature extractors selected by mask {feature_mask}. "
            "At least one position must be 1."
        )

    print(f"Available feature extractors: {available_extractors}")
    print(f"Feature mask: {feature_mask}")
    print(f"Selected feature extractors: {selected_extractors}")

    feature_arrays: List[np.ndarray] = []
    feature_names_list: List[str] = []

    for extractor_name in selected_extractors:
        features = task_data.features[extractor_name]['features']
        names = task_data.features[extractor_name]['feature_names']

        feature_arrays.append(features)
        feature_names_list.extend(names)

    if len(feature_arrays) == 1:
        X = feature_arrays[0]
    else:
        X = np.hstack(feature_arrays)

    print(f"Assembled feature matrix shape: {X.shape}")
    print(f"Total number of features: {len(feature_names_list)}")

    return {
        'X': X,
        'feature_names': feature_names_list,
        'selected_extractors': selected_extractors,
        'feature_mask': feature_mask,
    }
