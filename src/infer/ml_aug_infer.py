"""Fit and evaluate models with supplied hyperparameters and augmented structures.

Each fold uses alternative structures only for its training samples.
Evaluation uses the original test samples.
"""

import gc
import os
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)

from src.task import TaskData
from src.training.ml_aug_trainer import (
    _collect_aug_train_data,
    _prepare_all_augmentor_data,
)
import src.infer.ml_infer as _ml_infer
from src.training.ml_trainer import RANDOM_SEED
from src.training.utils.ml_helpers import _select_and_concatenate_features


def _get_shap_output_dir(
    experiment_name: str,
    shap_subdir: Optional[str] = None,
) -> str:
    """Build SHAP output directory under result/infer/shap."""
    if shap_subdir:
        return os.path.join("result", "infer", "shap", shap_subdir, experiment_name)
    return os.path.join("result", "infer", "shap", experiment_name)


def _get_importance_output_dir(
    experiment_name: str,
    shap_subdir: Optional[str] = None,
) -> str:
    """Build native importance output directory under result/infer/importance."""
    if shap_subdir:
        return os.path.join("result", "infer", "importance", shap_subdir, experiment_name)
    return os.path.join("result", "infer", "importance", experiment_name)


# ============================================================================
# Classification Infer Functions (augment-aware)
# ============================================================================

def infer_random_forest_classifier_aug(
    task_data: TaskData,
    best_params: Dict[str, Any],
    experiment_name: str = "default",
    shap_subdir: Optional[str] = None,
    feature_mask: Optional[List[int]] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    feature_group_mask: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Infer with RandomForestClassifier + augmented training data."""
    from sklearn.ensemble import RandomForestClassifier

    from src.task import TargetType
    if task_data._target not in [TargetType.OS, TargetType.SP, TargetType.SPFE]:
        raise ValueError(
            f"Random forest classifier is only for classification tasks. "
            f"Got target type: {task_data._target}"
        )

    feature_bundle = _select_and_concatenate_features(
        task_data, feature_mask, feature_groups, feature_group_mask
    )
    X = feature_bundle['X']
    feature_names_list = feature_bundle['feature_names']
    selected_extractors = feature_bundle['selected_extractors']
    feature_mask = feature_bundle['feature_mask']

    y_original = task_data.labels
    y = np.array([task_data.label_mapping[label] for label in y_original])

    print(f"\nUsing pre-determined best parameters: {best_params}")

    # Prepare augmented data (once, outside fold loop)
    aug_data_list = _prepare_all_augmentor_data(
        task_data, selected_extractors, label_mapping=task_data.label_mapping,
    )

    print("\nTraining models for each fold (with augmented training data)...")
    models: List[RandomForestClassifier] = []
    fold_accuracies: List[float] = []
    fold_f1_scores: List[float] = []
    fold_precisions: List[float] = []
    fold_recalls: List[float] = []

    fold_idx_list, _ = task_data.get_split_index()
    for fold_idx, (train_idx, test_idx) in enumerate(fold_idx_list, start=1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Append augmented samples whose originals are in this fold's train set
        train_idx_set = set(train_idx)
        X_aug_train, y_aug_train = _collect_aug_train_data(
            aug_data_list, train_idx_set,
        )
        if X_aug_train is not None:
            print(
                f"  Fold {fold_idx}: +{len(y_aug_train)} aug samples "
                f"({len(y_train)} orig -> {len(y_train) + len(y_aug_train)} total)"
            )
            X_train = np.vstack([X_train, X_aug_train])
            y_train = np.concatenate([y_train, y_aug_train])

        model = RandomForestClassifier(
            random_state=RANDOM_SEED,
            n_estimators=best_params["n_estimators"],
            max_depth=best_params["max_depth"],
            min_samples_split=best_params["min_samples_split"],
            min_samples_leaf=best_params["min_samples_leaf"],
            max_features=best_params["max_features"],
            bootstrap=best_params["bootstrap"],
        )
        model.fit(X_train, y_train)
        models.append(model)

        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        fold_accuracies.append(acc)
        fold_f1_scores.append(f1_score(y_test, y_pred, average="macro"))
        fold_precisions.append(
            precision_score(y_test, y_pred, average="macro", zero_division=0)
        )
        fold_recalls.append(
            recall_score(y_test, y_pred, average="macro", zero_division=0)
        )

    mean_fold_accuracy = float(np.mean(fold_accuracies)) if fold_accuracies else None
    mean_fold_f1 = float(np.mean(fold_f1_scores)) if fold_f1_scores else None
    mean_fold_precision = float(np.mean(fold_precisions)) if fold_precisions else None
    mean_fold_recall = float(np.mean(fold_recalls)) if fold_recalls else None

    return {
        'models': models,
        'best_params': best_params,
        'selected_features': selected_extractors,
        'feature_names': feature_names_list,
        'n_features': len(feature_names_list),
        'n_samples': len(task_data.labels),
        'feature_mask': feature_mask,
        'fold_accuracies': fold_accuracies,
        'mean_fold_accuracy': mean_fold_accuracy,
        'fold_f1_scores': fold_f1_scores,
        'mean_fold_f1': mean_fold_f1,
        'fold_precisions': fold_precisions,
        'mean_fold_precision': mean_fold_precision,
        'fold_recalls': fold_recalls,
        'mean_fold_recall': mean_fold_recall,
    }


def infer_adaboost_classifier_aug(
    task_data: TaskData,
    best_params: Dict[str, Any],
    experiment_name: str = "default",
    shap_subdir: Optional[str] = None,
    feature_mask: Optional[List[int]] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    feature_group_mask: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Infer with AdaBoostClassifier + augmented training data."""
    from sklearn.ensemble import AdaBoostClassifier
    from sklearn.tree import DecisionTreeClassifier

    from src.task import TargetType
    if task_data._target not in [TargetType.OS, TargetType.SP, TargetType.SPFE]:
        raise ValueError(
            f"AdaBoost classifier is only for classification tasks. "
            f"Got target type: {task_data._target}"
        )

    feature_bundle = _select_and_concatenate_features(
        task_data, feature_mask, feature_groups, feature_group_mask
    )
    X = feature_bundle['X']
    feature_names_list = feature_bundle['feature_names']
    selected_extractors = feature_bundle['selected_extractors']
    feature_mask = feature_bundle['feature_mask']

    y_original = task_data.labels
    y = np.array([task_data.label_mapping[label] for label in y_original])

    print(f"\nUsing pre-determined best parameters: {best_params}")

    # Prepare augmented data (once, outside fold loop)
    aug_data_list = _prepare_all_augmentor_data(
        task_data, selected_extractors, label_mapping=task_data.label_mapping,
    )

    print("\nTraining models for each fold (with augmented training data)...")
    models: List[AdaBoostClassifier] = []
    fold_accuracies: List[float] = []
    fold_f1_scores: List[float] = []
    fold_precisions: List[float] = []
    fold_recalls: List[float] = []

    fold_idx_list, _ = task_data.get_split_index()
    for fold_idx, (train_idx, test_idx) in enumerate(fold_idx_list, start=1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        train_idx_set = set(train_idx)
        X_aug_train, y_aug_train = _collect_aug_train_data(
            aug_data_list, train_idx_set,
        )
        if X_aug_train is not None:
            print(
                f"  Fold {fold_idx}: +{len(y_aug_train)} aug samples "
                f"({len(y_train)} orig -> {len(y_train) + len(y_aug_train)} total)"
            )
            X_train = np.vstack([X_train, X_aug_train])
            y_train = np.concatenate([y_train, y_aug_train])

        base_tree = DecisionTreeClassifier(
            random_state=RANDOM_SEED,
            max_depth=best_params["estimator__max_depth"],
            min_samples_split=best_params["estimator__min_samples_split"],
            min_samples_leaf=best_params["estimator__min_samples_leaf"],
        )
        model = AdaBoostClassifier(
            estimator=base_tree,
            n_estimators=best_params["n_estimators"],
            learning_rate=best_params["learning_rate"],
            random_state=RANDOM_SEED,
        )
        model.fit(X_train, y_train)
        models.append(model)

        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        fold_accuracies.append(acc)
        fold_f1_scores.append(f1_score(y_test, y_pred, average="macro"))
        fold_precisions.append(
            precision_score(y_test, y_pred, average="macro", zero_division=0)
        )
        fold_recalls.append(
            recall_score(y_test, y_pred, average="macro", zero_division=0)
        )

    mean_fold_accuracy = float(np.mean(fold_accuracies)) if fold_accuracies else None
    mean_fold_f1 = float(np.mean(fold_f1_scores)) if fold_f1_scores else None
    mean_fold_precision = float(np.mean(fold_precisions)) if fold_precisions else None
    mean_fold_recall = float(np.mean(fold_recalls)) if fold_recalls else None

    infer_result = {
        'models': models,
        'best_params': best_params,
        'selected_features': selected_extractors,
        'feature_names': feature_names_list,
        'n_features': len(feature_names_list),
        'n_samples': len(task_data.labels),
        'feature_mask': feature_mask,
        'fold_accuracies': fold_accuracies,
        'mean_fold_accuracy': mean_fold_accuracy,
        'fold_f1_scores': fold_f1_scores,
        'mean_fold_f1': mean_fold_f1,
        'fold_precisions': fold_precisions,
        'mean_fold_precision': mean_fold_precision,
        'fold_recalls': fold_recalls,
        'mean_fold_recall': mean_fold_recall,
    }

    # SHAP analysis
    if _ml_infer.ENABLE_SHAP:
        from src.infer.analysis import shap_analysis
        shap_output_dir = _get_shap_output_dir(experiment_name, shap_subdir)
        shap_result = shap_analysis(
            infer_result, task_data, model_type="adaboost",
            output_dir=shap_output_dir, feature_groups=feature_groups,
        )
        infer_result['shap_result'] = shap_result

    # Native feature importance
    if _ml_infer.ENABLE_IMPORTANCE:
        from src.infer.analysis import compute_native_importance
        imp_output_dir = _get_importance_output_dir(experiment_name, shap_subdir)
        importance_result = compute_native_importance(
            models, feature_names_list, model_type="adaboost",
            output_dir=imp_output_dir, feature_groups=feature_groups,
            task_data=task_data, selected_extractors=selected_extractors,
        )
        infer_result['importance_result'] = importance_result

    return infer_result


def infer_xgboost_classifier_aug(
    task_data: TaskData,
    best_params: Dict[str, Any],
    experiment_name: str = "default",
    shap_subdir: Optional[str] = None,
    feature_mask: Optional[List[int]] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    feature_group_mask: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Infer with XGBoost classifier + augmented training data (GPU)."""
    import cupy as cp
    import xgboost as xgb

    from src.task import TargetType
    if task_data._target not in [TargetType.OS, TargetType.SP, TargetType.SPFE]:
        raise ValueError(
            f"XGBoost classifier is only for classification tasks. "
            f"Got target type: {task_data._target}"
        )

    feature_bundle = _select_and_concatenate_features(
        task_data, feature_mask, feature_groups, feature_group_mask
    )
    X = feature_bundle['X']
    feature_names_list = feature_bundle['feature_names']
    selected_extractors = feature_bundle['selected_extractors']
    feature_mask = feature_bundle['feature_mask']

    y_original = task_data.labels
    y = np.array([task_data.label_mapping[label] for label in y_original])

    num_classes = len(np.unique(y))

    print(f"\nUsing pre-determined best parameters: {best_params}")

    # Prepare augmented data (once, outside fold loop)
    aug_data_list = _prepare_all_augmentor_data(
        task_data, selected_extractors, label_mapping=task_data.label_mapping,
    )

    print("\nTraining models for each fold (with augmented training data)...")
    models: List[xgb.Booster] = []
    fold_accuracies: List[float] = []
    fold_f1_scores: List[float] = []
    fold_precisions: List[float] = []
    fold_recalls: List[float] = []

    fold_idx_list, _ = task_data.get_split_index()

    for fold_idx, (train_idx, test_idx) in enumerate(fold_idx_list, start=1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        train_idx_set = set(train_idx)
        X_aug_train, y_aug_train = _collect_aug_train_data(
            aug_data_list, train_idx_set,
        )
        if X_aug_train is not None:
            print(
                f"  Fold {fold_idx}: +{len(y_aug_train)} aug samples "
                f"({len(y_train)} orig -> {len(y_train) + len(y_aug_train)} total)"
            )
            X_train = np.vstack([X_train, X_aug_train])
            y_train = np.concatenate([y_train, y_aug_train])

        # Convert to CuPy arrays and create DMatrix
        X_train_gpu = cp.array(X_train)
        y_train_gpu = cp.array(y_train)
        X_test_gpu = cp.array(X_test)

        dtrain_fold = xgb.DMatrix(X_train_gpu, label=y_train_gpu)
        dtest_fold = xgb.DMatrix(X_test_gpu)

        final_params = {
            'device': 'cuda',
            'tree_method': 'hist',
            'max_depth': best_params['max_depth'],
            'learning_rate': best_params['learning_rate'],
            'subsample': best_params['subsample'],
            'eval_metric': 'mlogloss' if num_classes > 2 else 'logloss',
            'objective': 'multi:softprob' if num_classes > 2 else 'binary:logistic',
            'num_class': num_classes if num_classes > 2 else None,
            'seed': RANDOM_SEED
        }
        final_params = {k: v for k, v in final_params.items() if v is not None}

        model = xgb.train(
            final_params,
            dtrain_fold,
            num_boost_round=best_params['n_estimators']
        )
        models.append(model)

        y_pred_gpu = model.predict(dtest_fold)

        if num_classes > 2:
            y_pred_probs = cp.asnumpy(y_pred_gpu)
            y_pred = np.argmax(y_pred_probs, axis=1).astype(int)
        else:
            y_pred = cp.asnumpy((y_pred_gpu > 0.5).astype(int))

        acc = accuracy_score(y_test, y_pred)
        fold_accuracies.append(acc)
        fold_f1_scores.append(f1_score(y_test, y_pred, average="macro"))
        fold_precisions.append(
            precision_score(y_test, y_pred, average="macro", zero_division=0)
        )
        fold_recalls.append(
            recall_score(y_test, y_pred, average="macro", zero_division=0)
        )
        print(f"Fold {fold_idx} accuracy: {acc:.4f}")

    mean_fold_accuracy = float(np.mean(fold_accuracies)) if fold_accuracies else None
    mean_fold_f1 = float(np.mean(fold_f1_scores)) if fold_f1_scores else None
    mean_fold_precision = float(np.mean(fold_precisions)) if fold_precisions else None
    mean_fold_recall = float(np.mean(fold_recalls)) if fold_recalls else None
    print(f"\nMean fold accuracy: {mean_fold_accuracy:.4f}")

    cp.get_default_memory_pool().free_all_blocks()
    gc.collect()

    infer_result = {
        'models': models,
        'best_params': best_params,
        'selected_features': selected_extractors,
        'feature_names': feature_names_list,
        'n_features': len(feature_names_list),
        'n_samples': len(task_data.labels),
        'feature_mask': feature_mask,
        'fold_accuracies': fold_accuracies,
        'mean_fold_accuracy': mean_fold_accuracy,
        'fold_f1_scores': fold_f1_scores,
        'mean_fold_f1': mean_fold_f1,
        'fold_precisions': fold_precisions,
        'mean_fold_precision': mean_fold_precision,
        'fold_recalls': fold_recalls,
        'mean_fold_recall': mean_fold_recall,
    }

    # Native feature importance
    if _ml_infer.ENABLE_IMPORTANCE:
        from src.infer.analysis import compute_native_importance
        imp_output_dir = _get_importance_output_dir(experiment_name, shap_subdir)
        importance_result = compute_native_importance(
            models, feature_names_list, model_type="xgboost",
            output_dir=imp_output_dir, feature_groups=feature_groups,
            task_data=task_data, selected_extractors=selected_extractors,
        )
        infer_result['importance_result'] = importance_result

    return infer_result


def infer_svm_classifier_aug(
    task_data: TaskData,
    best_params: Dict[str, Any],
    experiment_name: str = "default",
    shap_subdir: Optional[str] = None,
    feature_mask: Optional[List[int]] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    feature_group_mask: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Infer with SVM classifier + augmented training data."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    from src.task import TargetType
    if task_data._target not in [TargetType.OS, TargetType.SP, TargetType.SPFE]:
        raise ValueError(
            f"SVM classifier is only for classification tasks. "
            f"Got target type: {task_data._target}"
        )

    feature_bundle = _select_and_concatenate_features(
        task_data, feature_mask, feature_groups, feature_group_mask
    )
    X = feature_bundle['X']
    feature_names_list = feature_bundle['feature_names']
    selected_extractors = feature_bundle['selected_extractors']
    feature_mask = feature_bundle['feature_mask']

    y_original = task_data.labels
    y = np.array([task_data.label_mapping[label] for label in y_original])

    print(f"\nUsing pre-determined best parameters: {best_params}")

    # Prepare augmented data (once, outside fold loop)
    aug_data_list = _prepare_all_augmentor_data(
        task_data, selected_extractors, label_mapping=task_data.label_mapping,
    )

    print("\nTraining models for each fold (with augmented training data)...")
    models: List[SVC] = []
    scalers: List[StandardScaler] = []
    fold_accuracies: List[float] = []
    fold_f1_scores: List[float] = []
    fold_precisions: List[float] = []
    fold_recalls: List[float] = []

    fold_idx_list, _ = task_data.get_split_index()

    for fold_idx, (train_idx, test_idx) in enumerate(fold_idx_list, start=1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        train_idx_set = set(train_idx)
        X_aug_train, y_aug_train = _collect_aug_train_data(
            aug_data_list, train_idx_set,
        )
        if X_aug_train is not None:
            print(
                f"  Fold {fold_idx}: +{len(y_aug_train)} aug samples "
                f"({len(y_train)} orig -> {len(y_train) + len(y_aug_train)} total)"
            )
            X_train = np.vstack([X_train, X_aug_train])
            y_train = np.concatenate([y_train, y_aug_train])

        # SVM requires feature scaling
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        scalers.append(scaler)

        model = SVC(
            random_state=RANDOM_SEED,
            max_iter=10000,
            **best_params
        )
        model.fit(X_train_scaled, y_train)
        models.append(model)

        y_pred = model.predict(X_test_scaled)

        acc = accuracy_score(y_test, y_pred)
        fold_accuracies.append(acc)
        fold_f1_scores.append(f1_score(y_test, y_pred, average="macro"))
        fold_precisions.append(
            precision_score(y_test, y_pred, average="macro", zero_division=0)
        )
        fold_recalls.append(
            recall_score(y_test, y_pred, average="macro", zero_division=0)
        )

    mean_fold_accuracy = float(np.mean(fold_accuracies)) if fold_accuracies else None
    mean_fold_f1 = float(np.mean(fold_f1_scores)) if fold_f1_scores else None
    mean_fold_precision = float(np.mean(fold_precisions)) if fold_precisions else None
    mean_fold_recall = float(np.mean(fold_recalls)) if fold_recalls else None

    return {
        'models': models,
        'scalers': scalers,
        'best_params': best_params,
        'selected_features': selected_extractors,
        'feature_names': feature_names_list,
        'n_features': len(feature_names_list),
        'n_samples': len(task_data.labels),
        'feature_mask': feature_mask,
        'fold_accuracies': fold_accuracies,
        'mean_fold_accuracy': mean_fold_accuracy,
        'fold_f1_scores': fold_f1_scores,
        'mean_fold_f1': mean_fold_f1,
        'fold_precisions': fold_precisions,
        'mean_fold_precision': mean_fold_precision,
        'fold_recalls': fold_recalls,
        'mean_fold_recall': mean_fold_recall,
    }


def infer_mlp_classifier_aug(
    task_data: TaskData,
    best_params: Dict[str, Any],
    experiment_name: str = "default",
    shap_subdir: Optional[str] = None,
    feature_mask: Optional[List[int]] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    feature_group_mask: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Infer with MLP classifier + augmented training data."""
    from sklearn.neural_network import MLPClassifier

    from src.task import TargetType
    if task_data._target not in [TargetType.OS, TargetType.SP, TargetType.SPFE]:
        raise ValueError(
            f"MLP classifier is only for classification tasks. "
            f"Got target type: {task_data._target}"
        )

    feature_bundle = _select_and_concatenate_features(
        task_data, feature_mask, feature_groups, feature_group_mask
    )
    X = feature_bundle['X']
    feature_names_list = feature_bundle['feature_names']
    selected_extractors = feature_bundle['selected_extractors']
    feature_mask = feature_bundle['feature_mask']

    y_original = task_data.labels
    y = np.array([task_data.label_mapping[label] for label in y_original])

    print(f"\nUsing pre-determined best parameters: {best_params}")

    # Prepare augmented data (once, outside fold loop)
    aug_data_list = _prepare_all_augmentor_data(
        task_data, selected_extractors, label_mapping=task_data.label_mapping,
    )

    print("\nTraining models for each fold (with augmented training data)...")
    models: List[MLPClassifier] = []
    fold_accuracies: List[float] = []
    fold_f1_scores: List[float] = []
    fold_precisions: List[float] = []
    fold_recalls: List[float] = []

    fold_idx_list, _ = task_data.get_split_index()

    for fold_idx, (train_idx, test_idx) in enumerate(fold_idx_list, start=1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        train_idx_set = set(train_idx)
        X_aug_train, y_aug_train = _collect_aug_train_data(
            aug_data_list, train_idx_set,
        )
        if X_aug_train is not None:
            print(
                f"  Fold {fold_idx}: +{len(y_aug_train)} aug samples "
                f"({len(y_train)} orig -> {len(y_train) + len(y_aug_train)} total)"
            )
            X_train = np.vstack([X_train, X_aug_train])
            y_train = np.concatenate([y_train, y_aug_train])

        model = MLPClassifier(
            random_state=RANDOM_SEED,
            max_iter=1000,
            **best_params
        )
        model.fit(X_train, y_train)
        models.append(model)

        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        fold_accuracies.append(acc)
        fold_f1_scores.append(f1_score(y_test, y_pred, average="macro"))
        fold_precisions.append(
            precision_score(y_test, y_pred, average="macro", zero_division=0)
        )
        fold_recalls.append(
            recall_score(y_test, y_pred, average="macro", zero_division=0)
        )
        print(f"Fold {fold_idx} accuracy: {acc:.4f}")

    mean_fold_accuracy = float(np.mean(fold_accuracies)) if fold_accuracies else None
    mean_fold_f1 = float(np.mean(fold_f1_scores)) if fold_f1_scores else None
    mean_fold_precision = float(np.mean(fold_precisions)) if fold_precisions else None
    mean_fold_recall = float(np.mean(fold_recalls)) if fold_recalls else None
    print(f"\nMean fold accuracy: {mean_fold_accuracy:.4f}")

    return {
        'models': models,
        'best_params': best_params,
        'selected_features': selected_extractors,
        'feature_names': feature_names_list,
        'n_features': len(feature_names_list),
        'n_samples': len(task_data.labels),
        'feature_mask': feature_mask,
        'fold_accuracies': fold_accuracies,
        'mean_fold_accuracy': mean_fold_accuracy,
        'fold_f1_scores': fold_f1_scores,
        'mean_fold_f1': mean_fold_f1,
        'fold_precisions': fold_precisions,
        'mean_fold_precision': mean_fold_precision,
        'fold_recalls': fold_recalls,
        'mean_fold_recall': mean_fold_recall,
    }


# ============================================================================
# Regression Infer Functions (augment-aware)
# ============================================================================

def infer_gradient_boosting_regressor_aug(
    task_data: TaskData,
    best_params: Dict[str, Any],
    experiment_name: str = "default",
    shap_subdir: Optional[str] = None,
    feature_mask: Optional[List[int]] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    feature_group_mask: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Infer with GradientBoostingRegressor + augmented training data."""
    from sklearn.ensemble import GradientBoostingRegressor

    from src.task import TargetType
    if task_data._target not in [TargetType.IS, TargetType.QS]:
        raise ValueError(
            f"Gradient boosting regressor is only for IS/QS tasks. "
            f"Got target type: {task_data._target}"
        )

    feature_bundle = _select_and_concatenate_features(
        task_data, feature_mask, feature_groups, feature_group_mask
    )
    X = feature_bundle['X']
    feature_names_list = feature_bundle['feature_names']
    selected_extractors = feature_bundle['selected_extractors']
    feature_mask = feature_bundle['feature_mask']

    y = task_data.labels.astype(float)

    print(f"\nUsing pre-determined best parameters: {best_params}")

    # Prepare augmented data (once, outside fold loop)
    aug_data_list = _prepare_all_augmentor_data(
        task_data, selected_extractors, label_mapping=None,
    )

    print("\nTraining GradientBoostingRegressor for each fold (with augmented training data)...")
    models: List[GradientBoostingRegressor] = []
    fold_rmse: List[float] = []
    fold_mae: List[float] = []
    fold_r2: List[float] = []
    fold_predictions: List[Dict[str, Any]] = []

    fold_idx_list, fold_compound_ids = task_data.get_split_index()
    for fold_id, ((train_idx, test_idx), (_, test_compound_ids)) in enumerate(
        zip(fold_idx_list, fold_compound_ids)
    ):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        train_idx_set = set(train_idx)
        X_aug_train, y_aug_train = _collect_aug_train_data(
            aug_data_list, train_idx_set,
        )
        if X_aug_train is not None:
            print(
                f"  Fold {fold_id + 1}: +{len(y_aug_train)} aug samples "
                f"({len(y_train)} orig -> {len(y_train) + len(y_aug_train)} total)"
            )
            X_train = np.vstack([X_train, X_aug_train])
            y_train = np.concatenate([y_train, y_aug_train])

        model = GradientBoostingRegressor(
            random_state=RANDOM_SEED,
            **best_params,
        )
        model.fit(X_train, y_train)
        models.append(model)

        y_pred = model.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        mae = float(mean_absolute_error(y_test, y_pred))
        r2 = float(r2_score(y_test, y_pred))

        fold_rmse.append(rmse)
        fold_mae.append(mae)
        fold_r2.append(r2)
        fold_predictions.append({
            'fold': fold_id,
            'test_indices': test_idx,
            'compound_ids': test_compound_ids,
            'y_true': y_test.tolist(),
            'y_pred': y_pred.tolist(),
        })
        print(f"Fold {fold_id + 1} - RMSE: {rmse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")

    mean_fold_rmse = float(np.mean(fold_rmse)) if fold_rmse else None
    mean_fold_mae = float(np.mean(fold_mae)) if fold_mae else None
    mean_fold_r2 = float(np.mean(fold_r2)) if fold_r2 else None
    print(f"\nMean RMSE: {mean_fold_rmse:.4f}, Mean MAE: {mean_fold_mae:.4f}, Mean R²: {mean_fold_r2:.4f}")

    infer_result = {
        'models': models,
        'best_params': best_params,
        'selected_features': selected_extractors,
        'feature_names': feature_names_list,
        'n_features': len(feature_names_list),
        'feature_mask': feature_mask,
        'fold_rmse': fold_rmse,
        'fold_mae': fold_mae,
        'fold_r2': fold_r2,
        'mean_fold_rmse': mean_fold_rmse,
        'mean_fold_mae': mean_fold_mae,
        'mean_fold_r2': mean_fold_r2,
        'fold_predictions': fold_predictions,
    }

    # SHAP analysis
    if _ml_infer.ENABLE_SHAP:
        from src.infer.analysis import shap_analysis
        shap_output_dir = _get_shap_output_dir(experiment_name, shap_subdir)
        shap_result = shap_analysis(
            infer_result, task_data, model_type="gb",
            output_dir=shap_output_dir, feature_groups=feature_groups,
        )
        infer_result['shap_result'] = shap_result

    return infer_result


def infer_random_forest_regressor_aug(
    task_data: TaskData,
    best_params: Dict[str, Any],
    experiment_name: str = "default",
    shap_subdir: Optional[str] = None,
    feature_mask: Optional[List[int]] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    feature_group_mask: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Infer with RandomForestRegressor + augmented training data."""
    from sklearn.ensemble import RandomForestRegressor

    from src.task import TargetType
    if task_data._target not in [TargetType.IS, TargetType.QS]:
        raise ValueError(
            f"Random forest regressor is only for IS/QS tasks. "
            f"Got target type: {task_data._target}"
        )

    feature_bundle = _select_and_concatenate_features(
        task_data, feature_mask, feature_groups, feature_group_mask
    )
    X = feature_bundle['X']
    feature_names_list = feature_bundle['feature_names']
    selected_extractors = feature_bundle['selected_extractors']
    feature_mask = feature_bundle['feature_mask']

    y = task_data.labels.astype(float)

    print(f"\nUsing pre-determined best parameters: {best_params}")

    # Prepare augmented data (once, outside fold loop)
    aug_data_list = _prepare_all_augmentor_data(
        task_data, selected_extractors, label_mapping=None,
    )

    print("\nTraining RandomForestRegressor for each fold (with augmented training data)...")
    models: List[RandomForestRegressor] = []
    fold_rmse: List[float] = []
    fold_mae: List[float] = []
    fold_r2: List[float] = []
    fold_predictions: List[Dict[str, Any]] = []

    fold_idx_list, fold_compound_ids = task_data.get_split_index()
    for fold_id, ((train_idx, test_idx), (_, test_compound_ids)) in enumerate(
        zip(fold_idx_list, fold_compound_ids)
    ):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        train_idx_set = set(train_idx)
        X_aug_train, y_aug_train = _collect_aug_train_data(
            aug_data_list, train_idx_set,
        )
        if X_aug_train is not None:
            print(
                f"  Fold {fold_id + 1}: +{len(y_aug_train)} aug samples "
                f"({len(y_train)} orig -> {len(y_train) + len(y_aug_train)} total)"
            )
            X_train = np.vstack([X_train, X_aug_train])
            y_train = np.concatenate([y_train, y_aug_train])

        model = RandomForestRegressor(
            random_state=RANDOM_SEED,
            n_jobs=-1,
            **best_params,
        )
        model.fit(X_train, y_train)
        models.append(model)

        y_pred = model.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        mae = float(mean_absolute_error(y_test, y_pred))
        r2 = float(r2_score(y_test, y_pred))

        fold_rmse.append(rmse)
        fold_mae.append(mae)
        fold_r2.append(r2)
        fold_predictions.append({
            'fold': fold_id,
            'test_indices': test_idx,
            'compound_ids': test_compound_ids,
            'y_true': y_test.tolist(),
            'y_pred': y_pred.tolist(),
        })
        print(f"Fold {fold_id + 1} - RMSE: {rmse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")

    mean_fold_rmse = float(np.mean(fold_rmse)) if fold_rmse else None
    mean_fold_mae = float(np.mean(fold_mae)) if fold_mae else None
    mean_fold_r2 = float(np.mean(fold_r2)) if fold_r2 else None
    print(f"\nMean RMSE: {mean_fold_rmse:.4f}, Mean MAE: {mean_fold_mae:.4f}, Mean R²: {mean_fold_r2:.4f}")

    return {
        'models': models,
        'best_params': best_params,
        'selected_features': selected_extractors,
        'feature_names': feature_names_list,
        'n_features': len(feature_names_list),
        'feature_mask': feature_mask,
        'fold_rmse': fold_rmse,
        'fold_mae': fold_mae,
        'fold_r2': fold_r2,
        'mean_fold_rmse': mean_fold_rmse,
        'mean_fold_mae': mean_fold_mae,
        'mean_fold_r2': mean_fold_r2,
        'fold_predictions': fold_predictions,
    }


def infer_adaboost_regressor_aug(
    task_data: TaskData,
    best_params: Dict[str, Any],
    experiment_name: str = "default",
    shap_subdir: Optional[str] = None,
    feature_mask: Optional[List[int]] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    feature_group_mask: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Infer with AdaBoostRegressor + augmented training data."""
    from sklearn.ensemble import AdaBoostRegressor
    from sklearn.tree import DecisionTreeRegressor

    from src.task import TargetType
    if task_data._target not in [TargetType.IS, TargetType.QS]:
        raise ValueError(
            f"AdaBoost regressor is only for IS/QS tasks. "
            f"Got target type: {task_data._target}"
        )

    feature_bundle = _select_and_concatenate_features(
        task_data, feature_mask, feature_groups, feature_group_mask
    )
    X = feature_bundle['X']
    feature_names_list = feature_bundle['feature_names']
    selected_extractors = feature_bundle['selected_extractors']
    feature_mask = feature_bundle['feature_mask']

    y = task_data.labels.astype(float)

    print(f"\nUsing pre-determined best parameters: {best_params}")

    # Prepare augmented data (once, outside fold loop)
    aug_data_list = _prepare_all_augmentor_data(
        task_data, selected_extractors, label_mapping=None,
    )

    print("\nTraining AdaBoostRegressor for each fold (with augmented training data)...")
    models: List[AdaBoostRegressor] = []
    fold_rmse: List[float] = []
    fold_mae: List[float] = []
    fold_r2: List[float] = []
    fold_predictions: List[Dict[str, Any]] = []

    fold_idx_list, fold_compound_ids = task_data.get_split_index()
    for fold_id, ((train_idx, test_idx), (_, test_compound_ids)) in enumerate(
        zip(fold_idx_list, fold_compound_ids)
    ):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        train_idx_set = set(train_idx)
        X_aug_train, y_aug_train = _collect_aug_train_data(
            aug_data_list, train_idx_set,
        )
        if X_aug_train is not None:
            print(
                f"  Fold {fold_id + 1}: +{len(y_aug_train)} aug samples "
                f"({len(y_train)} orig -> {len(y_train) + len(y_aug_train)} total)"
            )
            X_train = np.vstack([X_train, X_aug_train])
            y_train = np.concatenate([y_train, y_aug_train])

        base_tree = DecisionTreeRegressor(
            random_state=RANDOM_SEED,
            max_depth=best_params["estimator__max_depth"],
            min_samples_split=best_params["estimator__min_samples_split"],
            min_samples_leaf=best_params["estimator__min_samples_leaf"],
        )
        model = AdaBoostRegressor(
            estimator=base_tree,
            n_estimators=best_params["n_estimators"],
            learning_rate=best_params["learning_rate"],
            random_state=RANDOM_SEED,
        )
        model.fit(X_train, y_train)
        models.append(model)

        y_pred = model.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        mae = float(mean_absolute_error(y_test, y_pred))
        r2 = float(r2_score(y_test, y_pred))

        fold_rmse.append(rmse)
        fold_mae.append(mae)
        fold_r2.append(r2)
        fold_predictions.append({
            'fold': fold_id,
            'test_indices': test_idx,
            'compound_ids': test_compound_ids,
            'y_true': y_test.tolist(),
            'y_pred': y_pred.tolist(),
        })
        print(f"Fold {fold_id + 1} - RMSE: {rmse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")

    mean_fold_rmse = float(np.mean(fold_rmse)) if fold_rmse else None
    mean_fold_mae = float(np.mean(fold_mae)) if fold_mae else None
    mean_fold_r2 = float(np.mean(fold_r2)) if fold_r2 else None
    print(f"\nMean RMSE: {mean_fold_rmse:.4f}, Mean MAE: {mean_fold_mae:.4f}, Mean R²: {mean_fold_r2:.4f}")

    infer_result = {
        'models': models,
        'best_params': best_params,
        'selected_features': selected_extractors,
        'feature_names': feature_names_list,
        'n_features': len(feature_names_list),
        'feature_mask': feature_mask,
        'fold_rmse': fold_rmse,
        'fold_mae': fold_mae,
        'fold_r2': fold_r2,
        'mean_fold_rmse': mean_fold_rmse,
        'mean_fold_mae': mean_fold_mae,
        'mean_fold_r2': mean_fold_r2,
        'fold_predictions': fold_predictions,
    }

    # SHAP analysis
    if _ml_infer.ENABLE_SHAP:
        from src.infer.analysis import shap_analysis
        shap_output_dir = _get_shap_output_dir(experiment_name, shap_subdir)
        shap_result = shap_analysis(
            infer_result, task_data, model_type="adaboost",
            output_dir=shap_output_dir, feature_groups=feature_groups,
        )
        infer_result['shap_result'] = shap_result

    # Native feature importance
    if _ml_infer.ENABLE_IMPORTANCE:
        from src.infer.analysis import compute_native_importance
        imp_output_dir = _get_importance_output_dir(experiment_name, shap_subdir)
        importance_result = compute_native_importance(
            models, feature_names_list, model_type="adaboost",
            output_dir=imp_output_dir, feature_groups=feature_groups,
            task_data=task_data, selected_extractors=selected_extractors,
        )
        infer_result['importance_result'] = importance_result

    return infer_result


def infer_xgboost_regressor_aug(
    task_data: TaskData,
    best_params: Dict[str, Any],
    experiment_name: str = "default",
    shap_subdir: Optional[str] = None,
    feature_mask: Optional[List[int]] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    feature_group_mask: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Infer with XGBoost regressor + augmented training data (GPU)."""
    import cupy as cp
    import xgboost as xgb

    from src.task import TargetType
    if task_data._target not in [TargetType.IS, TargetType.QS]:
        raise ValueError(
            f"XGBoost regressor is only for IS/QS tasks. "
            f"Got target type: {task_data._target}"
        )

    feature_bundle = _select_and_concatenate_features(
        task_data, feature_mask, feature_groups, feature_group_mask
    )
    X = feature_bundle['X']
    feature_names_list = feature_bundle['feature_names']
    selected_extractors = feature_bundle['selected_extractors']
    feature_mask = feature_bundle['feature_mask']

    y = task_data.labels.astype(float)

    print(f"\nUsing pre-determined best parameters: {best_params}")

    # Prepare augmented data (once, outside fold loop)
    aug_data_list = _prepare_all_augmentor_data(
        task_data, selected_extractors, label_mapping=None,
    )

    print("\nTraining XGBoost regressor for each fold (with augmented training data)...")
    models: List[xgb.Booster] = []
    fold_rmse: List[float] = []
    fold_mae: List[float] = []
    fold_r2: List[float] = []
    fold_predictions: List[Dict[str, Any]] = []

    fold_idx_list, fold_compound_ids = task_data.get_split_index()

    for fold_id, ((train_idx, test_idx), (_, test_compound_ids)) in enumerate(
        zip(fold_idx_list, fold_compound_ids)
    ):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        train_idx_set = set(train_idx)
        X_aug_train, y_aug_train = _collect_aug_train_data(
            aug_data_list, train_idx_set,
        )
        if X_aug_train is not None:
            print(
                f"  Fold {fold_id + 1}: +{len(y_aug_train)} aug samples "
                f"({len(y_train)} orig -> {len(y_train) + len(y_aug_train)} total)"
            )
            X_train = np.vstack([X_train, X_aug_train])
            y_train = np.concatenate([y_train, y_aug_train])

        # Convert to CuPy arrays and create DMatrix
        X_train_gpu = cp.array(X_train)
        y_train_gpu = cp.array(y_train)
        X_test_gpu = cp.array(X_test)

        dtrain_fold = xgb.DMatrix(X_train_gpu, label=y_train_gpu)
        dtest_fold = xgb.DMatrix(X_test_gpu)

        final_params = {
            'device': 'cuda',
            'tree_method': 'hist',
            'max_depth': best_params['max_depth'],
            'learning_rate': best_params['learning_rate'],
            'subsample': best_params['subsample'],
            'eval_metric': 'rmse',
            'objective': 'reg:squarederror',
            'seed': RANDOM_SEED
        }

        model = xgb.train(
            final_params,
            dtrain_fold,
            num_boost_round=best_params['n_estimators']
        )
        models.append(model)

        y_pred_gpu = model.predict(dtest_fold)
        y_pred = cp.asnumpy(y_pred_gpu)

        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        mae = float(mean_absolute_error(y_test, y_pred))
        r2 = float(r2_score(y_test, y_pred))

        fold_rmse.append(rmse)
        fold_mae.append(mae)
        fold_r2.append(r2)
        fold_predictions.append({
            'fold': fold_id,
            'test_indices': test_idx,
            'compound_ids': test_compound_ids,
            'y_true': y_test.tolist(),
            'y_pred': y_pred.tolist(),
        })
        print(f"Fold {fold_id + 1} - RMSE: {rmse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")

    mean_fold_rmse = float(np.mean(fold_rmse)) if fold_rmse else None
    mean_fold_mae = float(np.mean(fold_mae)) if fold_mae else None
    mean_fold_r2 = float(np.mean(fold_r2)) if fold_r2 else None
    print(f"\nMean RMSE: {mean_fold_rmse:.4f}, Mean MAE: {mean_fold_mae:.4f}, Mean R²: {mean_fold_r2:.4f}")

    cp.get_default_memory_pool().free_all_blocks()
    gc.collect()

    infer_result = {
        'models': models,
        'best_params': best_params,
        'selected_features': selected_extractors,
        'feature_names': feature_names_list,
        'n_features': len(feature_names_list),
        'feature_mask': feature_mask,
        'fold_rmse': fold_rmse,
        'fold_mae': fold_mae,
        'fold_r2': fold_r2,
        'mean_fold_rmse': mean_fold_rmse,
        'mean_fold_mae': mean_fold_mae,
        'mean_fold_r2': mean_fold_r2,
        'fold_predictions': fold_predictions,
    }

    # SHAP analysis
    if _ml_infer.ENABLE_SHAP:
        from src.infer.analysis import shap_analysis
        shap_output_dir = _get_shap_output_dir(experiment_name, shap_subdir)
        shap_result = shap_analysis(
            infer_result, task_data, model_type="xgboost",
            output_dir=shap_output_dir, feature_groups=feature_groups,
        )
        infer_result['shap_result'] = shap_result

    # Native feature importance
    if _ml_infer.ENABLE_IMPORTANCE:
        from src.infer.analysis import compute_native_importance
        imp_output_dir = _get_importance_output_dir(experiment_name, shap_subdir)
        importance_result = compute_native_importance(
            models, feature_names_list, model_type="xgboost",
            output_dir=imp_output_dir, feature_groups=feature_groups,
            task_data=task_data, selected_extractors=selected_extractors,
        )
        infer_result['importance_result'] = importance_result

    return infer_result


def infer_svr_regressor_aug(
    task_data: TaskData,
    best_params: Dict[str, Any],
    experiment_name: str = "default",
    shap_subdir: Optional[str] = None,
    feature_mask: Optional[List[int]] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    feature_group_mask: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Infer with SVR regressor + augmented training data."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVR

    from src.task import TargetType
    if task_data._target not in [TargetType.IS, TargetType.QS]:
        raise ValueError(
            f"SVR regressor is only for IS/QS tasks. "
            f"Got target type: {task_data._target}"
        )

    feature_bundle = _select_and_concatenate_features(
        task_data, feature_mask, feature_groups, feature_group_mask
    )
    X = feature_bundle['X']
    feature_names_list = feature_bundle['feature_names']
    selected_extractors = feature_bundle['selected_extractors']
    feature_mask = feature_bundle['feature_mask']

    y = task_data.labels.astype(float)

    print(f"\nUsing pre-determined best parameters: {best_params}")

    # Prepare augmented data (once, outside fold loop)
    aug_data_list = _prepare_all_augmentor_data(
        task_data, selected_extractors, label_mapping=None,
    )

    print("\nTraining SVR for each fold (with augmented training data)...")
    models: List[SVR] = []
    scalers: List[StandardScaler] = []
    fold_rmse: List[float] = []
    fold_mae: List[float] = []
    fold_r2: List[float] = []
    fold_predictions: List[Dict[str, Any]] = []

    fold_idx_list, fold_compound_ids = task_data.get_split_index()
    for fold_id, ((train_idx, test_idx), (_, test_compound_ids)) in enumerate(
        zip(fold_idx_list, fold_compound_ids)
    ):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        train_idx_set = set(train_idx)
        X_aug_train, y_aug_train = _collect_aug_train_data(
            aug_data_list, train_idx_set,
        )
        if X_aug_train is not None:
            print(
                f"  Fold {fold_id + 1}: +{len(y_aug_train)} aug samples "
                f"({len(y_train)} orig -> {len(y_train) + len(y_aug_train)} total)"
            )
            X_train = np.vstack([X_train, X_aug_train])
            y_train = np.concatenate([y_train, y_aug_train])

        # SVR requires feature scaling
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        scalers.append(scaler)

        model = SVR(
            max_iter=10000,
            **best_params,
        )
        model.fit(X_train_scaled, y_train)
        models.append(model)

        y_pred = model.predict(X_test_scaled)
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        mae = float(mean_absolute_error(y_test, y_pred))
        r2 = float(r2_score(y_test, y_pred))

        fold_rmse.append(rmse)
        fold_mae.append(mae)
        fold_r2.append(r2)
        fold_predictions.append({
            'fold': fold_id,
            'test_indices': test_idx,
            'compound_ids': test_compound_ids,
            'y_true': y_test.tolist(),
            'y_pred': y_pred.tolist(),
        })
        print(f"Fold {fold_id + 1} - RMSE: {rmse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")

    mean_fold_rmse = float(np.mean(fold_rmse)) if fold_rmse else None
    mean_fold_mae = float(np.mean(fold_mae)) if fold_mae else None
    mean_fold_r2 = float(np.mean(fold_r2)) if fold_r2 else None
    print(f"\nMean RMSE: {mean_fold_rmse:.4f}, Mean MAE: {mean_fold_mae:.4f}, Mean R²: {mean_fold_r2:.4f}")

    return {
        'models': models,
        'scalers': scalers,
        'best_params': best_params,
        'selected_features': selected_extractors,
        'feature_names': feature_names_list,
        'n_features': len(feature_names_list),
        'feature_mask': feature_mask,
        'fold_rmse': fold_rmse,
        'fold_mae': fold_mae,
        'fold_r2': fold_r2,
        'mean_fold_rmse': mean_fold_rmse,
        'mean_fold_mae': mean_fold_mae,
        'mean_fold_r2': mean_fold_r2,
        'fold_predictions': fold_predictions,
    }


def infer_mlp_regressor_aug(
    task_data: TaskData,
    best_params: Dict[str, Any],
    experiment_name: str = "default",
    shap_subdir: Optional[str] = None,
    feature_mask: Optional[List[int]] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    feature_group_mask: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Infer with MLP regressor + augmented training data."""
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler

    from src.task import TargetType
    if task_data._target not in [TargetType.IS, TargetType.QS]:
        raise ValueError(
            f"MLP regressor is only for IS/QS tasks. "
            f"Got target type: {task_data._target}"
        )

    feature_bundle = _select_and_concatenate_features(
        task_data, feature_mask, feature_groups, feature_group_mask
    )
    X = feature_bundle['X']
    feature_names_list = feature_bundle['feature_names']
    selected_extractors = feature_bundle['selected_extractors']
    feature_mask = feature_bundle['feature_mask']

    y = task_data.labels.astype(float)

    print(f"\nUsing pre-determined best parameters: {best_params}")

    # Prepare augmented data (once, outside fold loop)
    aug_data_list = _prepare_all_augmentor_data(
        task_data, selected_extractors, label_mapping=None,
    )

    print("\nTraining MLP Regressor for each fold (with augmented training data)...")
    models: List[MLPRegressor] = []
    scalers: List[StandardScaler] = []
    fold_rmse: List[float] = []
    fold_mae: List[float] = []
    fold_r2: List[float] = []
    fold_predictions: List[Dict[str, Any]] = []

    fold_idx_list, fold_compound_ids = task_data.get_split_index()
    for fold_id, ((train_idx, test_idx), (_, test_compound_ids)) in enumerate(
        zip(fold_idx_list, fold_compound_ids)
    ):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        train_idx_set = set(train_idx)
        X_aug_train, y_aug_train = _collect_aug_train_data(
            aug_data_list, train_idx_set,
        )
        if X_aug_train is not None:
            print(
                f"  Fold {fold_id + 1}: +{len(y_aug_train)} aug samples "
                f"({len(y_train)} orig -> {len(y_train) + len(y_aug_train)} total)"
            )
            X_train = np.vstack([X_train, X_aug_train])
            y_train = np.concatenate([y_train, y_aug_train])

        # MLP benefits from feature scaling
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        scalers.append(scaler)

        model = MLPRegressor(
            random_state=RANDOM_SEED,
            max_iter=1000,
            **best_params,
        )
        model.fit(X_train_scaled, y_train)
        models.append(model)

        y_pred = model.predict(X_test_scaled)
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        mae = float(mean_absolute_error(y_test, y_pred))
        r2 = float(r2_score(y_test, y_pred))

        fold_rmse.append(rmse)
        fold_mae.append(mae)
        fold_r2.append(r2)
        fold_predictions.append({
            'fold': fold_id,
            'test_indices': test_idx,
            'compound_ids': test_compound_ids,
            'y_true': y_test.tolist(),
            'y_pred': y_pred.tolist(),
        })
        print(f"Fold {fold_id + 1} - RMSE: {rmse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")

    mean_fold_rmse = float(np.mean(fold_rmse)) if fold_rmse else None
    mean_fold_mae = float(np.mean(fold_mae)) if fold_mae else None
    mean_fold_r2 = float(np.mean(fold_r2)) if fold_r2 else None
    print(f"\nMean RMSE: {mean_fold_rmse:.4f}, Mean MAE: {mean_fold_mae:.4f}, Mean R²: {mean_fold_r2:.4f}")

    return {
        'models': models,
        'scalers': scalers,
        'best_params': best_params,
        'selected_features': selected_extractors,
        'feature_names': feature_names_list,
        'n_features': len(feature_names_list),
        'feature_mask': feature_mask,
        'fold_rmse': fold_rmse,
        'fold_mae': fold_mae,
        'fold_r2': fold_r2,
        'mean_fold_rmse': mean_fold_rmse,
        'mean_fold_mae': mean_fold_mae,
        'mean_fold_r2': mean_fold_r2,
        'fold_predictions': fold_predictions,
    }
