"""Train and tune models with structure-based data augmentation.

Each fold uses alternative structures only for its training samples.
Evaluation uses the original test samples.
"""

from typing import List, Dict, Any, Optional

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
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from src.task import TaskData
from src.training.ml_trainer import (
    RANDOM_SEED,
    N_JOBS,
    VERBOSE,
    ADABOOST_PARAM_GRID,
    ADABOOST_REGRESSOR_PARAM_GRID,
    GRADIENT_BOOSTING_PARAM_GRID,
    MLP_CLASSIFIER_PARAM_DISTRIBUTIONS,
    MLP_REGRESSOR_PARAM_DISTRIBUTIONS,
    RANDOM_FOREST_PARAM_GRID,
    RANDOM_FOREST_REGRESSOR_PARAM_GRID,
    SVR_PARAM_GRID,
    SVM_PARAM_GRID,
    XGBOOST_PARAM_GRID,
    XGBOOST_REGRESSOR_PARAM_GRID,
    _select_and_concatenate_features,
)


# ---------------------------------------------------------------------------
# Augmentation helpers
# ---------------------------------------------------------------------------

def _concatenate_augmentor_features(
    aug_features: Dict[str, Dict[str, Any]],
    selected_extractors: List[str],
) -> np.ndarray:
    """Select and concatenate features for a single augmentor.

    Applies the same extractor selection as determined by the original
    ``_select_and_concatenate_features`` call so that columns are aligned.

    Args:
        aug_features: Per-extractor feature dict for one augmentor, i.e.
            ``task_data.augmentor_features[aug_key]``.
            Structure: ``{extractor_name: {'features': ndarray, 'feature_names': [...]}}``
        selected_extractors: Extractor names selected by the original
            feature mask (from ``feature_bundle['selected_extractors']``).

    Returns:
        Feature matrix of shape ``(n_aug_samples, n_selected_features)``.
    """
    arrays: List[np.ndarray] = []
    for extractor_name in selected_extractors:
        if extractor_name not in aug_features:
            raise ValueError(
                f"Augmentor is missing extractor '{extractor_name}'. "
                f"Available: {list(aug_features.keys())}"
            )
        arrays.append(aug_features[extractor_name]['features'])

    if len(arrays) == 1:
        return arrays[0]
    return np.hstack(arrays)


def _prepare_all_augmentor_data(
    task_data: TaskData,
    selected_extractors: List[str],
    label_mapping: Optional[Dict[float, int]] = None,
) -> List[Dict[str, Any]]:
    """Build per-augmentor X / y arrays aligned with the original data indices.

    Args:
        task_data: The TaskData instance carrying ``augmentor_features``,
            ``augmentor_labels`` and ``augmentors``.
        selected_extractors: Extractor names selected by feature mask.
        label_mapping: If not None (classification), map raw labels to ints.

    Returns:
        A list of dicts, one per augmentor, each containing:
            - ``X``: feature matrix ``(n_aug, n_features)``
            - ``y``: label array ``(n_aug,)``
            - ``original_indices``: list mapping aug sample → original loader idx
    """
    aug_data_list: List[Dict[str, Any]] = []

    for aug_idx, augmentor in enumerate(task_data.augmentors):
        aug_key = f"{aug_idx}:{augmentor.name}"

        # Features
        X_aug = _concatenate_augmentor_features(
            task_data.augmentor_features[aug_key],
            selected_extractors,
        )

        # Labels
        y_raw = task_data.augmentor_labels[aug_key]
        if label_mapping is not None:
            y_aug = np.array([label_mapping[label] for label in y_raw])
        else:
            y_aug = y_raw

        aug_data_list.append({
            'X': X_aug,
            'y': y_aug,
            'original_indices': augmentor.original_indices,
        })

        print(
            f"[Aug] {aug_key}: {X_aug.shape[0]} samples, "
            f"{X_aug.shape[1]} features"
        )

    return aug_data_list


def _collect_aug_train_data(
    aug_data_list: List[Dict[str, Any]],
    train_idx_set: set,
) -> tuple:
    """Gather augmented samples whose originals belong to the training fold.

    Args:
        aug_data_list: Output of ``_prepare_all_augmentor_data``.
        train_idx_set: Set of original-data indices in the current training fold.

    Returns:
        ``(X_aug_train, y_aug_train)`` – concatenated arrays from all augmentors,
        or ``(None, None)`` if no augmented samples qualify.
    """
    X_parts: List[np.ndarray] = []
    y_parts: List[np.ndarray] = []

    for aug_data in aug_data_list:
        # Find augmentor samples whose original index is in training set
        mask = [
            i for i, orig_idx in enumerate(aug_data['original_indices'])
            if orig_idx in train_idx_set
        ]
        if mask:
            X_parts.append(aug_data['X'][mask])
            y_parts.append(aug_data['y'][mask])

    if not X_parts:
        return None, None

    return np.vstack(X_parts), np.concatenate(y_parts)


# ---------------------------------------------------------------------------
# Augment-aware classifier functions
# ---------------------------------------------------------------------------

def train_random_forest_classifier_aug(
    task_data: TaskData,
    feature_mask: Optional[List[int]] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    feature_group_mask: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Train RandomForestClassifier with augmented data in training folds."""
    # Lazy import for RandomForest
    from sklearn.ensemble import RandomForestClassifier

    # Verify this is a classification task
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

    # Map labels to integers for classification
    y_original = task_data.labels
    y = np.array([task_data.label_mapping[label] for label in y_original])

    # Use global parameter grid
    param_grid = RANDOM_FOREST_PARAM_GRID

    # Perform grid search (on original data only)
    print("\nStarting grid search for hyperparameters...")
    rf = RandomForestClassifier(random_state=RANDOM_SEED, n_jobs=N_JOBS)

    search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        cv=task_data.split_folds,
        scoring="accuracy",
        n_jobs=N_JOBS,
        verbose=VERBOSE
    )

    search.fit(X, y)
    best_params = search.best_params_
    best_score = search.best_score_

    print(f"Best parameters found: {best_params}")
    print(f"Best cross-validation accuracy: {best_score:.4f}")

    # Prepare augmented data (once, outside fold loop)
    aug_data_list = _prepare_all_augmentor_data(
        task_data, selected_extractors, label_mapping=task_data.label_mapping,
    )

    # Train a model for each fold using best parameters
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

        # Create model with best parameters
        model = RandomForestClassifier(
            random_state=RANDOM_SEED,
            n_jobs=N_JOBS,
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
        'best_score': best_score,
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


def train_adaboost_classifier_aug(
    task_data: TaskData,
    feature_mask: Optional[List[int]] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    feature_group_mask: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Train AdaBoostClassifier with augmented data in training folds."""
    # Lazy imports for AdaBoost
    from sklearn.ensemble import AdaBoostClassifier
    from sklearn.tree import DecisionTreeClassifier

    # Verify this is a classification task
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

    # Map labels to integers for classification
    y_original = task_data.labels
    y = np.array([task_data.label_mapping[label] for label in y_original])

    # Use global parameter grid
    param_grid = ADABOOST_PARAM_GRID

    # Perform grid search (on original data only)
    print("\nStarting grid search for hyperparameters...")
    base_tree = DecisionTreeClassifier(random_state=RANDOM_SEED)
    adaboost = AdaBoostClassifier(
        estimator=base_tree,
        n_estimators=50,
        learning_rate=1.0,
        random_state=RANDOM_SEED
    )

    search = GridSearchCV(
        estimator=adaboost,
        param_grid=param_grid,
        cv=task_data.split_folds,
        scoring="accuracy",
        n_jobs=N_JOBS,
        verbose=VERBOSE
    )

    search.fit(X, y)
    best_params = search.best_params_
    best_score = search.best_score_

    print(f"Best parameters found: {best_params}")
    print(f"Best cross-validation accuracy: {best_score:.4f}")

    # Prepare augmented data (once, outside fold loop)
    aug_data_list = _prepare_all_augmentor_data(
        task_data, selected_extractors, label_mapping=task_data.label_mapping,
    )

    # Train a model for each fold using best parameters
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

        # Create model with best parameters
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

    return {
        'models': models,
        'best_params': best_params,
        'best_score': best_score,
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


def train_xgboost_classifier_aug(
    task_data: TaskData,
    feature_mask: Optional[List[int]] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    feature_group_mask: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Train XGBoost classifier with augmented data in training folds."""
    # Lazy imports for XGBoost with GPU support
    import gc
    from itertools import product

    import cupy as cp
    import xgboost as xgb
    from tqdm import tqdm

    # Verify this is a classification task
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

    # Map labels to integers for classification
    y_original = task_data.labels
    y = np.array([task_data.label_mapping[label] for label in y_original])

    # Get number of classes
    num_classes = len(np.unique(y))

    # Use global parameter grid
    param_grid = XGBOOST_PARAM_GRID

    # Create DMatrix for GPU
    print("\nCreating DMatrix for GPU training...")
    X_gpu = cp.array(X)
    y_gpu = cp.array(y)
    dtrain = xgb.DMatrix(X_gpu, label=y_gpu)

    # Perform manual grid search using XGBoost native cv
    print("\nStarting manual grid search with XGBoost native cv...")
    best_score = float('inf')
    best_params = None

    # Generate all parameter combinations
    param_combinations = list(product(
        param_grid['n_estimators'],
        param_grid['learning_rate'],
        param_grid['max_depth'],
        param_grid['subsample']
    ))

    total_combinations = len(param_combinations)
    print(f"Total parameter combinations to evaluate: {total_combinations}")

    # Wrap with tqdm for progress bar
    pbar = tqdm(param_combinations, desc="Grid Search", unit="combo")

    for n_est, lr, max_d, subsample in pbar:
        # Set up parameters
        params = {
            'device': 'cuda',
            'tree_method': 'hist',
            'max_depth': max_d,
            'learning_rate': lr,
            'subsample': subsample,
            'eval_metric': 'mlogloss' if num_classes > 2 else 'logloss',
            'objective': 'multi:softprob' if num_classes > 2 else 'binary:logistic',
            'num_class': num_classes if num_classes > 2 else None,
            'seed': RANDOM_SEED
        }
        # Remove None values
        params = {k: v for k, v in params.items() if v is not None}

        # Use XGBoost cv with predefined splits
        cv_results = xgb.cv(
            params,
            dtrain,
            num_boost_round=n_est,
            folds=task_data.split_folds,
            metrics=params['eval_metric'],
            # early_stopping_rounds=10,
            verbose_eval=False,
            seed=RANDOM_SEED
        )

        # Get best score (lowest log loss) and best iteration
        metric_name = f'test-{params["eval_metric"]}-mean'
        score = cv_results[metric_name].min()
        best_iteration = int(cv_results[metric_name].idxmin()) + 1

        if score < best_score:
            best_score = score
            best_params = {
                'n_estimators': best_iteration,
                'learning_rate': lr,
                'max_depth': max_d,
                'subsample': subsample
            }
            # Update progress bar with best score
            pbar.set_postfix({'best_score': f'{best_score:.4f}'})
            tqdm.write(f"New best score: {score:.4f} with params: {best_params}")

    pbar.close()

    print(f"\nBest parameters found: {best_params}")
    print(f"Best cross-validation score (log loss): {best_score:.4f}")

    # Prepare augmented data (once, outside fold loop)
    aug_data_list = _prepare_all_augmentor_data(
        task_data, selected_extractors, label_mapping=task_data.label_mapping,
    )

    # Train a model for each fold using best parameters
    print("\nTraining models for each fold with best parameters...")
    models: List[xgb.Booster] = []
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

        # Convert to CuPy arrays and create DMatrix
        X_train_gpu = cp.array(X_train)
        y_train_gpu = cp.array(y_train)
        X_test_gpu = cp.array(X_test)

        dtrain_fold = xgb.DMatrix(X_train_gpu, label=y_train_gpu)
        dtest_fold = xgb.DMatrix(X_test_gpu)

        # Set up final parameters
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
        # Remove None values
        final_params = {k: v for k, v in final_params.items() if v is not None}

        # Train model using best iteration count from CV
        model = xgb.train(
            final_params,
            dtrain_fold,
            num_boost_round=best_params['n_estimators']
        )
        models.append(model)

        # Predict on GPU
        y_pred_gpu = model.predict(dtest_fold)

        # Convert predictions to class labels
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

    # Clean up GPU memory
    del X_gpu, y_gpu, dtrain
    cp.get_default_memory_pool().free_all_blocks()
    gc.collect()

    return {
        'models': models,
        'best_params': best_params,
        'best_score': best_score,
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


def train_svm_classifier_aug(
    task_data: TaskData,
    feature_mask: Optional[List[int]] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    feature_group_mask: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Train SVM classifier with augmented data in training folds."""
    # Lazy imports for SVM
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    # Verify this is a classification task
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

    # Map labels to integers for classification
    y_original = task_data.labels
    y = np.array([task_data.label_mapping[label] for label in y_original])

    # Use global parameter grid
    param_grid = SVM_PARAM_GRID

    # Perform grid search
    print("\nStarting grid search for hyperparameters...")
    svm = SVC(random_state=RANDOM_SEED, max_iter=10000)

    search = GridSearchCV(
        estimator=svm,
        param_grid=param_grid,
        cv=task_data.split_folds,
        scoring="accuracy",
        n_jobs=N_JOBS,
        verbose=VERBOSE
    )

    search.fit(X, y)
    best_params = search.best_params_
    best_score = search.best_score_

    print(f"Best parameters found: {best_params}")
    print(f"Best cross-validation accuracy: {best_score:.4f}")

    # Prepare augmented data (once, outside fold loop)
    aug_data_list = _prepare_all_augmentor_data(
        task_data, selected_extractors, label_mapping=task_data.label_mapping,
    )

    # Train a model for each fold using best parameters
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

        # SVM requires feature scaling
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        scalers.append(scaler)

        # Create model with best parameters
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
        'best_score': best_score,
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


def train_mlp_classifier_aug(
    task_data: TaskData,
    feature_mask: Optional[List[int]] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    feature_group_mask: Optional[List[int]] = None,
    n_iter: int = 50,
) -> Dict[str, Any]:
    """Train MLP classifier with augmented data in training folds."""
    # Lazy imports for MLP
    from sklearn.neural_network import MLPClassifier

    # Verify this is a classification task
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

    # Map labels to integers for classification
    y_original = task_data.labels
    y = np.array([task_data.label_mapping[label] for label in y_original])

    # Get parameter distributions (lazy import of loguniform in base module)
    param_distributions = MLP_CLASSIFIER_PARAM_DISTRIBUTIONS

    # Perform randomized search
    print("\nStarting randomized search for hyperparameters...")
    print(f"Number of iterations: {n_iter}")

    mlp = MLPClassifier(random_state=RANDOM_SEED, max_iter=1000)

    search = RandomizedSearchCV(
        estimator=mlp,
        param_distributions=param_distributions,
        n_iter=n_iter,
        cv=task_data.split_folds,
        scoring="accuracy",
        n_jobs=N_JOBS,
        verbose=VERBOSE,
        random_state=RANDOM_SEED
    )

    search.fit(X, y)
    best_params = search.best_params_
    best_score = search.best_score_

    print(f"Best parameters found: {best_params}")
    print(f"Best cross-validation accuracy: {best_score:.4f}")

    # Prepare augmented data (once, outside fold loop)
    aug_data_list = _prepare_all_augmentor_data(
        task_data, selected_extractors, label_mapping=task_data.label_mapping,
    )

    # Train a model for each fold using best parameters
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

        # Create model with best parameters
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
        'best_score': best_score,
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


# ---------------------------------------------------------------------------
# Augment-aware regressor stubs (to be implemented)
# ---------------------------------------------------------------------------

def train_gradient_boosting_regressor_aug(
    task_data: TaskData,
    feature_mask: Optional[List[int]] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    feature_group_mask: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Train GradientBoostingRegressor with augmented data in training folds."""
    # Lazy import for GradientBoosting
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

    # Use global parameter grid
    param_grid = GRADIENT_BOOSTING_PARAM_GRID

    print("\nStarting grid search for GradientBoostingRegressor...")
    gbr = GradientBoostingRegressor(random_state=RANDOM_SEED)
    search = GridSearchCV(
        estimator=gbr,
        param_grid=param_grid,
        cv=task_data.split_folds,
        scoring="neg_mean_squared_error",
        n_jobs=N_JOBS,
        verbose=VERBOSE,
    )
    search.fit(X, y)

    best_params = search.best_params_
    best_neg_mse = search.best_score_
    best_rmse = float(np.sqrt(-best_neg_mse))

    print(f"Best parameters found: {best_params}")
    print(f"Best cross-validation RMSE: {best_rmse:.4f}")

    # Prepare augmented data (once, outside fold loop)
    aug_data_list = _prepare_all_augmentor_data(
        task_data, selected_extractors, label_mapping=None,
    )

    print("\nTraining GradientBoostingRegressor for each fold...")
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

        # Append augmented samples whose originals are in this fold's train set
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

    return {
        'models': models,
        'best_params': best_params,
        'best_cv_neg_mse': best_neg_mse,
        'best_cv_rmse': best_rmse,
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


def train_random_forest_regressor_aug(
    task_data: TaskData,
    feature_mask: Optional[List[int]] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    feature_group_mask: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Train RandomForestRegressor with augmented data in training folds."""
    # Lazy import for RandomForest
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

    # Use global parameter grid
    param_grid = RANDOM_FOREST_REGRESSOR_PARAM_GRID

    print("\nStarting grid search for RandomForestRegressor...")
    rf = RandomForestRegressor(random_state=RANDOM_SEED, n_jobs=N_JOBS)
    search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        cv=task_data.split_folds,
        scoring="neg_mean_squared_error",
        n_jobs=N_JOBS,
        verbose=VERBOSE,
    )
    search.fit(X, y)

    best_params = search.best_params_
    best_neg_mse = search.best_score_
    best_rmse = float(np.sqrt(-best_neg_mse))

    print(f"Best parameters found: {best_params}")
    print(f"Best cross-validation RMSE: {best_rmse:.4f}")

    # Prepare augmented data (once, outside fold loop)
    aug_data_list = _prepare_all_augmentor_data(
        task_data, selected_extractors, label_mapping=None,
    )

    print("\nTraining RandomForestRegressor for each fold...")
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

        # Append augmented samples whose originals are in this fold's train set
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
            n_jobs=N_JOBS,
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
        'best_cv_neg_mse': best_neg_mse,
        'best_cv_rmse': best_rmse,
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


def train_adaboost_regressor_aug(
    task_data: TaskData,
    feature_mask: Optional[List[int]] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    feature_group_mask: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Train AdaBoostRegressor with augmented data in training folds."""
    # Lazy imports for AdaBoost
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

    # Use global parameter grid
    param_grid = ADABOOST_REGRESSOR_PARAM_GRID

    print("\nStarting grid search for AdaBoostRegressor...")
    base_tree = DecisionTreeRegressor(random_state=RANDOM_SEED)
    adaboost = AdaBoostRegressor(
        estimator=base_tree,
        random_state=RANDOM_SEED,
    )

    search = GridSearchCV(
        estimator=adaboost,
        param_grid=param_grid,
        cv=task_data.split_folds,
        scoring="neg_mean_squared_error",
        n_jobs=N_JOBS,
        verbose=VERBOSE,
    )
    search.fit(X, y)

    best_params = search.best_params_
    best_neg_mse = search.best_score_
    best_rmse = float(np.sqrt(-best_neg_mse))

    print(f"Best parameters found: {best_params}")
    print(f"Best cross-validation RMSE: {best_rmse:.4f}")

    # Prepare augmented data (once, outside fold loop)
    aug_data_list = _prepare_all_augmentor_data(
        task_data, selected_extractors, label_mapping=None,
    )

    print("\nTraining AdaBoostRegressor for each fold...")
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

        # Append augmented samples whose originals are in this fold's train set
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

        # Create model with best parameters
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

    return {
        'models': models,
        'best_params': best_params,
        'best_cv_neg_mse': best_neg_mse,
        'best_cv_rmse': best_rmse,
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


def train_xgboost_regressor_aug(
    task_data: TaskData,
    feature_mask: Optional[List[int]] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    feature_group_mask: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Train XGBoost regressor with augmented data in training folds."""
    # Lazy imports for XGBoost with GPU support
    import gc
    from itertools import product

    import cupy as cp
    import xgboost as xgb
    from tqdm import tqdm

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

    # Use global parameter grid
    param_grid = XGBOOST_REGRESSOR_PARAM_GRID

    # Create DMatrix for GPU
    print("\nCreating DMatrix for GPU training...")
    X_gpu = cp.array(X)
    y_gpu = cp.array(y)
    dtrain = xgb.DMatrix(X_gpu, label=y_gpu)

    # Perform manual grid search using XGBoost native cv
    print("\nStarting manual grid search with XGBoost native cv...")
    best_score = float('inf')
    best_params = None

    # Generate all parameter combinations
    param_combinations = list(product(
        param_grid['n_estimators'],
        param_grid['learning_rate'],
        param_grid['max_depth'],
        param_grid['subsample']
    ))

    total_combinations = len(param_combinations)
    print(f"Total parameter combinations to evaluate: {total_combinations}")

    # Wrap with tqdm for progress bar
    pbar = tqdm(param_combinations, desc="Grid Search", unit="combo")

    for n_est, lr, max_d, subsample in pbar:
        # Set up parameters for regression
        params = {
            'device': 'cuda',
            'tree_method': 'hist',
            'max_depth': max_d,
            'learning_rate': lr,
            'subsample': subsample,
            'eval_metric': 'rmse',
            'objective': 'reg:squarederror',
            'seed': RANDOM_SEED
        }

        # Use XGBoost cv with predefined splits
        cv_results = xgb.cv(
            params,
            dtrain,
            num_boost_round=n_est,
            folds=task_data.split_folds,
            metrics='rmse',
            verbose_eval=False,
            seed=RANDOM_SEED
        )

        # Get best score (lowest RMSE) and best iteration
        metric_name = 'test-rmse-mean'
        score = cv_results[metric_name].min()
        best_iteration = int(cv_results[metric_name].idxmin()) + 1

        if score < best_score:
            best_score = score
            best_params = {
                'n_estimators': best_iteration,
                'learning_rate': lr,
                'max_depth': max_d,
                'subsample': subsample
            }
            pbar.set_postfix({'best_rmse': f'{best_score:.4f}'})
            tqdm.write(f"New best RMSE: {score:.4f} with params: {best_params}")

    pbar.close()

    print(f"\nBest parameters found: {best_params}")
    print(f"Best cross-validation RMSE: {best_score:.4f}")

    # Prepare augmented data (once, outside fold loop)
    aug_data_list = _prepare_all_augmentor_data(
        task_data, selected_extractors, label_mapping=None,
    )

    # Train a model for each fold using best parameters
    print("\nTraining models for each fold with best parameters...")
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

        # Append augmented samples whose originals are in this fold's train set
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

        # Set up final parameters for regression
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

        # Train model using best iteration count from CV
        model = xgb.train(
            final_params,
            dtrain_fold,
            num_boost_round=best_params['n_estimators']
        )
        models.append(model)

        # Predict on GPU and convert back to numpy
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

    # Clean up GPU memory
    del X_gpu, y_gpu, dtrain
    cp.get_default_memory_pool().free_all_blocks()
    gc.collect()

    return {
        'models': models,
        'best_params': best_params,
        'best_cv_rmse': best_score,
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


def train_svr_regressor_aug(
    task_data: TaskData,
    feature_mask: Optional[List[int]] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    feature_group_mask: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Train SVR regressor with augmented data in training folds."""
    # Lazy imports for SVR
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

    # Use global parameter grid
    param_grid = SVR_PARAM_GRID

    print("\nStarting grid search for SVR...")
    svr = SVR(max_iter=10000)
    search = GridSearchCV(
        estimator=svr,
        param_grid=param_grid,
        cv=task_data.split_folds,
        scoring="neg_mean_squared_error",
        n_jobs=N_JOBS,
        verbose=VERBOSE,
    )
    search.fit(X, y)

    best_params = search.best_params_
    best_neg_mse = search.best_score_
    best_rmse = float(np.sqrt(-best_neg_mse))

    print(f"Best parameters found: {best_params}")
    print(f"Best cross-validation RMSE: {best_rmse:.4f}")

    # Prepare augmented data (once, outside fold loop)
    aug_data_list = _prepare_all_augmentor_data(
        task_data, selected_extractors, label_mapping=None,
    )

    print("\nTraining SVR for each fold...")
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

        # Append augmented samples whose originals are in this fold's train set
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
        'best_cv_neg_mse': best_neg_mse,
        'best_cv_rmse': best_rmse,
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


def train_mlp_regressor_aug(
    task_data: TaskData,
    feature_mask: Optional[List[int]] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    feature_group_mask: Optional[List[int]] = None,
    n_iter: int = 50,
) -> Dict[str, Any]:
    """Train MLP regressor with augmented data in training folds."""
    # Lazy imports for MLP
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

    # Get parameter distributions (lazy import of loguniform in base module)
    param_distributions = MLP_REGRESSOR_PARAM_DISTRIBUTIONS

    print("\nStarting randomized search for MLP Regressor...")
    print(f"Number of iterations: {n_iter}")

    mlp = MLPRegressor(random_state=RANDOM_SEED, max_iter=1000)
    search = RandomizedSearchCV(
        estimator=mlp,
        param_distributions=param_distributions,
        n_iter=n_iter,
        cv=task_data.split_folds,
        scoring="neg_mean_squared_error",
        n_jobs=N_JOBS,
        verbose=VERBOSE,
        random_state=RANDOM_SEED,
    )
    search.fit(X, y)

    best_params = search.best_params_
    best_neg_mse = search.best_score_
    best_rmse = float(np.sqrt(-best_neg_mse))

    print(f"Best parameters found: {best_params}")
    print(f"Best cross-validation RMSE: {best_rmse:.4f}")

    # Prepare augmented data (once, outside fold loop)
    aug_data_list = _prepare_all_augmentor_data(
        task_data, selected_extractors, label_mapping=None,
    )

    print("\nTraining MLP Regressor for each fold...")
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

        # Append augmented samples whose originals are in this fold's train set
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
        'best_cv_neg_mse': best_neg_mse,
        'best_cv_rmse': best_rmse,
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
