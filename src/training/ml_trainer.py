"""Training functions for ML models.

This module uses lazy imports for model-specific dependencies to reduce startup time.
Common dependencies (numpy, sklearn.metrics, sklearn.model_selection) are loaded at import time.
Model-specific dependencies (xgboost, cupy, specific sklearn estimators) are loaded on demand.
"""

import gc
import os
from typing import List, Dict, Any, Optional

import numpy as np
from scipy.stats import loguniform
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
from tqdm import tqdm

from src.task import TaskData
from src.training.utils.ml_helpers import _select_and_concatenate_features
from src.utils import get_seed


# ============================================================================
# Global Configuration
# ============================================================================

# Random seed for reproducibility
# Read from RANDOM_SEED environment variable, defaults to 42
RANDOM_SEED = get_seed()

DEFAULT_N_JOBS = 56


def _get_n_jobs_from_env(default: int = DEFAULT_N_JOBS) -> int:
    """Return the ML parallelism level from the N_JOBS environment variable."""
    raw_value = os.getenv("N_JOBS")
    if raw_value is None or raw_value.strip() == "":
        return default

    try:
        value = int(raw_value)
    except ValueError:
        print(f"Invalid N_JOBS={raw_value!r}; falling back to default {default}.")
        return default

    if value == 0 or value < -1:
        print(
            f"Invalid N_JOBS={raw_value!r}; expected a positive integer or -1. "
            f"Falling back to default {default}."
        )
        return default

    return value


# Number of parallel jobs for ML training/search.
# Read from N_JOBS environment variable, defaults to 56.
N_JOBS = _get_n_jobs_from_env()

# Verbosity level for training output
# 0: silent, 1: basic progress, 2: detailed progress, 3+: debug level
VERBOSE = 2


# ============================================================================
# Hyperparameter Search Grids for All Algorithms
# ============================================================================

# AdaBoost Classifier
ADABOOST_PARAM_GRID = {
    "estimator__max_depth": [7, 15, 17],
    "estimator__min_samples_split": [4, 16],
    "estimator__min_samples_leaf": [4, 16],
    "n_estimators": [100, 300, 500],
    "learning_rate": [0.1],
}

# AdaBoost Regressor (unified with classifier settings)
ADABOOST_REGRESSOR_PARAM_GRID = {
    "estimator__max_depth": [7, 15, 17],
    "estimator__min_samples_split": [4, 16],
    "estimator__min_samples_leaf": [4, 16],
    "n_estimators": [100, 300, 500],
    "learning_rate": [0.1],
}

# Random Forest Classifier
RANDOM_FOREST_PARAM_GRID = {
    "n_estimators": [300, 600],
    "max_depth": [20, 40],
    "min_samples_split": [2, 10],
    "min_samples_leaf": [1, 5],
    "max_features": ["sqrt"],
    "bootstrap": [True],
}


# XGBoost Classifier
XGBOOST_PARAM_GRID = {
    "n_estimators": [50, 200, 500, 800],
    "learning_rate": [0.01, 0.1],
    "max_depth": [3, 7, 11, 15],
    "subsample": [0.8, 1.0],
}

# XGBoost Regressor (unified with classifier settings)
XGBOOST_REGRESSOR_PARAM_GRID = {
    "n_estimators": [50, 200, 500, 800],
    "learning_rate": [0.01, 0.1],
    "max_depth": [3, 7, 11, 15],
    "subsample": [0.8, 1.0],
}

# SVM Classifier
SVM_PARAM_GRID = {
    "C": [0.1, 10, 100],
    "kernel": ["linear", "rbf", "poly"],
    "gamma": ["scale", 0.001, 0.1],
    "degree": [2, 4],
}

# MLP Classifier (RandomizedSearchCV distributions)
MLP_CLASSIFIER_PARAM_DISTRIBUTIONS = {
    'hidden_layer_sizes': [
        (64,), (256,), (1024,),
        (512, 256), (128, 64),
        (1024, 512), (400, 200),
        (512, 256, 128), (128, 64, 32),
        (1024, 512, 256),
        (512, 256, 128, 64),
        (400, 200, 100, 50),
    ],
    'activation': ['relu', 'tanh'],
    'alpha': loguniform(1e-6, 1e0),
    'learning_rate_init': loguniform(1e-5, 5e-1),
}

# MLP Regressor (RandomizedSearchCV distributions)
MLP_REGRESSOR_PARAM_DISTRIBUTIONS = {
    'hidden_layer_sizes': [
        (64,), (256,), (512,),
        (256, 128), (512, 256), (128, 64),
        (512, 256, 128), (256, 128, 64),
        (512, 256, 128, 64),
    ],
    'activation': ['relu', 'tanh'],
    'alpha': loguniform(1e-6, 1e0),
    'learning_rate_init': loguniform(1e-5, 1e-1),
}

# Gradient Boosting Regressor
GRADIENT_BOOSTING_PARAM_GRID = {
    "n_estimators": [100, 300],
    "learning_rate": [0.05, 0.2],
    "max_depth": [2, 4],
    "min_samples_split": [2, 6],
    "min_samples_leaf": [1, 4],
    "subsample": [0.7, 1.0],
}

# Random Forest Regressor
RANDOM_FOREST_REGRESSOR_PARAM_GRID = {
    "n_estimators": [100, 300, 500],
    "max_depth": [10, 20, 40, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2", None],
}

# SVR (Support Vector Regression)
SVR_PARAM_GRID = {
    "C": [0.1, 1, 10, 100],
    "kernel": ["linear", "rbf", "poly"],
    "gamma": ["scale", "auto", 0.001, 0.01, 0.1],
    "epsilon": [0.01, 0.1, 0.2],
    "degree": [2, 3, 4],  # Only used for poly kernel
}


# ============================================================================
# Trainer Functions
# ============================================================================

def train_adaboost_classifier(
    task_data: TaskData,
    feature_mask: Optional[List[int]] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    feature_group_mask: Optional[List[int]] = None,
) -> Dict[str, Any]:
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

    # Perform grid search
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

    # Step 7: Train a model for each fold using best parameters
    print("\nTraining models for each fold...")
    models: List[AdaBoostClassifier] = []
    fold_accuracies: List[float] = []
    fold_f1_scores: List[float] = []
    fold_precisions: List[float] = []
    fold_recalls: List[float] = []
    fold_idx_list, _ = task_data.get_split_index()
    for fold_idx, (train_idx, test_idx) in enumerate(fold_idx_list, start=1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Create model with best parameters
        base_tree = DecisionTreeClassifier(
            random_state=RANDOM_SEED,
            max_depth=best_params["estimator__max_depth"],
            min_samples_split=best_params["estimator__min_samples_split"],
            min_samples_leaf=best_params["estimator__min_samples_leaf"],
            # class_weight="balanced"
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
        # Macro average handles multi-class by averaging per-class metrics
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


def train_adaboost_regressor(
    task_data: TaskData,
    feature_mask: Optional[List[int]] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    feature_group_mask: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Train AdaBoostRegressor models with optional feature masking."""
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


def train_random_forest_classifier(
    task_data: TaskData,
    feature_mask: Optional[List[int]] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    feature_group_mask: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Train RandomForestClassifier models with optional feature masking."""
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

    # Perform grid search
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

    # Train a model for each fold using best parameters
    print("\nTraining models for each fold...")
    models: List[RandomForestClassifier] = []
    fold_accuracies: List[float] = []
    fold_f1_scores: List[float] = []
    fold_precisions: List[float] = []
    fold_recalls: List[float] = []

    fold_idx_list, _ = task_data.get_split_index()
    for fold_idx, (train_idx, test_idx) in enumerate(fold_idx_list, start=1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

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


def train_xgboost_classifier(
    task_data: TaskData,
    feature_mask: Optional[List[int]] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    feature_group_mask: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Train XGBoost classifier models with optional feature masking using native XGBoost API."""
    # Lazy imports for XGBoost with GPU support
    import cupy as cp
    import xgboost as xgb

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
    from itertools import product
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
        best_iteration = int(cv_results[metric_name].idxmin()) + 1  # +1 because index is 0-based

        if score < best_score:
            best_score = score
            best_params = {
                'n_estimators': best_iteration,  # Use CV's best iteration count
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
            # Multi-class: softprob returns probability matrix, take argmax
            y_pred_probs = cp.asnumpy(y_pred_gpu)
            y_pred = np.argmax(y_pred_probs, axis=1).astype(int)
        else:
            # Binary: returns probabilities, apply threshold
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


def train_xgboost_regressor(
    task_data: TaskData,
    feature_mask: Optional[List[int]] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    feature_group_mask: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Train XGBoost regressor models with optional feature masking using native XGBoost API with GPU."""
    # Lazy imports for XGBoost with GPU support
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
    from itertools import product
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
        best_iteration = int(cv_results[metric_name].idxmin()) + 1  # +1 because index is 0-based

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


def train_svm_classifier(
    task_data: TaskData,
    feature_mask: Optional[List[int]] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    feature_group_mask: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Train SVM classifier models with optional feature masking."""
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

    # Train a model for each fold using best parameters
    print("\nTraining models for each fold...")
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


def train_mlp_classifier(
    task_data: TaskData,
    feature_mask: Optional[List[int]] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    feature_group_mask: Optional[List[int]] = None,
    n_iter: int = 50,
) -> Dict[str, Any]:
    """Train MLP classifier models with optional feature masking using RandomizedSearchCV.

    Args:
        task_data: TaskData object containing features and labels
        feature_mask: Optional binary mask to select feature extractors
        feature_groups: Optional feature group definitions
        feature_group_mask: Optional binary mask to select feature groups
        n_iter: Number of parameter settings sampled in RandomizedSearchCV (default: 50)

    Returns:
        Dictionary containing trained models, best parameters, and evaluation metrics
    """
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

    # Get parameter distributions (lazy import of loguniform)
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

    # Train a model for each fold using best parameters
    print("\nTraining models for each fold...")
    models: List[MLPClassifier] = []
    fold_accuracies: List[float] = []
    fold_f1_scores: List[float] = []
    fold_precisions: List[float] = []
    fold_recalls: List[float] = []

    fold_idx_list, _ = task_data.get_split_index()

    for fold_idx, (train_idx, test_idx) in enumerate(fold_idx_list, start=1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Create model with best parameters
        model = MLPClassifier(
            random_state=RANDOM_SEED,
            max_iter=1000,  # Keep consistent with GridSearchCV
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


def train_gradient_boosting_regressor(
    task_data: TaskData,
    feature_mask: Optional[List[int]] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    feature_group_mask: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Train GradientBoostingRegressor models with optional feature masking."""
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


def train_random_forest_regressor(
    task_data: TaskData,
    feature_mask: Optional[List[int]] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    feature_group_mask: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Train RandomForestRegressor models with optional feature masking."""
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


def train_svr_regressor(
    task_data: TaskData,
    feature_mask: Optional[List[int]] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    feature_group_mask: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Train SVR (Support Vector Regression) models with optional feature masking."""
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


def train_mlp_regressor(
    task_data: TaskData,
    feature_mask: Optional[List[int]] = None,
    feature_groups: Optional[Dict[str, List[str]]] = None,
    feature_group_mask: Optional[List[int]] = None,
    n_iter: int = 50,
) -> Dict[str, Any]:
    """Train MLP regressor models with optional feature masking using RandomizedSearchCV.

    Args:
        task_data: TaskData object containing features and labels
        feature_mask: Optional binary mask to select feature extractors
        feature_groups: Optional feature group definitions
        feature_group_mask: Optional binary mask to select feature groups
        n_iter: Number of parameter settings sampled in RandomizedSearchCV (default: 50)

    Returns:
        Dictionary containing trained models, best parameters, and evaluation metrics
    """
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

    # Get parameter distributions (lazy import of loguniform)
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
