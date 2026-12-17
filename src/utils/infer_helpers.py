"""Parse inference options and load saved model settings and feature masks."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from src.task.target_type import TargetType


def build_infer_arg_parser() -> argparse.ArgumentParser:
    """Create CLI parser for inference arguments."""
    parser = argparse.ArgumentParser(
        description="Run MB-AI inference with pre-determined hyperparameters from a result JSON.",
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to the experiment YAML configuration file (controls data loading and feature extraction).",
    )
    parser.add_argument(
        "--result",
        required=True,
        help="Path to the result JSON file (provides feature selection mask and best hyperparameters).",
    )
    parser.add_argument(
        "--model-type",
        default=None,
        choices=[
            'rf',
            'adaboost',
            'xgboost',
            'svm',
            'mlp',
            'gb',
            'gradient_boosting',
            'svr',
        ],
        help=(
            "ML model type. "
            "Classification: rf, adaboost, xgboost, svm, mlp. "
            "Regression: gb/gradient_boosting, rf, adaboost, xgboost, svr, mlp. "
            "If not provided, reads from result JSON server_info.model_type."
        ),
    )
    parser.add_argument(
        "--name",
        default=None,
        help="Experiment name for saving results. Defaults to result JSON experiment_name + '_infer'.",
    )
    parser.add_argument(
        "--no-shap",
        action="store_true",
        default=False,
        help="Skip SHAP analysis (faster inference, no SHAP output).",
    )
    parser.add_argument(
        "--no-importance",
        action="store_true",
        default=False,
        help="Skip native feature importance analysis.",
    )
    return parser


def load_result_json(result_path: Path) -> Dict[str, Any]:
    """Load and validate the result JSON file.

    Validates that the JSON contains the required field:
    - best_params: hyperparameters for model construction

    Feature masks are optional. When absent, all configured features are used.
    Direct training results may provide feature_mask or feature_group_mask;
    a config-level feature_group_mask remains the fallback.
    """
    with open(result_path, 'r') as f:
        result = json.load(f)

    if 'best_params' not in result:
        raise ValueError("Result JSON missing required field: 'best_params'")

    return result


def get_feature_group_mask_from_result(
    result: Dict[str, Any],
    feature_groups: Dict[str, List[str]],
) -> Optional[List[int]]:
    """Read an optional explicit group mask from a training result."""
    mask = result.get("feature_group_mask")
    if mask is None:
        mask = result.get("config", {}).get("feature_group_mask")
    if mask is None:
        return None
    if not isinstance(mask, list) or len(mask) != len(feature_groups):
        raise ValueError("feature_group_mask must match the configured feature groups")
    if any(value not in (0, 1) for value in mask) or not any(mask):
        raise ValueError("feature_group_mask must be a nonempty binary mask")
    return mask


def get_model_type(args, result: Dict[str, Any], target_type: "TargetType") -> str:
    """Determine model type from CLI args, result JSON, or defaults.

    Priority:
    1. CLI --model-type argument
    2. Result JSON server_info.model_type
    3. Default based on task type (rf for classification, gb for regression)
    """
    if args.model_type:
        return args.model_type

    server_info = result.get('server_info', {})
    if 'model_type' in server_info:
        return server_info['model_type']

    from src.task.target_type import TargetType

    if target_type in (TargetType.OS, TargetType.SP, TargetType.SPFE):
        return 'rf'
    else:
        return 'gb'
