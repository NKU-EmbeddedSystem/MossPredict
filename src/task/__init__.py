"""Task definition module for MB-ML project.

This module provides task configuration and data organization
for machine learning tasks on Mössbauer spectroscopy properties.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Type, TYPE_CHECKING

import yaml

if TYPE_CHECKING:
    from src.data.base import BaseDataLoader
    from src.feature.base import BaseFeatureExtractor

from .target_type import TargetType
from .task_data import TaskData

__all__ = ['TargetType', 'TaskData']
