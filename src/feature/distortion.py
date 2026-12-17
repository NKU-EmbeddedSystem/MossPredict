"""Distortion-based feature extraction for metal complexes.

This module provides skeleton classes for extracting CShM and RMSD features.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Final, List

import numpy as np

from .base import BaseFeatureExtractor

# Add feature_utils to path for custom molsimplify helpers.
feature_utils_path = Path(__file__).parent / "feature_utils"
sys.path.insert(0, str(feature_utils_path))

from custom_molsimplify import custom_molsimplify


ALL_GEOMETRIES: Final[List[str]] = [
    "linear",
    "bent",
    "trigonal planar",
    "t shape",
    "trigonal pyramidal",
    "tetrahedral",
    "square planar",
    "seesaw",
    "trigonal bipyramidal",
    "square pyramidal",
    "pentagonal planar",
    "octahedral",
    "pentagonal pyramidal",
    "trigonal prismatic",
    "pentagonal bipyramidal",
    "square antiprismatic",
    "tricapped trigonal prismatic",
]

CSHM_FEATURE_NAMES: Final[List[str]] = [
    f"cshm_{geometry.replace(' ', '_')}" for geometry in ALL_GEOMETRIES
]

RMSD_FEATURE_NAMES: Final[List[str]] = [
    f"rmsd_{geometry.replace(' ', '_')}" for geometry in ALL_GEOMETRIES
]

GEOMETRY_TO_INDEX: Final[Dict[str, int]] = {
    geometry: idx for idx, geometry in enumerate(ALL_GEOMETRIES)
}


class CshmFeatureExtractor(BaseFeatureExtractor):
    """Extract continuous shape measures (CShM) for metal complex structures."""

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(CSHM_FEATURE_NAMES)

    def _extract_single(self, data_idx: int) -> np.ndarray:
        """Extract CShM features for a single compound."""
        struct_path = self.data_loader.struct_path[data_idx]
        features = self._extract_distortion_features(struct_path)
        return np.asarray(features, dtype=float)

    def _extract_distortion_features(self, struct_path: str) -> List[float]:
        """Extract CShM features from an XYZ structure file."""
        geometry_values: Dict[int, List[float]] = {idx: [] for idx in range(len(CSHM_FEATURE_NAMES))}
        geo_info = custom_molsimplify(struct_path)

        for geometry_info in geo_info:
            geometry_name = geometry_info.get("geometry")
            if not geometry_name:
                continue

            geometry_key = str(geometry_name).strip().lower()
            feature_idx = GEOMETRY_TO_INDEX.get(geometry_key)
            if feature_idx is None:
                continue

            summary = geometry_info.get("summary") or {}
            matched_summary = None
            if isinstance(summary, dict):
                for key, entry in summary.items():
                    if str(key).strip().lower() == geometry_key:
                        matched_summary = entry
                        break

            if not isinstance(matched_summary, dict):
                continue

            cshm_val = (
                matched_summary.get("continuous_shape_measure")
                or matched_summary.get("cshm")
            )
            try:
                cshm_float = float(cshm_val)
            except (TypeError, ValueError):
                continue

            geometry_values[feature_idx].append(cshm_float)


        cshm_values = [0.0] * len(CSHM_FEATURE_NAMES)
        for idx, values in geometry_values.items():
            if not values:
                continue
            if len(values) == 1:
                cshm_values[idx] = values[0]
            else:
                cshm_values[idx] = float(sum(values)) / len(values)

        return cshm_values


class RmsdFeatureExtractor(BaseFeatureExtractor):
    """Extract RMSD-based distortion features for metal complex structures."""

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(RMSD_FEATURE_NAMES)

    def _extract_single(self, data_idx: int) -> np.ndarray:
        """Extract RMSD features for a single compound."""
        struct_path = self.data_loader.struct_path[data_idx]
        features = self._extract_distortion_features(struct_path)
        return np.asarray(features, dtype=float)

    def _extract_distortion_features(self, struct_path: str) -> List[float]:
        """Extract RMSD values for each geometry detected via custom molsimplify."""
        geometry_values: Dict[int, List[float]] = {idx: [] for idx in range(len(RMSD_FEATURE_NAMES))}
        geo_info = custom_molsimplify(struct_path)

        if type(geo_info) is not list:
            return [0.0] * len(RMSD_FEATURE_NAMES)

        for geometry_info in geo_info:
            geometry_name = geometry_info.get("geometry")
            if not geometry_name:
                continue

            geometry_key = str(geometry_name).strip().lower()
            feature_idx = GEOMETRY_TO_INDEX.get(geometry_key)
            if feature_idx is None:
                continue

            summary = geometry_info.get("summary") or {}
            matched_summary = None
            if isinstance(summary, dict):
                for key, entry in summary.items():
                    if str(key).strip().lower() == geometry_key:
                        matched_summary = entry
                        break

            if not isinstance(matched_summary, dict):
                continue

            rmsd_val = matched_summary.get("rmsd")
            try:
                rmsd_float = float(rmsd_val)
            except (TypeError, ValueError):
                continue

            geometry_values[feature_idx].append(rmsd_float)

        rmsd_values = [0.0] * len(RMSD_FEATURE_NAMES)
        for idx, values in geometry_values.items():
            if not values:
                continue
            if len(values) == 1:
                rmsd_values[idx] = values[0]
            else:
                rmsd_values[idx] = float(sum(values)) / len(values)

        return rmsd_values
