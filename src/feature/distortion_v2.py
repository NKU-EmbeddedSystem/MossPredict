"""Distortion-based feature extraction for metal complexes.

This module provides skeleton classes for extracting CShM and RMSD features.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Final, List, Optional

import numpy as np

from .base import BaseFeatureExtractor

# Add feature_utils to path for custom molsimplify helpers.
feature_utils_path = Path(__file__).parent / "feature_utils"
sys.path.insert(0, str(feature_utils_path))

from custom_molsimplify_v2 import custom_molsimplify_v2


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


class CshmFeatureExtractorV2(BaseFeatureExtractor):
    """Extract continuous shape measures (CShM) for metal complex structures."""

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(CSHM_FEATURE_NAMES)

    def _extract_single(self, data_idx: int) -> np.ndarray:
        """Extract CShM features for a single compound."""
        struct_path = self.data_loader.struct_path[data_idx]
        fe_idx = self._get_fe_idx(data_idx)
        features = self._extract_distortion_features(struct_path, fe_idx)
        return np.asarray(features, dtype=float)

    def _get_fe_idx(self, data_idx: int) -> int:
        feature_entry = self.data_loader.feature[data_idx]
        fe_idx = feature_entry.get("fe_idx") if isinstance(feature_entry, dict) else None
        if fe_idx is None:
            raise ValueError("fe_idx missing from data loader features.")
        return int(fe_idx)

    def _extract_distortion_features(self, struct_path: Optional[str], fe_idx: int) -> List[float]:
        """Extract CShM features from a MOL structure file for a single Fe index."""
        cshm_values = [0.0] * len(CSHM_FEATURE_NAMES)
        if not struct_path:
            return cshm_values

        geo_info = custom_molsimplify_v2(struct_path, fe_idx)
        # if not isinstance(geo_info, dict):
        #     return cshm_values

        geometry_name = geo_info.get("geometry")
        if not geometry_name:
            return cshm_values

        geometry_key = str(geometry_name).strip().lower()
        feature_idx = GEOMETRY_TO_INDEX.get(geometry_key)
        if feature_idx is None:
            return cshm_values

        summary = geo_info.get("summary") or {}
        matched_summary = None
        if isinstance(summary, dict):
            for key, entry in summary.items():
                if str(key).strip().lower() == geometry_key:
                    matched_summary = entry
                    break

        if not isinstance(matched_summary, dict):
            return cshm_values

        cshm_val = (
            matched_summary.get("continuous_shape_measure")
            or matched_summary.get("cshm")
        )
        try:
            cshm_values[feature_idx] = float(cshm_val)
        except (TypeError, ValueError):
            print(f"Warning: could not convert CShM value '{cshm_val}' to float.")



        return cshm_values


class RmsdFeatureExtractorV2(BaseFeatureExtractor):
    """Extract RMSD-based distortion features for metal complex structures."""

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(RMSD_FEATURE_NAMES)

    def _extract_single(self, data_idx: int) -> np.ndarray:
        """Extract RMSD features for a single compound."""
        struct_path = self.data_loader.struct_path[data_idx]
        fe_idx = self._get_fe_idx(data_idx)
        features = self._extract_distortion_features(struct_path, fe_idx)
        return np.asarray(features, dtype=float)

    def _get_fe_idx(self, data_idx: int) -> int:
        feature_entry = self.data_loader.feature[data_idx]
        fe_idx = feature_entry.get("fe_idx") if isinstance(feature_entry, dict) else None
        if fe_idx is None:
            raise ValueError("fe_idx missing from data loader features.")
        return int(fe_idx)

    def _extract_distortion_features(self, struct_path: Optional[str], fe_idx: int) -> List[float]:
        """Extract RMSD values for a single Fe center via custom molsimplify."""
        rmsd_values = [0.0] * len(RMSD_FEATURE_NAMES)
        if not struct_path:
            return rmsd_values

        geo_info = custom_molsimplify_v2(struct_path, fe_idx)
        if not isinstance(geo_info, dict):
            return rmsd_values

        geometry_name = geo_info.get("geometry")
        if not geometry_name:
            return rmsd_values

        geometry_key = str(geometry_name).strip().lower()
        feature_idx = GEOMETRY_TO_INDEX.get(geometry_key)
        if feature_idx is None:
            return rmsd_values

        summary = geo_info.get("summary") or {}
        matched_summary = None
        if isinstance(summary, dict):
            for key, entry in summary.items():
                if str(key).strip().lower() == geometry_key:
                    matched_summary = entry
                    break

        if not isinstance(matched_summary, dict):
            return rmsd_values

        rmsd_val = matched_summary.get("rmsd")
        try:
            rmsd_values[feature_idx] = float(rmsd_val)
        except (TypeError, ValueError):
            pass

        return rmsd_values
