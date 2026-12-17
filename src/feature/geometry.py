"""Geometry-based feature extraction for molecular structures."""

from __future__ import annotations

import itertools
from pathlib import Path
from statistics import StatisticsError, mean, pstdev, stdev as std
from typing import Any, Dict, Final, List

import numpy as np
from molSimplify.Classes.mol3D import mol3D

from .base import BaseFeatureExtractor


GEOMETRY_FEATURE_NAMES: Final[List[str]] = [
    "CN",
    "r_mean",
    "r_std",
    "r_min",
    "r_max",
    "CN_O",
    "CN_N",
    "CN_S",
    "CN_P",
    "CN_halide",
    "CN_C",
    "theta_mean",
    "theta_std",
    "theta_min",
    "theta_max",
    "rmsd_Oh",
    "rmsd_Td",
    "rmsd_SP",
    "rmsd_TBP",
    "rmsd_SQP",
    "cshm_Oh",
]


class GeometryFeatureExtractor(BaseFeatureExtractor):
    """Extract first-shell coordination geometry features from molecular structures.

    This extractor computes geometric features including:
    - Coordination number and bond lengths
    - Element-specific coordination counts (O, N, S, P, halides, C)
    - Bond angles between coordinating atoms
    - RMSD to ideal geometries (octahedral, tetrahedral, etc.)
    - Continuous shape measures (CShM)
    """

    def __init__(self, data_loader):
        """Initialize geometry feature extractor.

        Args:
            data_loader: An instance of BaseDataLoader containing the data
                        with structure file paths
        """
        super().__init__(data_loader)
        self._set_feature_names(GEOMETRY_FEATURE_NAMES)

    def _extract_single(self, data_idx: int) -> np.ndarray:
        """Extract geometry features for a single compound.

        Args:
            data_idx: The index of the data sample in the data_loader

        Returns:
            Numpy array of 21 geometry features

        Raises:
            ValueError: If no metal center or bond lengths found
        """
        struct_path = self.data_loader.struct_path[data_idx]

        return np.array(self._extract_geometry_features(struct_path))
    

    def _extract_geometry_features(self, xyz_path: str) -> List[float]:
        """Extract first-shell coordination features from an XYZ file.

        Args:
            xyz_path: Path to XYZ structure file

        Returns:
            List of 21 geometry feature values
        """
        mol = mol3D()
        mol.readfromxyz(xyz_path)

        metal_indices = mol.findMetal()
        if not metal_indices:
            raise ValueError(f"No metal center found in '{xyz_path}'.")
        metal_idx = metal_indices[0]

        mol.get_num_coord_metal()
        catoms = mol.catoms
        CN = mol.num_coord_metal

        geometry_info: Dict[str, object]
        try:
            geometry_info = mol.get_geometry_type_distance(cshm=True, flag_catoms=True)
        except Exception:
            geometry_info = {}

        catoms = geometry_info.get("catoms", catoms) or []
        catoms = list(catoms)

        # Calculate bond angles
        angles: List[float] = []
        for i, j in itertools.combinations(catoms, 2):
            try:
                angles.append(float(mol.getAngle(int(i), metal_idx, int(j))))
            except Exception:
                continue

        if angles:
            theta_mean = mean(angles)
            try:
                theta_std = pstdev(angles)
            except StatisticsError:
                theta_std = 0.0
            theta_min = min(angles)
            theta_max = max(angles)
        else:
            theta_mean = theta_std = theta_min = theta_max = 0.0

        # Extract geometry metrics
        summary = geometry_info.get("summary", {}) if isinstance(geometry_info, dict) else {}

        # Helper function to safely extract metric values
        def get_metric(geometry: str, metric: str) -> float:
            if not isinstance(summary, dict):
                return 0.0
            geometry_entry = summary.get(geometry, {})
            if not isinstance(geometry_entry, dict):
                return 0.0
            raw_value = geometry_entry.get(metric, 0.0)
            try:
                return float(raw_value)
            except (TypeError, ValueError):
                return 0.0

        rmsd_Oh = get_metric("octahedral", "rmsd")
        rmsd_Td = get_metric("tetrahedral", "rmsd")
        rmsd_SP = get_metric("square_planar", "rmsd")
        rmsd_TBP = get_metric("trigonal_bipyramidal", "rmsd")
        rmsd_SQP = get_metric("square_pyramidal", "rmsd")
        cshm_Oh = get_metric("octahedral", "cshm")

        # Calculate bond length statistics
        bond_length_info = mol.getMLBondLengths()
        bond_lengths = bond_length_info.get(metal_idx, {}).get("M-L bond lengths", [])
        if not bond_lengths:
            raise ValueError(f"No metal-ligand bond lengths available for '{xyz_path}'.")

        try:
            r_std = std(bond_lengths)
        except StatisticsError:
            r_std = 0.0
        r_mean = mean(bond_lengths)
        r_min = min(bond_lengths)
        r_max = max(bond_lengths)

        # Count coordination by element type
        symbols = [mol.getAtom(atom_idx).symbol() for atom_idx in catoms]
        CN_O = sum(symbol == "O" for symbol in symbols)
        CN_N = sum(symbol == "N" for symbol in symbols)
        CN_S = sum(symbol == "S" for symbol in symbols)
        CN_P = sum(symbol == "P" for symbol in symbols)
        CN_halide = sum(symbol in {"F", "Cl", "Br", "I"} for symbol in symbols)
        CN_C = sum(symbol == "C" for symbol in symbols)

        return [
            float(CN),
            float(r_mean),
            float(r_std),
            float(r_min),
            float(r_max),
            float(CN_O),
            float(CN_N),
            float(CN_S),
            float(CN_P),
            float(CN_halide),
            float(CN_C),
            float(theta_mean),
            float(theta_std),
            float(theta_min),
            float(theta_max),
            float(rmsd_Oh),
            float(rmsd_Td),
            float(rmsd_SP),
            float(rmsd_TBP),
            float(rmsd_SQP),
            float(cshm_Oh),
        ]


