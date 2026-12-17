"""Feature extraction utilities for coordination environments around Fe centers."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from rdkit import Chem

from .base import BaseFeatureExtractor
from .feature_utils.get_coordination_info_v2 import get_coordination_info_v2


class CoordinationNumberFeatureExtractor(BaseFeatureExtractor):
    """Extract sigma, pi, and total coordination numbers for each Fe center."""

    FEATURE_NAMES = ["sigma_cn", "pi_cn", "total_cn"]

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(self.FEATURE_NAMES)

    def _extract_single(self, data_idx: int) -> np.ndarray:
        struct_path = self.data_loader.struct_path[data_idx]
        fe_idx = self._get_fe_idx(data_idx)
        features = self._extract_coordination_features(struct_path, fe_idx)
        return np.asarray(features, dtype=float)

    def _get_fe_idx(self, data_idx: int) -> int:
        feature_entry = self.data_loader.feature[data_idx]
        fe_idx = feature_entry.get("fe_idx") if isinstance(feature_entry, dict) else None
        if fe_idx is None:
            raise ValueError("fe_idx missing from data loader features.")
        return int(fe_idx)

    def _extract_coordination_features(
        self,
        struct_path: Optional[str],
        fe_idx: int,
    ) -> List[float]:
        """Return sigma, pi, and total coordination numbers for a given Fe index."""
        default = [0.0, 0.0, 0.0]
        if not struct_path:
            return default

        try:
            coordination_records = get_coordination_info_v2(struct_path)
        except Exception as exc:  # pragma: no cover - defensive logging
            print(f"Warning: failed to evaluate coordination info for {struct_path}: {exc}")
            return default

        target_record = next(
            (
                record
                for record in (coordination_records or [])
                if int(record.get("fe_index", -1)) == fe_idx
            ),
            None,
        )

        if not target_record:
            return default

        def to_float(value: object) -> float:
            try:
                return float(value)
            except (TypeError, ValueError):
                return 0.0

        sigma_cn = to_float(target_record.get("sigma_CN"))
        pi_cn = to_float(target_record.get("effective_pi_CN"))
        total_cn = to_float(target_record.get("effective_total_CN"))

        return [sigma_cn, pi_cn, total_cn]


def _normalize_symbol(symbol: Optional[str]) -> str:
    if symbol is None:
        return ""
    trimmed = symbol.strip()
    if not trimmed:
        return ""
    if len(trimmed) == 1:
        return trimmed.upper()
    return trimmed[0].upper() + trimmed[1:].lower()

ORIGINAL_ELEMENTS: List[str] = [
    "N",
    "C",
    "O",
    "P",
    "S",
    "Cl",
    "Fe",
    "Br",
    "H",
    "F",
    "Si",
    "Te",
    "Se",
    "I",
    "Zn",
    "W",
    "Al",
    "Ti",
    "V",
    "Nb",
    "Cr",
    "Sn",
    "Li",
    "Mo",
    "As",
    "B",
    "K",
    "Ni",
    "Ge",
    "Na",
    "In",
    "Ga",
    "Co",
]
METAL_ELEMENTS = {
    "Fe",
    "Zn",
    "W",
    "Al",
    "Ti",
    "V",
    "Nb",
    "Cr",
    "Sn",
    "Li",
    "Mo",
    "K",
    "Ni",
    "Ge",
    "Na",
    "In",
    "Ga",
    "Co",
}
HALOGEN_ELEMENTS = {"Cl", "Br", "F", "I"}
INDIVIDUAL_ELEMENTS: List[str] = [
    element
    for element in ORIGINAL_ELEMENTS
    if element not in METAL_ELEMENTS and element not in HALOGEN_ELEMENTS
]


class CoordinationAtomFeatureExtractor(BaseFeatureExtractor):
    """Extract per-element coordination counts around Fe centers."""

    FEATURE_NAMES = [
        *(f"coord_{element.lower()}" for element in INDIVIDUAL_ELEMENTS),
        "coord_metal",
        "coord_halogen",
    ]

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(list(self.FEATURE_NAMES))

    def _extract_single(self, data_idx: int) -> np.ndarray:
        struct_path = self.data_loader.struct_path[data_idx]
        fe_idx = self._get_fe_idx(data_idx)
        features = self._extract_atom_features(struct_path, fe_idx)
        return np.asarray(features, dtype=float)

    def _get_fe_idx(self, data_idx: int) -> int:
        feature_entry = self.data_loader.feature[data_idx]
        fe_idx = feature_entry.get("fe_idx") if isinstance(feature_entry, dict) else None
        if fe_idx is None:
            raise ValueError("fe_idx missing from data loader features.")
        return int(fe_idx)

    def _extract_atom_features(
        self,
        struct_path: Optional[str],
        fe_idx: int,
    ) -> List[float]:
        default = [0.0] * len(self.FEATURE_NAMES)
        if not struct_path:
            return default

        try:
            coordination_records = get_coordination_info_v2(struct_path)
        except Exception as exc:  # pragma: no cover - defensive logging
            print(f"Warning: failed to evaluate coordination info for {struct_path}: {exc}")
            return default

        target_record = next(
            (
                record
                for record in (coordination_records or [])
                if int(record.get("fe_index", -1)) == fe_idx
            ),
            None,
        )

        if not target_record:
            return default

        element_counts: Dict[str, int] = {element: 0 for element in INDIVIDUAL_ELEMENTS}
        metal_count = 0
        halogen_count = 0

        for entry in target_record.get("sigma_neighbors", []) or []:
            element = _normalize_symbol(entry.get("element"))
            if element in element_counts:
                element_counts[element] += 1
            elif element in METAL_ELEMENTS:
                metal_count += 1
            elif element in HALOGEN_ELEMENTS:
                halogen_count += 1

        pi_atoms = []
        for entry in target_record.get("pi_ligands", []) or []:
            pi_atoms.extend(entry.get("atoms", []) or [])

        if pi_atoms:
            mol = Chem.MolFromMolFile(struct_path, removeHs=False, sanitize=False)
            if mol is None:
                print(f"Warning: failed to parse MOL file for pi atoms: {struct_path}")
            else:
                for atom_idx in pi_atoms:
                    try:
                        rd_idx = int(atom_idx) - 1
                        symbol = mol.GetAtomWithIdx(rd_idx).GetSymbol()
                        normalized = _normalize_symbol(symbol)
                        if normalized in element_counts:
                            element_counts[normalized] += 1
                        elif normalized in METAL_ELEMENTS:
                            metal_count += 1
                        elif normalized in HALOGEN_ELEMENTS:
                            halogen_count += 1
                    except (IndexError, ValueError):
                        continue

        features = [float(element_counts[element]) for element in INDIVIDUAL_ELEMENTS]
        features.extend([float(metal_count), float(halogen_count)])
        return features

