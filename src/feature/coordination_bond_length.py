"""Bond-length statistics derived from coordination analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem

from .base import BaseFeatureExtractor
from .feature_utils.get_coordination_info_v2 import get_coordination_info_v2

PROJECT_ROOT = Path(__file__).resolve().parents[2]
R1_JSON_PATH = (
    PROJECT_ROOT
    / "dataset/mb-dataset/feature_ref_data/pyykko_r1_2009.json"
)

try:
    with R1_JSON_PATH.open() as fh:
        R1_LOOKUP: Dict[str, float] = json.load(fh)
except FileNotFoundError:
    R1_LOOKUP = {}


def _get_fe_idx_from_loader(data_loader, data_idx: int) -> int:
    feature_entry = data_loader.feature[data_idx]
    fe_idx = feature_entry.get("fe_idx") if isinstance(feature_entry, dict) else None
    if fe_idx is None:
        raise ValueError("fe_idx missing from data loader features.")
    return int(fe_idx)


def _fetch_coordination_record(
    struct_path: Optional[str],
    fe_idx: int,
) -> Optional[Dict[str, object]]:
    if not struct_path:
        return None

    try:
        coordination_records = get_coordination_info_v2(struct_path)
    except Exception as exc:  # pragma: no cover - defensive logging
        print(f"Warning: failed to evaluate coordination info for {struct_path}: {exc}")
        return None

    return next(
        (
            record
            for record in (coordination_records or [])
            if int(record.get("fe_index", -1)) == fe_idx
        ),
        None,
    )


def _collect_distances(record: Dict[str, object]) -> List[float]:
    distances: List[float] = []

    for entry in record.get("sigma_neighbors", []) or []:
        value = _to_optional_float(entry.get("distance_A"))
        if value is not None:
            distances.append(value)

    for entry in record.get("pi_ligands", []) or []:
        value = _to_optional_float(entry.get("distance_A"))
        if value is not None:
            distances.append(value)

    return distances


def _to_optional_float(value: object) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _zero_vector(size: int) -> List[float]:
    return [0.0] * size


def _mean_fe_bond_length(element: Optional[str]) -> Optional[float]:
    if not element:
        return None

    fe_radius = R1_LOOKUP.get("Fe")
    other_radius = R1_LOOKUP.get(str(element))
    if fe_radius is None or other_radius is None:
        return None
    return (fe_radius + other_radius) / 100.0


class CoordinationBondLengthStatsFeatureExtractor(BaseFeatureExtractor):
    """Compute aggregate statistics over all coordination bond lengths for a Fe center."""

    FEATURE_NAMES = [
        "coord_bond_min_distance",
        "coord_bond_max_distance",
        "coord_bond_mean_distance",
        "coord_bond_std_distance",
        "coord_bond_count",
    ]

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(list(self.FEATURE_NAMES))

    def _extract_single(self, data_idx: int) -> np.ndarray:
        struct_path = self.data_loader.struct_path[data_idx]
        fe_idx = _get_fe_idx_from_loader(self.data_loader, data_idx)
        stats = self._compute_bond_length_stats(struct_path, fe_idx)
        return np.asarray(stats, dtype=float)

    def _compute_bond_length_stats(
        self,
        struct_path: Optional[str],
        fe_idx: int,
    ) -> List[float]:
        if not struct_path:
            return _zero_vector(len(self.FEATURE_NAMES))

        target_record = _fetch_coordination_record(struct_path, fe_idx)
        if not target_record:
            return _zero_vector(len(self.FEATURE_NAMES))

        distances = _collect_distances(target_record)
        if not distances:
            return _zero_vector(len(self.FEATURE_NAMES))

        arr = np.asarray(distances, dtype=float)
        return [
            float(arr.min()),
            float(arr.max()),
            float(arr.mean()),
            float(arr.std(ddof=0)),
            float(len(arr)),
        ]


# ============================================================================
# Fine-grained extractors for individual bond length statistics (Group 7.1-7.5)
# ============================================================================

def _get_bond_distances_array(data_loader, data_idx: int) -> Optional[np.ndarray]:
    """
    Helper function to get bond distances array for a sample.
    Returns None if data is missing or invalid.
    """
    struct_path = data_loader.struct_path[data_idx]
    if not struct_path:
        return None

    fe_idx = _get_fe_idx_from_loader(data_loader, data_idx)
    target_record = _fetch_coordination_record(struct_path, fe_idx)
    if not target_record:
        return None

    distances = _collect_distances(target_record)
    if not distances:
        return None

    return np.asarray(distances, dtype=float)


class CoordBondMinDistanceFeatureExtractor(BaseFeatureExtractor):
    """Extract minimum coordination bond distance (Group 7.1)."""

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(["coord_bond_min_distance"])

    def _extract_single(self, data_idx: int) -> np.ndarray:
        arr = _get_bond_distances_array(self.data_loader, data_idx)
        if arr is None:
            return np.array([0.0], dtype=float)
        return np.array([float(arr.min())], dtype=float)


class CoordBondMaxDistanceFeatureExtractor(BaseFeatureExtractor):
    """Extract maximum coordination bond distance (Group 7.2)."""

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(["coord_bond_max_distance"])

    def _extract_single(self, data_idx: int) -> np.ndarray:
        arr = _get_bond_distances_array(self.data_loader, data_idx)
        if arr is None:
            return np.array([0.0], dtype=float)
        return np.array([float(arr.max())], dtype=float)


class CoordBondMeanDistanceFeatureExtractor(BaseFeatureExtractor):
    """Extract mean coordination bond distance (Group 7.3)."""

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(["coord_bond_mean_distance"])

    def _extract_single(self, data_idx: int) -> np.ndarray:
        arr = _get_bond_distances_array(self.data_loader, data_idx)
        if arr is None:
            return np.array([0.0], dtype=float)
        return np.array([float(arr.mean())], dtype=float)


class CoordBondStdDistanceFeatureExtractor(BaseFeatureExtractor):
    """Extract standard deviation of coordination bond distances (Group 7.4)."""

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(["coord_bond_std_distance"])

    def _extract_single(self, data_idx: int) -> np.ndarray:
        arr = _get_bond_distances_array(self.data_loader, data_idx)
        if arr is None:
            return np.array([0.0], dtype=float)
        return np.array([float(arr.std(ddof=0))], dtype=float)


class CoordBondCountFeatureExtractor(BaseFeatureExtractor):
    """Extract count of coordination bonds (Group 7.5)."""

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(["coord_bond_count"])

    def _extract_single(self, data_idx: int) -> np.ndarray:
        arr = _get_bond_distances_array(self.data_loader, data_idx)
        if arr is None:
            return np.array([0.0], dtype=float)
        return np.array([float(len(arr))], dtype=float)


class CoordinationBondDeviationFeatureExtractor(BaseFeatureExtractor):
    """
    Skeleton extractor for features derived from how individual coordination bond
    lengths deviate from the mean Fe–ligand distance.
    """

    FEATURE_NAMES = [
        "coord_bond_deviation_pct_min",
        "coord_bond_deviation_pct_max",
        "coord_bond_deviation_pct_mean",
        "coord_bond_deviation_pct_std",
    ]

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(list(self.FEATURE_NAMES))

    def _extract_single(self, data_idx: int) -> np.ndarray:
        struct_path = self.data_loader.struct_path[data_idx]
        fe_idx = _get_fe_idx_from_loader(self.data_loader, data_idx)
        features = self._compute_deviation_features(struct_path, fe_idx)
        return np.asarray(features, dtype=float)

    def _compute_deviation_features(
        self,
        struct_path: Optional[str],
        fe_idx: int,
    ) -> List[float]:
        target_record = _fetch_coordination_record(struct_path, fe_idx)
        if not target_record:
            return _zero_vector(len(self.FEATURE_NAMES))

        length_pairs = self._collect_actual_and_mean_lengths(struct_path, target_record)
        if not length_pairs:
            return _zero_vector(len(self.FEATURE_NAMES))

        actual_lengths = [pair[0] for pair in length_pairs]
        mean_lengths = [pair[1] for pair in length_pairs]
        return self._summarize_deviations(actual_lengths, mean_lengths)

    def _summarize_deviations(
        self,
        actual_lengths: Sequence[float],
        mean_lengths: Sequence[float],
    ) -> List[float]:
        deviations: List[float] = []

        for actual, expected in zip(actual_lengths, mean_lengths):
            if expected == 0:
                continue
            deviations.append(100.0 * (actual - expected) / expected)

        if not deviations:
            return _zero_vector(len(self.FEATURE_NAMES))

        arr = np.asarray(deviations, dtype=float)
        return [
            float(arr.min()),
            float(arr.max()),
            float(arr.mean()),
            float(arr.std(ddof=0)),
        ]

    def _collect_actual_and_mean_lengths(
        self,
        struct_path: Optional[str],
        record: Dict[str, object],
    ) -> List[Tuple[float, float]]:
        length_pairs: List[Tuple[float, float]] = []

        for neighbor in record.get("sigma_neighbors", []) or []:
            actual = _to_optional_float(neighbor.get("distance_A"))
            expected = _mean_fe_bond_length(neighbor.get("element"))
            if actual is None or expected is None:
                continue
            length_pairs.append((actual, expected))

        pi_entries = record.get("pi_ligands", []) or []
        if not pi_entries:
            return length_pairs

        mol = self._load_mol(struct_path)
        if mol is None:
            return length_pairs

        for ligand in pi_entries:
            actual = _to_optional_float(ligand.get("distance_A"))
            atom_indices = ligand.get("atoms") or []
            if actual is None or not atom_indices:
                continue
            expected_lengths = self._expected_lengths_for_pi_atoms(mol, atom_indices)
            if not expected_lengths:
                continue
            expected = float(sum(expected_lengths) / len(expected_lengths))
            length_pairs.append((actual, expected))

        return length_pairs

    def _expected_lengths_for_pi_atoms(
        self,
        mol: Chem.Mol,
        atom_indices: Sequence[int],
    ) -> List[float]:
        mean_lengths: List[float] = []

        for atom_idx in atom_indices:
            try:
                rdkit_idx = int(atom_idx) - 1  # convert 1-based to 0-based
            except (TypeError, ValueError):
                continue
            if rdkit_idx < 0 or rdkit_idx >= mol.GetNumAtoms():
                continue
            symbol = mol.GetAtomWithIdx(rdkit_idx).GetSymbol()
            mean_length = _mean_fe_bond_length(symbol)
            if mean_length is not None:
                mean_lengths.append(mean_length)

        return mean_lengths

    @staticmethod
    def _load_mol(struct_path: Optional[str]) -> Optional[Chem.Mol]:
        if not struct_path:
            return None
        mol = Chem.MolFromMolFile(str(struct_path), removeHs=False, sanitize=False)
        return mol


# ============================================================================
# Fine-grained extractors for individual bond deviation statistics (Group 7.6-7.9)
# ============================================================================

def _collect_actual_and_mean_lengths(
    data_loader,
    data_idx: int,
) -> List[Tuple[float, float]]:
    """
    Helper function to collect (actual_length, expected_length) pairs for a sample.
    Returns empty list if data is missing or invalid.
    """
    struct_path = data_loader.struct_path[data_idx]
    if not struct_path:
        return []

    fe_idx = _get_fe_idx_from_loader(data_loader, data_idx)
    target_record = _fetch_coordination_record(struct_path, fe_idx)
    if not target_record:
        return []

    length_pairs: List[Tuple[float, float]] = []

    # Collect sigma neighbors
    for neighbor in target_record.get("sigma_neighbors", []) or []:
        actual = _to_optional_float(neighbor.get("distance_A"))
        expected = _mean_fe_bond_length(neighbor.get("element"))
        if actual is None or expected is None:
            continue
        length_pairs.append((actual, expected))

    # Collect pi ligands
    pi_entries = target_record.get("pi_ligands", []) or []
    if not pi_entries:
        return length_pairs

    mol = _load_mol_static(struct_path)
    if mol is None:
        return length_pairs

    for ligand in pi_entries:
        actual = _to_optional_float(ligand.get("distance_A"))
        atom_indices = ligand.get("atoms") or []
        if actual is None or not atom_indices:
            continue
        expected_lengths = _expected_lengths_for_pi_atoms_static(mol, atom_indices)
        if not expected_lengths:
            continue
        expected = float(sum(expected_lengths) / len(expected_lengths))
        length_pairs.append((actual, expected))

    return length_pairs


def _load_mol_static(struct_path: Optional[str]) -> Optional[Chem.Mol]:
    """Load molecule from file path."""
    if not struct_path:
        return None
    mol = Chem.MolFromMolFile(str(struct_path), removeHs=False, sanitize=False)
    return mol


def _expected_lengths_for_pi_atoms_static(
    mol: Chem.Mol,
    atom_indices: Sequence[int],
) -> List[float]:
    """Get expected bond lengths for pi-bonded atoms."""
    mean_lengths: List[float] = []

    for atom_idx in atom_indices:
        try:
            rdkit_idx = int(atom_idx) - 1  # convert 1-based to 0-based
        except (TypeError, ValueError):
            continue
        if rdkit_idx < 0 or rdkit_idx >= mol.GetNumAtoms():
            continue
        symbol = mol.GetAtomWithIdx(rdkit_idx).GetSymbol()
        mean_length = _mean_fe_bond_length(symbol)
        if mean_length is not None:
            mean_lengths.append(mean_length)

    return mean_lengths


def _get_deviation_array(data_loader, data_idx: int) -> Optional[np.ndarray]:
    """
    Helper function to get bond deviation percentages array for a sample.
    Returns None if data is missing or invalid.
    """
    length_pairs = _collect_actual_and_mean_lengths(data_loader, data_idx)
    if not length_pairs:
        return None

    deviations: List[float] = []
    for actual, expected in length_pairs:
        if expected == 0:
            continue
        deviations.append(100.0 * (actual - expected) / expected)

    if not deviations:
        return None

    return np.asarray(deviations, dtype=float)


class CoordBondDeviationPctMinFeatureExtractor(BaseFeatureExtractor):
    """Extract minimum bond deviation percentage (Group 7.6)."""

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(["coord_bond_deviation_pct_min"])

    def _extract_single(self, data_idx: int) -> np.ndarray:
        arr = _get_deviation_array(self.data_loader, data_idx)
        if arr is None:
            return np.array([0.0], dtype=float)
        return np.array([float(arr.min())], dtype=float)


class CoordBondDeviationPctMaxFeatureExtractor(BaseFeatureExtractor):
    """Extract maximum bond deviation percentage (Group 7.7)."""

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(["coord_bond_deviation_pct_max"])

    def _extract_single(self, data_idx: int) -> np.ndarray:
        arr = _get_deviation_array(self.data_loader, data_idx)
        if arr is None:
            return np.array([0.0], dtype=float)
        return np.array([float(arr.max())], dtype=float)


class CoordBondDeviationPctMeanFeatureExtractor(BaseFeatureExtractor):
    """Extract mean bond deviation percentage (Group 7.8)."""

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(["coord_bond_deviation_pct_mean"])

    def _extract_single(self, data_idx: int) -> np.ndarray:
        arr = _get_deviation_array(self.data_loader, data_idx)
        if arr is None:
            return np.array([0.0], dtype=float)
        return np.array([float(arr.mean())], dtype=float)


class CoordBondDeviationPctStdFeatureExtractor(BaseFeatureExtractor):
    """Extract standard deviation of bond deviation percentages (Group 7.9)."""

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(["coord_bond_deviation_pct_std"])

    def _extract_single(self, data_idx: int) -> np.ndarray:
        arr = _get_deviation_array(self.data_loader, data_idx)
        if arr is None:
            return np.array([0.0], dtype=float)
        return np.array([float(arr.std(ddof=0))], dtype=float)
