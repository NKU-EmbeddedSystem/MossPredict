"""Coordination shell geometry features built on convex-hull descriptors."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

import numpy as np
from rdkit import Chem

from .base import BaseFeatureExtractor
from .feature_utils.get_coordination_info_v2 import get_coordination_info_v2

try:  # SciPy is optional for users who don't need convex-hull features
    from scipy.spatial import ConvexHull
except Exception:  # pragma: no cover - handled lazily during feature extraction
    ConvexHull = None  # type: ignore[misc, assignment]


def _unique_sorted_ints(values: Iterable[object]) -> List[int]:
    """Cast iterable values to ints, drop invalid entries, and return sorted uniques."""
    dedup = set()
    for value in values:
        try:
            dedup.add(int(value))
        except (TypeError, ValueError):
            continue
    return sorted(dedup)


def _coordination_atom_indices(record: Dict[str, Any]) -> List[int]:
    sigma_atoms = [
        neighbour.get("atom_idx")
        for neighbour in (record.get("sigma_neighbors") or [])
    ]
    pi_atoms: List[object] = []
    for ligand in record.get("pi_ligands") or []:
        pi_atoms.extend(ligand.get("atoms") or [])
    return _unique_sorted_ints([*(sigma_atoms or []), *pi_atoms])


def _load_coordination_mol(struct_path: str) -> Chem.Mol:
    mol = Chem.MolFromMolFile(struct_path, removeHs=False, sanitize=False)
    if mol is None:
        raise ValueError(f"Failed to parse MOL file: {struct_path}")
    if mol.GetNumConformers() == 0:
        raise ValueError(f"No conformer found in MOL file: {struct_path}")
    return mol


def _coordination_atom_coords(mol: Chem.Mol, atom_indices_1based: List[int]) -> np.ndarray:
    conf = mol.GetConformer()
    num_atoms = mol.GetNumAtoms()
    coords: List[List[float]] = []

    for idx1 in atom_indices_1based:
        rd_idx = int(idx1) - 1
        if rd_idx < 0 or rd_idx >= num_atoms:
            continue
        pos = conf.GetAtomPosition(rd_idx)
        coords.append([float(pos.x), float(pos.y), float(pos.z)])

    return np.asarray(coords, dtype=float)


def _convex_hull_metrics(coords: np.ndarray) -> Dict[str, float]:
    if ConvexHull is None:  # pragma: no cover - SciPy missing
        raise ImportError(
            "Convex-hull coordination features require SciPy; "
            "install it via `pip install scipy`."
        )
    if coords.shape[0] < 4:
        raise ValueError("Need at least four coordination atoms for a 3D convex hull.")

    hull = ConvexHull(coords, qhull_options='QJ')
    volume = float(hull.volume)
    area = float(hull.area)
    r_eff = (3 * volume / (4 * np.pi)) ** (1 / 3)
    sphericity = (np.pi ** (1 / 3)) * (6 * volume) ** (2 / 3) / area
    return {"volume": volume, "area": area, "r_eff": r_eff, "sphericity": sphericity}


def _coordination_shell_metrics(struct_path: Optional[str], fe_idx: int) -> Optional[Dict[str, float]]:
    """Return convex-hull metrics for coordination atoms if feasible."""
    if not struct_path:
        return None

    try:
        records = get_coordination_info_v2(struct_path)
    except Exception as exc:  # pragma: no cover - defensive logging
        print(f"Warning: coordination analysis failed for {struct_path}: {exc}")
        return None

    target = next(
        (
            record
            for record in (records or [])
            if int(record.get("fe_index", -1)) == fe_idx
        ),
        None,
    )
    if not target:
        return None

    atom_indices = _coordination_atom_indices(target)
    if len(atom_indices) < 4:
        return None

    try:
        mol = _load_coordination_mol(struct_path)
        coords = _coordination_atom_coords(mol, atom_indices)
    except ValueError as exc:
        print(f"Warning: unable to fetch coordination coordinates for {struct_path}: {exc}")
        return None

    if coords.shape[0] < 4:
        return None

    try:
        return _convex_hull_metrics(coords)
    except Exception as exc:  # pragma: no cover - convex hull failures are rare
        print(f"Warning: convex hull failed for {struct_path}: {exc}")
        return None


class _CoordinationShellBase(BaseFeatureExtractor):
    """Shared helpers for convex-hull coordination feature extractors."""

    def _get_fe_idx(self, data_idx: int) -> int:
        feature_entry = self.data_loader.feature[data_idx]
        fe_idx = feature_entry.get("fe_idx") if isinstance(feature_entry, dict) else None
        if fe_idx is None:
            raise ValueError("fe_idx missing from data loader features.")
        return int(fe_idx)


class CoordinationSphericityFeatureExtractor(_CoordinationShellBase):
    """Compute convex-hull sphericity of coordination atoms for each Fe center."""

    FEATURE_NAMES = ["coordination_atom_sphericity"]

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(list(self.FEATURE_NAMES))

    def _extract_single(self, data_idx: int) -> np.ndarray:
        struct_path = self.data_loader.struct_path[data_idx]
        fe_idx = self._get_fe_idx(data_idx)
        sphericity = self._compute_sphericity(struct_path, fe_idx)
        return np.asarray([sphericity], dtype=float)

    def _compute_sphericity(self, struct_path: Optional[str], fe_idx: int) -> float:
        metrics = _coordination_shell_metrics(struct_path, fe_idx)
        if not metrics:
            return 0.0
        return float(metrics.get("sphericity", 0.0))


class CoordinationShellVolumeFeatureExtractor(_CoordinationShellBase):
    """Compute first coordination shell volume (convex hull volume)."""

    FEATURE_NAMES = ["coordination_shell_volume"]

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(list(self.FEATURE_NAMES))

    def _extract_single(self, data_idx: int) -> np.ndarray:
        struct_path = self.data_loader.struct_path[data_idx]
        fe_idx = self._get_fe_idx(data_idx)
        volume = self._compute_volume(struct_path, fe_idx)
        return np.asarray([volume], dtype=float)

    def _compute_volume(self, struct_path: Optional[str], fe_idx: int) -> float:
        metrics = _coordination_shell_metrics(struct_path, fe_idx)
        if not metrics:
            return 0.0
        return float(metrics.get("volume", 0.0))
