"""Coordination charge spherical projection feature extractors."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem

from .spherical_projection_base import (
    SphericalProjectionConfig,
    SphericalProjectionFeatureBase,
)
from ..feature_utils.get_coordination_info_v2 import get_coordination_info_v2

PROJECT_ROOT = Path(__file__).resolve().parents[3]

CHARGE_SCALE_SPECS: Dict[str, Dict[str, object]] = {
    "adch": {
        "suffix": "Adch",
        "default_path": PROJECT_ROOT / "dataset/mb-dataset/extract_dft/charge_adch/adch_charges.json",
    },
}


def list_available_charge_scales() -> List[str]:
    """Return sorted list of registered charge scales."""
    return sorted(CHARGE_SCALE_SPECS.keys())


def resolve_charge_json_path(
    scale: str,
    json_path: Optional[Path | str] = None,
) -> Path:
    """Resolve JSON path for a given charge scale."""
    if json_path:
        candidate = Path(json_path).expanduser().resolve()
        if candidate.exists():
            return candidate
        raise FileNotFoundError(f"Charge JSON not found: {candidate}")

    env_var = f"COORD_CHARGE_{scale.upper()}_JSON"
    env_value = os.getenv(env_var)
    if env_value:
        candidate = Path(env_value).expanduser().resolve()
        if candidate.exists():
            return candidate

    default_entry = CHARGE_SCALE_SPECS.get(scale, {}).get("default_path")
    if isinstance(default_entry, Path):
        candidate = default_entry.expanduser().resolve()
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"Cannot locate charge JSON for scale `{scale}`. Provide `json_path` or set "
        f"{env_var} to a valid file."
    )


class _CoordinationChargeProjectionBase2D(SphericalProjectionFeatureBase):
    """Shared logic for projecting coordination charges to spherical maps (2D output)."""

    SCALE: str = ""
    SCALE_SUFFIX: Optional[str] = None

    def __init__(
        self,
        data_loader,
        projection_config: Optional[SphericalProjectionConfig] = None,
        *,
        charge_json_path: Optional[Path | str] = None,
        visualize: bool = False,
        save_matrix: bool = False,
        output_dir: Optional[Path] = None,
    ) -> None:
        if not self.SCALE:
            raise ValueError("SCALE must be defined on subclasses.")

        projection_cfg = projection_config or SphericalProjectionConfig()
        super().__init__(
            data_loader=data_loader,
            projection_config=projection_cfg,
            visualize=visualize,
            save_matrix=save_matrix,
            output_dir=output_dir,
        )

        self.scale = self.SCALE
        self.scale_suffix = self.SCALE_SUFFIX or self.scale.capitalize()

        self.charge_json_path = resolve_charge_json_path(self.scale, json_path=charge_json_path)
        self._charge_lookup = self._load_charge_table(self.charge_json_path)

        self._set_feature_names([])
        self._zero_vector = np.zeros(
            (self.projection_config.n_theta, self.projection_config.n_phi),
            dtype=float,
        )

    def _load_charge_table(self, json_path: Path) -> Dict[str, Dict[int, float]]:
        """Load molecule → atom_idx → charge mapping from JSON."""
        with json_path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)

        if not isinstance(raw, dict):
            raise ValueError(f"Charge JSON must be a mapping; got {type(raw)}")

        table: Dict[str, Dict[int, float]] = {}
        for molecule_id, records in raw.items():
            charges: Dict[int, float] = {}
            for record in records or []:
                if not isinstance(record, Mapping):
                    continue
                atom_idx = record.get("atom_idx")
                charge = record.get("charge")
                if atom_idx is None or charge is None:
                    continue
                try:
                    atom_idx_int = int(atom_idx)
                    charge_val = float(charge)
                except (TypeError, ValueError):
                    continue
                charges[atom_idx_int] = charge_val
            table[str(molecule_id)] = charges
        return table

    def _projection_to_feature_vector(
        self, projection_matrix: np.ndarray, meta: Mapping[str, object]
    ) -> np.ndarray:
        return np.asarray(projection_matrix, float)

    def _extract_single(self, data_idx: int) -> np.ndarray:
        center, neighbors, scalar_props = self._prepare_projection_inputs(data_idx)

        # Store 3D data for caching
        self._store_point_cloud_data(center, neighbors, scalar_props)

        if len(neighbors) == 0 or len(scalar_props) == 0:
            return self._zero_vector.copy()

        prefix = self._get_output_prefix(data_idx)
        projection = self.project_spherical_map(
            center_xyz=center,
            neighbor_xyz=neighbors,
            scalar_properties=scalar_props,
            output_prefix=prefix,
        )
        return self._projection_to_feature_vector(projection["matrix"], projection["meta"])

    def _prepare_projection_inputs(
        self, data_idx: int
    ) -> Tuple[Sequence[float], List[Sequence[float]], List[float]]:
        struct_path = self.data_loader.struct_path[data_idx]
        compound_id = self.data_loader.get_compound_ids(data_idx)
        fe_idx = self._get_fe_idx(data_idx)
        molecule_id = self._extract_molecule_id(compound_id)

        if not struct_path:
            return np.zeros(3, dtype=float), [], []

        fe_record = self._get_coordination_record(struct_path, fe_idx)
        if not fe_record:
            return np.zeros(3, dtype=float), [], []

        mol = Chem.MolFromMolFile(struct_path, removeHs=False, sanitize=False)
        if mol is None or mol.GetNumConformers() == 0:
            return np.zeros(3, dtype=float), [], []
        conformer = mol.GetConformer()

        try:
            center = self._atom_position(conformer, fe_idx - 1)
        except ValueError:
            center = np.zeros(3, dtype=float)

        charge_map = self._charge_lookup.get(molecule_id)
        if not charge_map:
            return center, [], []

        neighbor_indices = self._collect_neighbor_indices(fe_record)
        neighbors: List[Sequence[float]] = []
        charges: List[float] = []

        for atom_idx in neighbor_indices:
            if atom_idx == fe_idx:
                continue
            charge = charge_map.get(atom_idx)
            if charge is None:
                continue
            zero_idx = atom_idx - 1
            if zero_idx < 0 or zero_idx >= conformer.GetNumAtoms():
                continue
            try:
                coords = self._atom_position(conformer, zero_idx)
            except ValueError:
                continue
            neighbors.append(coords)
            charges.append(charge)

        return center, neighbors, charges

    def _collect_neighbor_indices(self, record: Mapping[str, object]) -> List[int]:
        """Collect unique coordination atom indices (1-indexed)."""
        indices: List[int] = []

        for neighbor in record.get("sigma_neighbors", []) or []:
            atom_idx = neighbor.get("atom_idx")
            if atom_idx is None:
                continue
            try:
                indices.append(int(atom_idx))
            except (TypeError, ValueError):
                continue

        for ligand in record.get("pi_ligands", []) or []:
            for atom_idx in ligand.get("atoms", []) or []:
                if atom_idx is None:
                    continue
                try:
                    indices.append(int(atom_idx))
                except (TypeError, ValueError):
                    continue

        unique_sorted = sorted({idx for idx in indices if idx is not None})
        return unique_sorted

    def _get_coordination_record(
        self,
        struct_path: str,
        fe_idx: int,
    ) -> Optional[Mapping[str, object]]:
        try:
            records = get_coordination_info_v2(struct_path)
        except Exception as exc:  # pragma: no cover - defensive logging
            print(f"Warning: failed to evaluate coordination info for {struct_path}: {exc}")
            return None

        for record in records or []:
            try:
                if int(record.get("fe_index", -1)) == fe_idx:
                    return record
            except (TypeError, ValueError):
                continue
        return None

    def _atom_position(self, conformer: Chem.Conformer, atom_idx: int) -> np.ndarray:
        if atom_idx < 0 or atom_idx >= conformer.GetNumAtoms():
            raise ValueError(f"Atom index {atom_idx} out of bounds for conformer.")
        pos = conformer.GetAtomPosition(atom_idx)
        return np.array([pos.x, pos.y, pos.z], dtype=float)

    def _get_fe_idx(self, data_idx: int) -> int:
        entry = self.data_loader.feature[data_idx]
        fe_idx = entry.get("fe_idx") if isinstance(entry, dict) else None
        if fe_idx is None:
            raise ValueError("fe_idx missing from data loader features.")
        return int(fe_idx)

    def _extract_molecule_id(self, compound_id: str) -> str:
        if "_" not in compound_id:
            return compound_id
        parts = compound_id.split("_")
        return "_".join(parts[:-1]) if len(parts) > 1 else compound_id


class _CoordinationChargeProjectionBase(_CoordinationChargeProjectionBase2D):
    """1D projection features with axis post-processing (inherits from 2D base)."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        feature_names = self.generate_axis_projection_feature_names(
            prefix_y=f"{self.scale}_theta",
            prefix_x=f"{self.scale}_phi",
        )
        self._set_feature_names(feature_names)
        self._zero_vector = np.zeros(len(feature_names), dtype=float)

    def _projection_to_feature_vector(
        self, projection_matrix: np.ndarray, meta: Mapping[str, object]
    ) -> np.ndarray:
        mat = np.asarray(projection_matrix, float)
        proj_y = mat.sum(axis=1)
        proj_x = mat.sum(axis=0)
        return np.concatenate([proj_y, proj_x])


def _register_scale_specific_projection_classes() -> List[str]:
    module_globals = globals()
    exported: List[str] = []

    for scale, spec in CHARGE_SCALE_SPECS.items():
        suffix = spec.get("suffix") or scale.capitalize()
        class_name = f"CoordinationCharge{suffix}Projection"
        docstring = (
            f"Spherical projection of coordination-atom charges derived from the `{scale}` scale."
        )
        attrs = {
            "SCALE": scale,
            "SCALE_SUFFIX": suffix,
            "__doc__": docstring,
            "__module__": __name__,  # Fix pickle serialization
        }
        module_globals[class_name] = type(
            class_name,
            (_CoordinationChargeProjectionBase,),
            attrs,
        )
        exported.append(class_name)

    return exported


def _register_scale_specific_projection2d_classes() -> List[str]:
    module_globals = globals()
    exported: List[str] = []

    for scale, spec in CHARGE_SCALE_SPECS.items():
        suffix = spec.get("suffix") or scale.capitalize()
        class_name = f"CoordinationCharge{suffix}Projection2D"
        docstring = (
            f"Spherical 2D projection of coordination-atom charges derived from the `{scale}` scale."
        )
        attrs = {
            "SCALE": scale,
            "SCALE_SUFFIX": suffix,
            "__doc__": docstring,
            "__module__": __name__,  # Fix pickle serialization
        }
        module_globals[class_name] = type(
            class_name,
            (_CoordinationChargeProjectionBase2D,),
            attrs,
        )
        exported.append(class_name)

    return exported


_EXPORTED_CLASSES = _register_scale_specific_projection_classes()
_EXPORTED_2D_CLASSES = _register_scale_specific_projection2d_classes()

__all__ = [
    "list_available_charge_scales",
    "resolve_charge_json_path",
    *_EXPORTED_CLASSES,
    *_EXPORTED_2D_CLASSES,
]
