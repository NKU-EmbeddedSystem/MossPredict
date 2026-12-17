"""Coordination atom charge-based feature extractors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .base import BaseFeatureExtractor
from .feature_utils.get_coordination_info_v2 import get_coordination_info_v2

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ADCH_CHARGE_JSON_PATH = PROJECT_ROOT / "dataset/mb-dataset/extract_dft/charge_adch/adch_charges.json"


class BaseCoordinationChargeFeatureExtractor(BaseFeatureExtractor):
    """Base class for extracting charge-based features from coordination atoms.

    This class:
    1. Loads ADCH charge data from JSON file
    2. Uses get_coordination_info_v2 to identify coordinating atoms
    3. Collects charges of all coordination atoms (both sigma and pi)
    4. Provides the charges to derived classes for computing statistics

    Attributes:
        charge_data: Dictionary mapping molecule_id to list of atom charge information
    """

    def __init__(self, data_loader):
        super().__init__(data_loader)

        # Load ADCH charge data
        if not ADCH_CHARGE_JSON_PATH.exists():
            raise FileNotFoundError(f"ADCH charge data file not found: {ADCH_CHARGE_JSON_PATH}")

        with open(ADCH_CHARGE_JSON_PATH, 'r') as f:
            self.charge_data: Dict[str, List[Dict]] = json.load(f)

    def _get_fe_idx(self, data_idx: int) -> int:
        """Extract Fe index from data loader."""
        entry = self.data_loader.feature[data_idx]
        fe_idx = entry.get("fe_idx") if isinstance(entry, dict) else None
        if fe_idx is None:
            raise ValueError("fe_idx missing from data loader features")
        return int(fe_idx)

    def _collect_coordination_charges(
        self,
        struct_path: Optional[str],
        molecule_id: str,
        fe_idx: int,
    ) -> List[float]:
        """Collect charges of all coordination atoms.

        Args:
            struct_path: Path to the molecular structure file
            molecule_id: Molecule ID for looking up charge data
            fe_idx: Fe atom index

        Returns:
            List of charge values for all coordination atoms
        """
        if not struct_path or molecule_id not in self.charge_data:
            return []

        try:
            records = get_coordination_info_v2(struct_path)
        except Exception as exc:
            print(f"Warning: failed to evaluate coordination info for {struct_path}: {exc}")
            return []

        # Find the record for the specified Fe atom
        record = next(
            (
                rec
                for rec in (records or [])
                if int(rec.get("fe_index", -1)) == fe_idx
            ),
            None,
        )
        if not record:
            return []

        # Collect coordination atom indices
        coord_atom_indices = []

        # Add sigma neighbors
        for neighbor in record.get("sigma_neighbors", []) or []:
            atom_idx = neighbor.get("atom_idx")
            if atom_idx is not None:
                coord_atom_indices.append(int(atom_idx))

        # Add pi ligand atoms
        for ligand in record.get("pi_ligands", []) or []:
            for idx in ligand.get("atoms", []) or []:
                coord_atom_indices.append(int(idx))

        # Get unique sorted indices
        coord_atom_indices = sorted(set(coord_atom_indices))

        # Extract charges for coordination atoms
        charges = []
        atom_charges = {
            atom["atom_idx"]: atom["charge"]
            for atom in self.charge_data[molecule_id]
        }

        for idx in coord_atom_indices:
            if idx in atom_charges:
                charges.append(float(atom_charges[idx]))

        return charges

    def _extract_single(self, data_idx: int) -> np.ndarray:
        """Extract charge-based features for a single data sample.

        This method should be overridden by derived classes to compute
        specific statistics from the coordination atom charges.
        """
        struct_path = self.data_loader.struct_path[data_idx]
        compound_id = self.data_loader.get_compound_ids(data_idx)
        fe_idx = self._get_fe_idx(data_idx)

        # Parse compound_id (format: "molecule_id_fe_idx")
        parts = compound_id.split('_')
        molecule_id = '_'.join(parts[:-1]) if len(parts) > 1 else compound_id

        # Collect coordination atom charges
        charges = self._collect_coordination_charges(struct_path, molecule_id, fe_idx)

        # Compute feature value(s)
        feature_values = self._compute_features(charges)


        return np.asarray(feature_values, dtype=float)

    def _compute_features(self, charges: List[float]) -> List[float]:
        """Compute feature values from coordination atom charges.

        This method should be overridden by derived classes.

        Args:
            charges: List of charge values for coordination atoms

        Returns:
            List of computed feature values
        """
        raise NotImplementedError("Subclasses must implement _compute_features")


# ============================================================================
# Specific Charge Feature Extractors
# ============================================================================

class CoordinationChargeMaxFeatureExtractor(BaseCoordinationChargeFeatureExtractor):
    """Extract the maximum charge among coordination atoms."""

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(["coord_charge_max"])

    def _compute_features(self, charges: List[float]) -> List[float]:
        if not charges:
            return [0.0]
        return [float(np.max(charges))]


class CoordinationChargeMinFeatureExtractor(BaseCoordinationChargeFeatureExtractor):
    """Extract the minimum charge among coordination atoms."""

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(["coord_charge_min"])

    def _compute_features(self, charges: List[float]) -> List[float]:
        if not charges:
            return [0.0]
        return [float(np.min(charges))]


class CoordinationChargeMeanFeatureExtractor(BaseCoordinationChargeFeatureExtractor):
    """Extract the mean (average) charge of coordination atoms."""

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(["coord_charge_mean"])

    def _compute_features(self, charges: List[float]) -> List[float]:
        if not charges:
            return [0.0]
        return [float(np.mean(charges))]


class CoordinationChargeStdFeatureExtractor(BaseCoordinationChargeFeatureExtractor):
    """Extract the standard deviation (variance^0.5) of coordination atom charges."""

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(["coord_charge_std"])

    def _compute_features(self, charges: List[float]) -> List[float]:
        if not charges:
            return [0.0]
        return [float(np.std(charges, ddof=0))]


class CoordinationChargeRangeFeatureExtractor(BaseCoordinationChargeFeatureExtractor):
    """Extract the range (max - min) of coordination atom charges."""

    def __init__(self, data_loader):
        super().__init__(data_loader)
        self._set_feature_names(["coord_charge_range"])

    def _compute_features(self, charges: List[float]) -> List[float]:
        if not charges:
            return [0.0]
        return [float(np.max(charges) - np.min(charges))]
