"""Feature extractors for DFT-computed Mössbauer parameters from CSV files."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from .base import BaseFeatureExtractor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DFT_CSV_PATH = (
    PROJECT_ROOT / "dataset" / "mb-dataset" / "MB_cal" / "MB_DFT_structure"
    / "mossbauer_fe_sites_DFT.csv"
)
UMA_CSV_PATH = (
    PROJECT_ROOT / "dataset" / "mb-dataset" / "MB_cal" / "MB_UMA_structure"
    / "mossbauer_fe_sites_UMA.csv"
)


def _load_csv_lookup(csv_path: Path) -> Dict[Tuple[str, int], Dict[str, str]]:
    """Load CSV and build a lookup dict keyed by (complex_id, fe_atom_index_1based).

    The CSV has a comment line ``mossbauer_fe_sites`` on row 1, followed by the
    header row on row 2, then data rows.
    """
    lookup: Dict[Tuple[str, int], Dict[str, str]] = {}
    with open(csv_path, newline="") as fh:
        # Skip the comment line
        first_line = fh.readline().strip()
        if not first_line.startswith("complex_id"):
            # It was indeed a comment; the next line is the header.
            reader = csv.DictReader(fh)
        else:
            # No comment line; rewind
            fh.seek(0)
            reader = csv.DictReader(fh)

        for row in reader:
            complex_id = row["complex_id"].strip()
            fe_atom_idx = int(row["fe_atom_index_1based"])
            lookup[(complex_id, fe_atom_idx)] = row
    return lookup


class BaseDFTMossbauerFeatureExtractor(BaseFeatureExtractor):
    """Base class for extracting a single DFT-computed Mössbauer parameter."""

    # Subclasses must set these
    _column: str = ""
    _feature_name: str = ""
    _default_csv_path: Path = DFT_CSV_PATH

    def __init__(self, data_loader, csv_path: Optional[str] = None):
        super().__init__(data_loader)
        path = Path(csv_path) if csv_path else self._default_csv_path
        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {path}")
        self._lookup = _load_csv_lookup(path)
        self._set_feature_names([self._feature_name])

    def _extract_single(self, data_idx: int) -> np.ndarray:
        compound_id = self.data_loader.get_compound_ids(data_idx)
        base_id, _, fe_idx_str = compound_id.rpartition("_")
        if not base_id:
            return np.array([0.0], dtype=float)

        try:
            fe_idx = int(fe_idx_str)
        except (TypeError, ValueError):
            return np.array([0.0], dtype=float)

        row = self._lookup.get((base_id, fe_idx))
        if row is None:
            return np.array([0.0], dtype=float)

        try:
            value = float(row[self._column])
        except (KeyError, TypeError, ValueError):
            return np.array([0.0], dtype=float)

        return np.array([value], dtype=float)


# ============================================================================
# DFT extractors
# ============================================================================

class DFTRho0FeatureExtractor(BaseDFTMossbauerFeatureExtractor):
    """Nuclear electron density rho(0) from DFT calculation."""
    _column = "rho_0_au3"
    _feature_name = "dft_rho0"
    _default_csv_path = DFT_CSV_PATH


class DFTVxxFeatureExtractor(BaseDFTMossbauerFeatureExtractor):
    """Electric field gradient Vxx from DFT calculation."""
    _column = "Vxx_au"
    _feature_name = "dft_vxx"
    _default_csv_path = DFT_CSV_PATH


class DFTVyyFeatureExtractor(BaseDFTMossbauerFeatureExtractor):
    """Electric field gradient Vyy from DFT calculation."""
    _column = "Vyy_au"
    _feature_name = "dft_vyy"
    _default_csv_path = DFT_CSV_PATH


class DFTVzzFeatureExtractor(BaseDFTMossbauerFeatureExtractor):
    """Electric field gradient Vzz from DFT calculation."""
    _column = "Vzz_au"
    _feature_name = "dft_vzz"
    _default_csv_path = DFT_CSV_PATH


class DFTE2qQFeatureExtractor(BaseDFTMossbauerFeatureExtractor):
    """Nuclear quadrupole coupling constant e2qQ/h from DFT calculation."""
    _column = "e2qQ_over_h_MHz"
    _feature_name = "dft_e2qq"
    _default_csv_path = DFT_CSV_PATH


# ============================================================================
# UMA extractors
# ============================================================================

class UMARho0FeatureExtractor(BaseDFTMossbauerFeatureExtractor):
    """Nuclear electron density rho(0) from UMA calculation."""
    _column = "rho_0_au3"
    _feature_name = "uma_rho0"
    _default_csv_path = UMA_CSV_PATH


class UMAVxxFeatureExtractor(BaseDFTMossbauerFeatureExtractor):
    """Electric field gradient Vxx from UMA calculation."""
    _column = "Vxx_au"
    _feature_name = "uma_vxx"
    _default_csv_path = UMA_CSV_PATH


class UMAVyyFeatureExtractor(BaseDFTMossbauerFeatureExtractor):
    """Electric field gradient Vyy from UMA calculation."""
    _column = "Vyy_au"
    _feature_name = "uma_vyy"
    _default_csv_path = UMA_CSV_PATH


class UMAVzzFeatureExtractor(BaseDFTMossbauerFeatureExtractor):
    """Electric field gradient Vzz from UMA calculation."""
    _column = "Vzz_au"
    _feature_name = "uma_vzz"
    _default_csv_path = UMA_CSV_PATH


class UMAE2qQFeatureExtractor(BaseDFTMossbauerFeatureExtractor):
    """Nuclear quadrupole coupling constant e2qQ/h from UMA calculation."""
    _column = "e2qQ_over_h_MHz"
    _feature_name = "uma_e2qq"
    _default_csv_path = UMA_CSV_PATH
