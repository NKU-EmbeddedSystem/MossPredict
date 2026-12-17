"""SOAP V2 descriptor-based feature extraction for Fe coordination environment.

This version extracts SOAP descriptors only for Fe atoms and their coordinating atoms,
rather than averaging over all atoms in the molecule.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Final, List

import numpy as np
from ase.io import read
from dscribe.descriptors import SOAP
from sklearn.decomposition import PCA

from .base import BaseFeatureExtractor
from .feature_utils.get_coordination_info_v2 import get_coordination_info_v2


SOAP_SPECIES: Final[tuple] = (
    "Al",
    "As",
    "B",
    "Br",
    "C",
    "Cl",
    "Co",
    "Cr",
    "F",
    "Fe",
    "Ga",
    "Ge",
    "H",
    "I",
    "In",
    "K",
    "Li",
    "Mn",
    "Mo",
    "N",
    "Na",
    "Nb",
    "Ni",
    "O",
    "P",
    "Pt",
    "S",
    "Se",
    "Si",
    "Sn",
    "Te",
    "Ti",
    "V",
    "W",
    "Zn"
)

SOAP_DESCRIPTOR: Final[SOAP] = SOAP(
    species=list(SOAP_SPECIES),
    periodic=False,
    r_cut=6.0,
    n_max=6,
    l_max=6,
    sparse=False,
)


class SOAPV2FeatureExtractor(BaseFeatureExtractor):
    """Extract SOAP descriptors for Fe coordination environment.

    This extractor computes SOAP descriptors only for Fe atoms and their coordinating
    atoms (both sigma and pi ligands), then averages them to create a coordination-
    environment-specific descriptor. PCA dimensionality reduction is applied to retain
    the specified variance.

    The feature names are dynamically set after extraction based on the PCA output dimensions.
    """

    def __init__(
        self,
        data_loader,
        pca_variance: float = 0.95,
        n_components: int | None = None,
    ):
        """Initialize SOAP V2 feature extractor.

        Args:
            data_loader: An instance of BaseDataLoader containing the data
                        with structure file paths
            pca_variance: Variance ratio to retain in PCA (default: 0.95 for 95%)
            n_components: If set, use a fixed number of PCA components instead
                         of pca_variance. Useful for augmentor data to match
                         the main data's dimensionality.
        """
        super().__init__(data_loader)
        self.pca_variance = pca_variance
        self.n_components = n_components
        self.pca_model = None
        self.enable_post_process = True  # SOAP always needs post-processing

    def _extract_single(self, data_idx: int) -> np.ndarray:
        """Extract SOAP descriptor for Fe coordination environment.

        Args:
            data_idx: The index of the data sample in the data_loader

        Returns:
            Numpy array of averaged SOAP descriptor features for coordination
            environment (before PCA reduction)

        Raises:
            ValueError: If structure cannot be loaded
        """
        struct_path = self.data_loader.struct_path[data_idx]

        # Get fe_idx from feature dictionary
        feature_entry = self.data_loader.feature[data_idx]
        fe_idx = feature_entry.get("fe_idx") if isinstance(feature_entry, dict) else None
        if fe_idx is None:
            raise ValueError("fe_idx missing from data loader features.")
        fe_idx = int(fe_idx)

        return np.array(self._extract_coordination_soap_descriptor(struct_path, fe_idx))

    def _extract_coordination_soap_descriptor(self, struct_path: str, fe_idx: int) -> np.ndarray:
        """Compute averaged SOAP descriptor for Fe coordination environment.

        Args:
            struct_path: Path to structure file (mol format)
            fe_idx: Index of the Fe atom (1-indexed)

        Returns:
            Flattened averaged SOAP descriptor array for coordination atoms

        Raises:
            ValueError: If structure cannot be loaded
        """
        structure = read(struct_path)
        if structure is None:
            raise ValueError(f"Failed to load molecule from '{struct_path}'.")

        # Get coordination information
        coord_info = get_coordination_info_v2(struct_path)

        # Find the record for the specified Fe atom
        fe_record = None
        for record in coord_info:
            if record['fe_index'] == fe_idx:
                fe_record = record
                break

        if fe_record is None:
            raise ValueError(f"Fe atom with index {fe_idx} not found in {struct_path}")

        # Collect all coordinating atom indices (convert from 1-indexed to 0-indexed)
        coord_atom_indices = set()

        # Add Fe atom itself (convert from 1-indexed to 0-indexed)
        coord_atom_indices.add(fe_idx - 1)

        # Add sigma neighbors
        for sigma_neighbor in fe_record['sigma_neighbors']:
            coord_atom_indices.add(sigma_neighbor['atom_idx'] - 1)

        # Add pi ligand atoms
        for pi_ligand in fe_record['pi_ligands']:
            for atom_idx in pi_ligand['atoms']:
                coord_atom_indices.add(atom_idx - 1)

        # Sort indices for consistent ordering
        coord_atom_indices = sorted(coord_atom_indices)

        # Create SOAP descriptor matrix for all atoms
        descriptor_matrix = SOAP_DESCRIPTOR.create(structure)
        descriptor_array = np.asarray(descriptor_matrix, dtype=float)

        if descriptor_array.ndim == 1:
            descriptor_array = descriptor_array.reshape(1, -1)

        # Extract only the coordination atoms' SOAP descriptors
        coord_descriptors = descriptor_array[coord_atom_indices, :]

        # Average pooling across coordination atoms
        averaged_descriptor = coord_descriptors.mean(axis=0, keepdims=True)
        averaged_descriptor = averaged_descriptor.flatten()

        return averaged_descriptor

    def _post_process(self, features: np.ndarray) -> np.ndarray:
        """Apply PCA dimensionality reduction to SOAP features.

        Reduces feature dimensions while retaining specified variance ratio.
        Feature names are set after PCA based on the reduced dimensions.

        Args:
            features: A 2D numpy array of shape (n_samples, n_features)

        Returns:
            PCA-transformed feature array of shape (n_samples, n_components)
        """
        # Initialize and fit PCA
        n_comp = self.n_components if self.n_components is not None else self.pca_variance
        self.pca_model = PCA(n_components=n_comp)
        pca_features = self.pca_model.fit_transform(features)

        # Set feature names based on PCA output dimensions
        n_components = pca_features.shape[1]
        feature_names = [f"soapv2_{i}" for i in range(n_components)]
        self._set_feature_names(feature_names)

        return pca_features

    def __repr__(self) -> str:
        """String representation."""
        n_features = len(self.feature_names) if self.feature_names else "unknown"
        variance = f"{self.pca_variance:.0%}" if self.pca_variance else "N/A"
        return (
            f"{self.__class__.__name__}("
            f"n_features={n_features}, "
            f"pca_variance={variance})"
        )
