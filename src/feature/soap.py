"""SOAP descriptor-based feature extraction for molecular structures."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Final, List

import numpy as np
from ase.io import read
from dscribe.descriptors import SOAP
from sklearn.decomposition import PCA

from .base import BaseFeatureExtractor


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


class SOAPFeatureExtractor(BaseFeatureExtractor):
    """Extract SOAP (Smooth Overlap of Atomic Positions) descriptors from molecular structures.

    This extractor computes SOAP descriptors for each atom in a molecule and averages
    them to create a global molecular descriptor. Post-processing applies PCA dimensionality
    reduction to retain 95% of variance.

    The feature names are dynamically set after extraction based on the PCA output dimensions.
    """

    def __init__(
        self,
        data_loader,
        pca_variance: float = 0.95,
    ):
        """Initialize SOAP feature extractor.

        Args:
            data_loader: An instance of BaseDataLoader containing the data
                        with structure file paths
            pca_variance: Variance ratio to retain in PCA (default: 0.95 for 95%)
        """
        super().__init__(data_loader)
        self.pca_variance = pca_variance
        self.pca_model = None
        self.enable_post_process = True  # SOAP always needs post-processing

    def _extract_single(self, data_idx: int) -> np.ndarray:
        """Extract SOAP descriptor for a single compound.

        Args:
            data_idx: The index of the data sample in the data_loader

        Returns:
            Numpy array of averaged SOAP descriptor features (before PCA reduction)

        Raises:
            ValueError: If structure cannot be loaded
        """
        struct_path = self.data_loader.struct_path[data_idx]

        return np.array(self._extract_soap_descriptor(struct_path))

    def _extract_soap_descriptor(self, struct_path: str) -> np.ndarray:
        """Compute an averaged SOAP descriptor for the entire molecule.

        Args:
            struct_path: Path to structure file (mol/xyz format)

        Returns:
            Flattened averaged SOAP descriptor array

        Raises:
            ValueError: If structure cannot be loaded
        """
        structure = read(struct_path)
        if structure is None:
            raise ValueError(f"Failed to load molecule from '{struct_path}'.")

        # Create SOAP descriptor matrix for all atoms
        descriptor_matrix = SOAP_DESCRIPTOR.create(structure)
        descriptor_array = np.asarray(descriptor_matrix, dtype=float)

        if descriptor_array.ndim == 1:
            descriptor_array = descriptor_array.reshape(1, -1)

        # Average pooling across all atoms
        averaged_descriptor = descriptor_array.mean(axis=0, keepdims=True)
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
        self.pca_model = PCA(n_components=self.pca_variance)
        pca_features = self.pca_model.fit_transform(features)

        # Set feature names based on PCA output dimensions
        n_components = pca_features.shape[1]
        feature_names = [f"soap_{i}" for i in range(n_components)]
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
