"""Base class for feature extraction."""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
import numpy as np
from tqdm import tqdm

from ..data.base import BaseDataLoader


class BaseFeatureExtractor(ABC):
    """Base class for extracting features from molecular data.

    This class provides a common interface for all feature extractors.
    Subclasses should implement the abstract methods to define specific
    feature extraction logic.

    The extraction workflow consists of:
    1. Process individual samples via _extract_single()
    2. Iterate over all samples in a DataLoader via extract()
    3. Optionally post-process collected features based on enable_post_process flag
    4. Access feature names via feature_names attribute

    Attributes:
        feature_names: List of feature names. Can be set during initialization
                      or after extraction, depending on the feature extractor.
        enable_post_process: Whether to apply post-processing. Set by subclasses
                           to control post-processing behavior.
    """

    def __init__(self, data_loader):
        """Initialize the feature extractor.

        Args:
            data_loader: An instance of BaseDataLoader containing the data

        Subclasses should call super().__init__() and then set:
        - self.feature_names (if known at initialization)
        - self.enable_post_process (default is False)
        """
        self.feature_names: Optional[List[str]] = None
        self.enable_post_process: bool = False

        self.data_loader = data_loader

    @abstractmethod
    def _extract_single(self, data_idx: int) -> np.ndarray:
        """Extract features for a single data sample.

        This method performs the core feature extraction logic for one compound.
        Subclasses must implement this method to define how features are computed
        from the raw compound data accessed via the data_loader.

        Args:
            data_idx: The index of the data sample in the data_loader

        Returns:
            A numpy array of extracted features for this sample
        """
        pass

    def _set_feature_names(self, names: List[str]) -> None:
        """Set the feature names.

        Subclasses should call this method to set feature names, either:
        - In __init__() if feature names are known at initialization
        - After extraction if feature names depend on the data

        Args:
            names: List of feature names
        """
        self.feature_names = names

    def _post_process(self, features: np.ndarray) -> np.ndarray:
        """Post-process the collected features.

        This method can be overridden by subclasses to apply post-processing
        operations on the collected feature matrix, such as normalization,
        scaling, or feature selection.

        Args:
            features: A 2D numpy array of shape (n_samples, n_features)
                     containing all extracted features

        Returns:
            Post-processed feature array of the same shape
        """
        return features

    def extract(self) -> np.ndarray:
        """Extract features from all samples in the data_loader.

        This is the main public method that iterates over all data samples
        in the data_loader, extracts features for each sample using
        _extract_single(), and applies post-processing if enable_post_process is True.

        Returns:
            A 2D numpy array of shape (n_samples, n_features) containing
            the extracted (and optionally post-processed) features

        Raises:
            ValueError: If no valid features could be extracted
        """
        features_list = []

        for data_idx in tqdm(range(len(self.data_loader)), desc=f"Extracting features with {self.__class__.__name__}"):
            feature_vector = self._extract_single(data_idx)
            features_list.append(feature_vector)

        if not features_list:
            raise ValueError("No features extracted from data loader")

        features = np.array(features_list)


        if self.enable_post_process:
            features = self._post_process(features)
        
        print(features.shape)

        return features

    def __repr__(self) -> str:
        """String representation."""
        n_features = len(self.feature_names) if self.feature_names else 0
        return f"{self.__class__.__name__}(n_features={n_features})"
