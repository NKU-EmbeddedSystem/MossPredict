"""Feature extraction module.

This module provides feature extractors for Mössbauer spectroscopy ML.

To avoid loading all extractors at import time, use direct imports:
    from src.feature.soap import SOAPFeatureExtractor
    from src.feature.coordination import CoordinationNumberFeatureExtractor

Only BaseFeatureExtractor is exported at package level for type hints.
"""

from .base import BaseFeatureExtractor

__all__ = [
    'BaseFeatureExtractor',
]
