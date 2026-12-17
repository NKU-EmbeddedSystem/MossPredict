"""2D spherical projection feature utilities.

To avoid loading all projection extractors at import time, use direct imports:
    from src.feature.feature2D.spherical_projection_base import SphericalProjectionConfig
    from src.feature.feature2D.coordination_charge_projection import CoordinationChargeAdchProjection

Only base classes and utilities are exported at package level.
"""

from .spherical_projection_base import (
    SphericalProjectionFeatureBase,
    SphericalProjectionConfig,
)

__all__ = [
    "SphericalProjectionFeatureBase",
    "SphericalProjectionConfig",
]
