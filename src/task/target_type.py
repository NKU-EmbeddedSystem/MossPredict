"""Target type definitions for prediction tasks."""

from enum import Enum


class TargetType(Enum):
    """Mössbauer spectroscopy properties that can be predicted.

    Attributes:
        IS: Isomer shift (mm/s)
        QS: Quadrupole splitting (mm/s)
        OS: Oxidation state
        SP: Spin quantum number
        SPFE: Fe spin quantum number
    """

    IS = "IS"
    QS = "QS"
    OS = "OS"
    SP = "SP"
    SPFE = "SPFE"

    def __str__(self) -> str:
        """Return string representation."""
        return self.value
