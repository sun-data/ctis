"""
Models of CTIS instruments used during inversions.
"""

from ._instruments import (
    AbstractInstrument,
    AbstractLinearInstrument,
    IdealInstrument,
    OptikaInstrument,
)
from ._matrices import InstrumentMatrices

__all__ = [
    "AbstractInstrument",
    "AbstractLinearInstrument",
    "IdealInstrument",
    "OptikaInstrument",
    "InstrumentMatrices",
]
