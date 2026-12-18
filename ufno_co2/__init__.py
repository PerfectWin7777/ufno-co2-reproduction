"""U-FNO reproduction for CO2-water multiphase flow (Wen et al., 2022)."""

from .data import UFNODataset, compact_inputs, expand_inputs
from .losses import UFNOLoss
from .model import UFNO3d, build_model

__all__ = ["UFNO3d", "build_model", "UFNOLoss", "UFNODataset", "compact_inputs", "expand_inputs"]
__version__ = "0.2.0"
