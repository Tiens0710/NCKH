"""Compatibility import for existing notebooks and callers."""
from .clothing import clothing_colors as _implementation
import sys
sys.modules[__name__] = _implementation
