"""Compatibility import for existing notebooks and callers."""
from .appearance import reid as _implementation
import sys
sys.modules[__name__] = _implementation
