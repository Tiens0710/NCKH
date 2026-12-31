"""Compatibility import for existing notebooks and callers."""
from .detection import retinanet as _implementation
import sys
sys.modules[__name__] = _implementation
