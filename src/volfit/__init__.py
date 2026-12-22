"""Certified normalized-variance splines for European options."""
from .exact import G5,G8,Rejected,certify,controls
from .surface import Surface
from .fit import fit,project,Result

__all__ = ["G5","G8","Rejected","certify","controls","Surface","Result","fit","project"]
