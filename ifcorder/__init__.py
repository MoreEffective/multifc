"""
ifcorder -- computation of second-, third- and fourth-order interatomic
force constants from a minimal set of displacements.

This package merges the two earlier programs "thirdorder" and
"fourthorder", which were implementations of the same algorithm
specialized for tuples of three and four atoms.  A single, order
parameterized implementation now serves all cases, including the harmonic
one (tuples of two atoms, written out in the phonopy FORCE_CONSTANTS
layout); see ifcorder/order.py for everything that depends on the order.
"""

__version__ = "1.0"

from .runner import run

__all__ = ["run", "__version__"]
