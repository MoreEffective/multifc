"""
Regression test for the cell layout handed to spglib.

The reference POSCARs in fc*_ref/ happen to have a *symmetric* lattice
matrix (the VASPKIT fcc primitive cell is [[0,a,a],[a,0,a],[a,a,0]]), so
passing that matrix to spglib without transposing it changes nothing and
the reference data cannot reveal a mix-up of rows and columns.  The
standard VASP primitive cell of fcc is not symmetric, and for it the wrong
layout makes spglib analyse a completely different cell and report P-1
instead of Fd-3m, which inflates the number of irreducible quartets (75
instead of 12 for the 6x6x6 supercell of silicon): the bug is harmless
only on the reference geometry.
"""

import sys
from pathlib import Path

import numpy as np
import spglib

_TESTS_DIR = str(Path(__file__).resolve().parent)
_PACKAGE_ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, _TESTS_DIR)
sys.path.insert(0, _PACKAGE_ROOT)

from ifcorder.symmetry import SymmetryOperations  # noqa: E402

# Lattice parameter of the silicon POSCAR used in sow_test/, in angstrom.
A_SI = 3.8668893290199686


def _diamond_si_standard_primitive():
    """
    The silicon cell, returned the way read_POSCAR() stores it: lattice
    vectors on the *columns* of the 3x3 matrix, positions as coefficients.
    """
    a = A_SI
    rows = np.array([                    # the three lattice vectors
        [a, 0., 0.],
        [a / 2., a * np.sqrt(3.) / 2., 0.],
        [a / 2., a * np.sqrt(3.) / 6., a * np.sqrt(2. / 3.)],
    ]) * 0.1                             # nm, as read_POSCAR() converts it
    lattvec = rows.T                     # vectors on the columns
    positions = np.array([[0., 0., 0.],
                          [0.25, 0.25, 0.25]])
    types = [0, 0]
    return lattvec, types, positions


def test_standard_primitive_cell_keeps_its_full_symmetry():
    lattvec, types, positions = _diamond_si_standard_primitive()
    symops = SymmetryOperations(lattvec, types, positions)
    assert symops.symbol == "Fd-3m"
    assert symops.nsyms == 48


def test_the_untransposed_matrix_describes_a_different_cell():
    """
    Guards the assertion above.  spglib's Python interface reads lattice
    vectors from the rows, so handing it the matrix exactly as
    read_POSCAR() stores it means handing it a different crystal.  If
    SymmetryOperations ever stops transposing, it will report P-1 / 2
    operations here and the test above fails.
    """
    lattvec, types, positions = _diamond_si_standard_primitive()
    dataset = spglib.get_symmetry_dataset(
        (lattvec, positions, types), symprec=1e-5)
    assert dataset.international.strip() == "P-1"
    assert len(dataset.rotations) == 2
