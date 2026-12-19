"""
Everything that depends on the order of the interatomic force constants
being computed is collected in this module.

The two original programs (thirdorder and fourthorder) were written as two
almost identical copies of the same algorithm, specialised for tuples of
three and four atoms respectively.  All the quantities that change with the
order of the tuple are tabulated here so that a single implementation can
serve all cases.  The second order was added later: it is the same
algorithm with N = 2, the only difference being the output, which is
written in the phonopy FORCE_CONSTANTS layout (see write_ifcs.py) instead
of the ShengBTE block layout used by the anharmonic orders.

Everything in the tables below was copied verbatim from the original
sources; their orderings are part of the definition of the file numbering
and of the block ordering of the output files, so they must not be
"tidied up" (e.g. by regenerating them with itertools.permutations).
"""

import itertools

import numpy as np

SUPPORTED_ORDERS = (2, 3, 4)

# Permutations of N elements, listed in the same order as in the old
# Fortran code (thirdorder_core.pyx and Fourthorder_core.pyx).
PERMUTATIONS = {
    2: np.array([[0, 1], [1, 0]], dtype=np.intc),
    3: np.array([[0, 1, 2], [1, 0, 2], [2, 1, 0], [0, 2, 1], [1, 2, 0],
                 [2, 0, 1]], dtype=np.intc),
    4: np.array([
        [0, 1, 2, 3], [0, 2, 1, 3], [0, 1, 3, 2], [0, 3, 1, 2],
        [0, 3, 2, 1], [0, 2, 3, 1], [1, 0, 2, 3], [1, 0, 3, 2],
        [1, 2, 0, 3], [1, 2, 3, 0], [1, 3, 0, 2], [1, 3, 2, 0],
        [2, 0, 1, 3], [2, 0, 3, 1], [2, 1, 0, 3], [2, 1, 3, 0],
        [2, 3, 0, 1], [2, 3, 1, 0], [3, 0, 1, 2], [3, 0, 2, 1],
        [3, 1, 0, 2], [3, 1, 2, 0], [3, 2, 0, 1], [3, 2, 1, 0],
    ], dtype=np.intc),
}

# Signs of the displacements for every run of each irreducible set.  Their
# order is what fixes the numbering of the displacement files, hence the
# tables are explicit.  Note that for order 3 the second component carries
# an otherwise unexpected minus sign, exactly as in the original code:
#
#   isign = (-1)**(n // 2) ; jsign = -(-1)**(n % 2)
#
# whereas for order 4 they are plain bit patterns:
#
#   (-1)**(n // 4), (-1)**(n % 4 // 2), (-1)**(n % 2)
#
# Order 2 needs no such subtlety: the two runs are simply the plus and the
# minus displacement of the single displaced atom.
SIGN_TABLES = {
    2: [(1,), (-1,)],
    3: [(1, -1), (1, 1), (-1, -1), (-1, 1)],
    4: [(1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1), (-1, 1, 1),
        (-1, 1, -1), (-1, -1, 1), (-1, -1, -1)],
}

PREFIX = {2: "2ND", 3: "3RD", 4: "4TH"}

# Number of leading atom indices held fixed by the translational sum rule;
# the remaining N - GROUPING indices of a tuple are summed over:
#
#   N=2, grouping=1 -> sum_j Phi_ij = 0          (complete rule)
#   N=3, grouping=2 -> sum_k Phi_ijk = 0         (complete rule)
#   N=4, grouping=3 -> sum_l Phi_ijkl = 0        (complete rule)
#
# The original thirdorder and fourthorder programs both hard-coded a
# grouping of 2.  For N = 3 that is already the complete rule, but for
# N = 4 it fixes (i, j) and sums over both of the last two atoms:
# sum_{k,l} Phi_ijkl = 0, which is only a double contraction of the
# complete acoustic sum rule.  grouping=2 is still accepted for
# compatibility (see the --grouping option of the command line).
GROUPING = {2: 1, 3: 2, 4: 3}

# The harmonic constants are written in the phonopy FORCE_CONSTANTS layout,
# which is what ShengBTE and phonopy themselves exchange; the anharmonic
# ones use the ShengBTE block layout.
FC_FILENAME = {2: "FORCE_CONSTANTS", 3: "FORCE_CONSTANTS_3RD",
               4: "FORCE_CONSTANTS_4TH"}
VALUE_FORMAT = {2: "{:>22.15f}", 3: "{:>20.10e}", 4: "{:>20.10f}"}
# Threshold below which the entries of the transformation array are set to
# exactly zero.  It differs between the two original implementations.
ZERO_THRESHOLD = {2: 1e-12, 3: 1e-12, 4: 1e-15}
ORDINAL = {2: "second", 3: "third", 4: "fourth"}
TUPLE_NAME = {2: "pair", 3: "triplet", 4: "quartet"}

MAXDENSE = 33554432


def check_order(order):
    if order not in SUPPORTED_ORDERS:
        raise ValueError("unsupported order: {0} (only {1} are "
                         "available)".format(
                             order, ", ".join(str(o)
                                              for o in SUPPORTED_ORDERS)))
    return order


def ncomp(order):
    """Number of Cartesian components of a force constant of this order."""
    return 3 ** order


def nruns_per_tuple(order):
    """Number of DFT runs required by each irreducible tuple."""
    return 2 ** (order - 1)


def fd_denominator(order, disp):
    """
    Denominator of the finite-difference formula for VASP forces (eV/A).

    The displacements are expressed in nm, so every factor of H carries a
    factor of ten.  With n chosen so that we have 2**n sign combinations:
        order=2: 2 * (10 H)**1 == 20 * H
        order=3: 4 * (10 H)**2 == 400 * H**2
        order=4: 8 * (10 H)**3 == 8000 * H**3
    """
    return nruns_per_tuple(order) * (10. * disp) ** (order - 1)


def list_key(order, comps, atoms):
    """
    Build the entry of the irreducible list, following the original
    programs: the tuple is deduplicated over all but the last Cartesian
    component, since the three components of the force already provide the
    missing index.

    The result is the concatenation (atom_0,...,atom_{N-2},
    comp_0,...,comp_{N-2}).
    """
    n = order
    return tuple(atoms[:n - 1]) + tuple(comps[:n - 1])


def displacement_slots(order):
    """
    Positions of the (atom, component) pairs inside an entry of the
    irreducible list, listed in the order in which the original programs
    use them.

    order=2 -> [(0, 1)]           (the single displaced atom)
    order=3 -> [(1, 3), (0, 2)]   (first the second atom/component)
    order=4 -> [(2, 5), (1, 4), (0, 3)]  (descending order again)
    """
    n = order
    return [(t, (n - 1) + t) for t in range(n - 2, -1, -1)]


def decode_components(order, index):
    """Split a base-3 encoded component index into its N digits."""
    return [(index // 3 ** (order - 1 - m)) % 3 for m in range(order)]


def pair_combinations(order):
    """Index pairs among the atoms other than the first one."""
    return list(itertools.combinations(range(1, order), 2))
