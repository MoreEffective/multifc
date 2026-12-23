"""
Basic geometric operations on structures, shared by both orders.

Functions ported from thirdorder_common.py / Fourthorder_common.py.  The
two implementations were identical apart from the code layout; only the
displacement helper has been generalized from "two atoms" and "three
atoms" to an arbitrary number of displaced atoms.
"""

import copy
import itertools
import sys

import numpy as np
import scipy.linalg
import scipy.spatial.distance

from . import backend

# Magnitude of the finite displacements, in nm.  This is the value the
# original thirdorder_vasp.py / Fourthorder_vasp.py hard-coded (H = 1e-3),
# and the value documented as the default of --amplitude.  It must not be
# changed here: the amplitude enters the finite-difference denominator, so
# a different default silently changes every potential produced from these
# displacements.  Use --amplitude to override it per run.
H = 1e-3
SYMPREC = 1e-5  # Tolerance for symmetry search


def gen_SPOSCAR(poscar, na, nb, nc):
    """
    Create a dictionary similar to the first argument but describing a
    supercell.
    """
    nruter = dict()
    nruter["na"] = na
    nruter["nb"] = nb
    nruter["nc"] = nc
    nruter["lattvec"] = np.array(poscar["lattvec"])
    nruter["lattvec"][:, 0] *= na
    nruter["lattvec"][:, 1] *= nb
    nruter["lattvec"][:, 2] *= nc
    nruter["elements"] = copy.copy(poscar["elements"])
    nruter["numbers"] = na * nb * nc * poscar["numbers"]
    nruter["positions"] = np.empty(
        (3, poscar["positions"].shape[1] * na * nb * nc))
    pos = 0
    for pos, (k, j, i, iat) in enumerate(
            itertools.product(
                range(nc), range(nb), range(na),
                range(poscar["positions"].shape[1]))):
        nruter["positions"][:,
                            pos] = (poscar["positions"][:, iat] +
                                    [i, j, k]) / [na, nb, nc]
    nruter["types"] = []
    for i in range(na * nb * nc):
        nruter["types"].extend(poscar["types"])
    return nruter


def calc_dists(sposcar):
    """
    Return the distances between atoms in the supercells, their
    degeneracies and the associated supercell vectors.
    """
    ntot = sposcar["positions"].shape[1]
    posi = np.dot(sposcar["lattvec"], sposcar["positions"])
    d2s = np.empty((27, ntot, ntot))
    for j, (ja, jb, jc) in enumerate(
            itertools.product(range(-1, 2), range(-1, 2), range(-1, 2))):
        posj = np.dot(sposcar["lattvec"],
                      (sposcar["positions"].T + [ja, jb, jc]).T)
        d2s[j, :, :] = scipy.spatial.distance.cdist(posi.T, posj.T,
                                                    "sqeuclidean")
    d2min = d2s.min(axis=0)
    dmin = np.sqrt(d2min)
    degenerate = (np.abs(d2s - d2min) < 1e-4)
    nequi = degenerate.sum(axis=0, dtype=np.intc)
    maxequi = nequi.max()
    shifts = np.empty((ntot, ntot, maxequi))
    sorting = np.argsort(np.logical_not(degenerate), axis=0)
    shifts = np.transpose(sorting[:maxequi, :, :], (1, 2, 0)).astype(np.intc)
    return (dmin, nequi, shifts)


def calc_frange(poscar, sposcar, n, dmin):
    """
    Return the maximum distance between n-th neighbors in the structure.
    """
    natoms = len(poscar["types"])
    core = backend.core()
    if core is not None:
        ntot = len(sposcar["types"])
        val, warned = core.calc_frange_fast(
            int(natoms), int(ntot),
            np.ascontiguousarray(dmin, dtype=np.double).tobytes(), int(n))
        if warned:
            sys.stderr.write(
                "Warning: supercell too small to find n-th neighbours\n")
        return val
    tonth = []
    warned = False
    for i in range(natoms):
        ds = dmin[i, :].tolist()
        ds.sort()
        u = []
        for j in ds:
            for k in u:
                if np.allclose(k, j):
                    break
            else:
                u.append(j)
        try:
            tonth.append(.5 * (u[n] + u[n + 1]))
        except IndexError:
            if not warned:
                sys.stderr.write(
                    "Warning: supercell too small to find n-th neighbours\n")
                warned = True
            tonth.append(1.1 * max(u))
    return max(tonth)


def move_atoms(poscar, pairs):
    """
    Return a copy of poscar where several atoms are displaced at once.

    pairs is a list of (iat, icoord, disp) triples: atom iat is displaced
    by disp nm along its icoord-th Cartesian coordinate.  They are applied
    in the given order, which reproduces both move_two_atoms() (third
    order) and move_three_atoms() (fourth order).
    """
    nruter = copy.deepcopy(poscar)
    for iat, icoord, disp in pairs:
        d = np.zeros(3)
        d[icoord] = disp
        nruter["positions"][:, iat] += scipy.linalg.solve(
            nruter["lattvec"], d)
    return nruter
