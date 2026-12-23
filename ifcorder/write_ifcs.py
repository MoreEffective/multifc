"""
Writing of the complete set of force constants.

The two anharmonic implementations are the same algorithm nested three
(resp. four) times; here the nesting is driven by the order, and the result
is written in the ShengBTE block layout.  The only irreducible difference
between them is the format used for the components: the third-order program
writes them in scientific notation whereas the fourth-order one writes them
in fixed-point notation, and both reference files follow that convention.

The harmonic (second-order) constants are written in the phonopy
FORCE_CONSTANTS layout instead: a single 3x3 block per pair of supercell
atoms.  That is the format phonopy and ShengBTE themselves exchange, and it
is what the second-order reference data set uses.
"""

import io
import itertools

import numpy as np

from . import backend
from .io_vasp import normalization_permutation
from .order import VALUE_FORMAT, check_order, pair_combinations


def _d2cart(a, b):
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2


def write_ifcs(phifull, order, poscar, sposcar, dmin, nequi, shifts, frange,
               filename):
    """
    Write out the full interatomic force constant matrix, taking the force
    cutoff into account.
    """
    check_order(order)
    core = backend.core()
    if core is not None and hasattr(phifull, "data"):
        return _write_ifcs_rust(core, phifull, order, poscar, sposcar, dmin,
                                nequi, shifts, frange, filename)
    if order == 2:
        write_ifcs_phonopy(phifull, sposcar, filename)
        return
    n = order
    natoms = len(poscar["types"])
    ntot = len(sposcar["types"])
    lattvec = sposcar["lattvec"]
    positions = sposcar["positions"]
    value_format = VALUE_FORMAT[order]

    shifts27 = list(
        itertools.product(range(-1, 2), range(-1, 2), range(-1, 2)))
    frange2 = frange * frange

    nblocks = 0
    f = io.StringIO()
    for i0 in range(natoms):
        cand = [k for k in range(ntot) if dmin[i0, k] < frange]
        for combo in itertools.product(cand, repeat=n - 1):
            tuple_ = (i0,) + combo
            shiftsets = []
            for atom in tuple_[1:]:
                m = int(nequi[i0, atom])
                shiftsets.append([shifts27[s] for s in shifts[i0, atom, :m]])
            d2min = np.inf
            best = None
            for combo_shifts in itertools.product(*shiftsets):
                cars = [
                    np.dot(lattvec, np.array(shift, dtype=np.double) +
                           positions[:, atom])
                    for shift, atom in zip(combo_shifts, tuple_[1:])
                ]
                d2 = 0.
                for p, q in pair_combinations(n):
                    d2 = max(d2, _d2cart(cars[p - 1], cars[q - 1]))
                if d2 < d2min:
                    best = combo_shifts
                    d2min = d2
            if d2min >= frange2:
                continue
            nblocks += 1
            atom_indices = (i0,) + tuple(atom % natoms for atom in
                                         tuple_[1:])
            rvecs = []
            for m, atom in enumerate(tuple_[1:]):
                origin = positions[:, atom_indices[m + 1]]
                rvecs.append(
                    np.dot(lattvec,
                           np.array(best[m], dtype=np.double) +
                           positions[:, atom] - origin))
            f.write("\n")
            f.write("{:>5}\n".format(nblocks))
            for rvec in rvecs:
                f.write(
                    "{0[0]:>15.10e} {0[1]:>15.10e} {0[2]:>15.10e}\n".format(
                        list(10. * rvec)))
            f.write("{0}\n".format(
                " ".join("{:>6d}".format(i + 1) for i in atom_indices)))
            for comps in itertools.product(range(3), repeat=n):
                value = phifull.get(tuple_, comps)
                f.write("{0} {1}\n".format(
                    " ".join("{:>2d}".format(c + 1) for c in comps),
                    value_format.format(value)))
    with open(filename, "w") as ffinal:
        ffinal.write("{:>5}\n".format(nblocks))
        ffinal.write(f.getvalue())
    f.close()


def write_ifcs_phonopy(phifull, sposcar, filename):
    """
    Write the harmonic force constants in the phonopy FORCE_CONSTANTS
    layout: the two atom counts, then one 3x3 block per (force atom,
    displaced atom) pair of the supercell.

    Two things happen between the reconstruction and the file.  The pairs
    are listed in the atom order of the displaced POSCAR files -- the
    normalized order that phonopy and ShengBTE use -- whereas the
    reconstruction works in the internal order of gen_SPOSCAR, so the
    indices go through normalization_permutation().  And the wedge anchors
    the pairs on the atoms of the unit cell, so the block of an arbitrary
    pair is taken from that pair translated back to the cell of its first
    atom, which is the periodic image the supercell repeats.  Pairs the
    reconstruction left untouched -- those further apart than the cutoff --
    are written as zeros, which is what an absent interaction means.
    """
    ntot = len(sposcar["types"])
    na, nb, nc = sposcar["na"], sposcar["nb"], sposcar["nc"]
    natoms = ntot // (na * nb * nc)
    order2internal = normalization_permutation(sposcar)

    def cell_and_basis(index):
        """Split an internal supercell index into cell and basis atom."""
        basis = index % natoms
        rest = index // natoms
        i = rest % na
        rest //= na
        j = rest % nb
        rest //= nb
        return basis, i, j, rest % nc

    def translate(index, di, dj, dk):
        """Internal index of the atom shifted by a lattice translation."""
        basis, i, j, k = cell_and_basis(index)
        return ((((k + dk) % nc) * nb + (j + dj) % nb) * na
                + (i + di) % na) * natoms + basis

    def block_of(first, second):
        basis, i, j, k = cell_and_basis(first)
        return phifull.data.get((basis, translate(second, -i, -j, -k)))

    block_format = "{0:>22.15f}"
    zero_row = block_format.format(0.) * 3

    lines = ["{0:>4d} {1:>4d}".format(ntot, ntot)]
    for i in range(ntot):
        first = order2internal[i]
        for j in range(ntot):
            lines.append("{0} {1}".format(i + 1, j + 1))
            block = block_of(first, order2internal[j])
            if block is None:
                lines.extend([zero_row] * 3)
                continue
            for a in range(3):
                # The `+ 0.` turns a negative zero into a plain one, so
                # that the file never carries a spurious minus sign.
                lines.append("".join(block_format.format(block[a, b] + 0.)
                                     for b in range(3)))

    with open(filename, "w") as f:
        f.write("\n".join(lines) + "\n")


def _write_ifcs_rust(core, phifull, order, poscar, sposcar, dmin, nequi,
                     shifts, frange, filename):
    """Write the constants through the Rust formatter (byte identical)."""
    n = order
    nc = 3 ** n
    data = phifull.data
    nkeys = len(data)
    keys = np.empty((n, nkeys), dtype=np.intc)
    vals = np.empty((nkeys, nc), dtype=np.double)
    for i, (key, block) in enumerate(data.items()):
        for a in range(n):
            keys[a, i] = key[a]
        vals[i, :] = block.reshape(-1)
    shifts_arr = np.ascontiguousarray(shifts, dtype=np.intc)
    core.write_ifcs_file(
        int(n), int(len(poscar["types"])), int(len(sposcar["types"])),
        int(sposcar["na"]), int(sposcar["nb"]), int(sposcar["nc"]),
        np.ascontiguousarray(sposcar["lattvec"], dtype=np.double).tobytes(),
        np.ascontiguousarray(sposcar["positions"].T,
                             dtype=np.double).tobytes(),
        np.ascontiguousarray(dmin, dtype=np.double).tobytes(),
        np.ascontiguousarray(nequi, dtype=np.intc).tobytes(),
        shifts_arr.tobytes(),
        int(shifts_arr.shape[2]),
        float(frange),
        np.ascontiguousarray(keys, dtype=np.intc).tobytes(),
        np.ascontiguousarray(vals, dtype=np.double).tobytes(),
        filename,
    )
