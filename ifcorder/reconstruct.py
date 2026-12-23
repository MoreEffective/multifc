"""
Reconstruction of the complete set of force constants from the
irreducible set, for either order.

The original programs stored the complete tensor in a dense array of
shape (3,)*N + (natoms, ntot, ..., ntot).  For the fourth order and a
supercell of 432 atoms that array would need about 105 GB of memory.
Since only the tuples covered by the wedge are ever written with a
nonzero value, here the tensor is kept as a dictionary whose keys are the
atom tuples and whose values hold the 27 (or 81) Cartesian components.
A missing key means zero, exactly like an untouched entry of the dense
array, so the results are unchanged.

Two assembly implementations are provided.  The pure Python one below
is the reference.  When the Rust extension is available the scalar loops
that build the linear system run in Rust instead (`_assemble_rust`),
in the very same order, while the solver and the final matrix-vector
products stay in numpy/scipy, so the force constants are bit-for-bit
unchanged.
"""

import itertools

import numpy as np
import scipy.sparse
import scipy.sparse.linalg

from . import backend
from .order import GROUPING, MAXDENSE, decode_components


class IFCStore:
    """Sparse replacement of the dense anharmonic force constant tensor."""

    def __init__(self, order):
        self.order = order
        self.data = {}

    def block(self, key):
        """Return the component block of a tuple, creating it if needed."""
        block = self.data.get(key)
        if block is None:
            block = np.zeros((3,) * self.order, dtype=np.double)
            self.data[key] = block
        return block

    def get(self, key, components):
        """Value of one component of one tuple (zero when absent)."""
        block = self.data.get(key)
        if block is None:
            return 0.
        return float(block[components])


def _assemble_python(phipart, wedge, irlist, grouping, nlist, ntotalindependent,
                     naccumindependent):
    """Pure Python assembly of the coefficient matrix and aphilist."""
    n = wedge.order
    nc = wedge.ncomp
    natoms = wedge._natoms
    ntot = wedge._ntot

    # Scatter the finite-difference values.  As in the original, they are
    # broadcast over the index of the last atom of the tuple.
    scattered = IFCStore(n)
    for ii, entry in enumerate(irlist):
        head_atoms = entry[:n - 1]
        head_comps = entry[n - 1:2 * (n - 1)]
        column = phipart[:, ii, :]
        for last in range(ntot):
            key = tuple(head_atoms) + (last,)
            block = scattered.block(key)
            for o in range(3):
                block[tuple(head_comps) + (o,)] = column[o, last]

    # Extract the values of the independent components.
    philist = []
    for ix in range(nlist):
        key = tuple(int(wedge.llist[a, ix]) for a in range(n))
        block = scattered.data.get(key)
        for jb in range(int(wedge.nindependentbasis[ix])):
            comps = tuple(
                decode_components(n, int(wedge.independentbasis[jb, ix])))
            philist.append(0. if block is None else float(block[comps]))
    aphilist = np.array(philist, dtype=np.double)

    # The sum rule sums each tuple over its last n - grouping atom indices
    # while holding the first `grouping` fixed:
    #
    #   grouping = 1 -> fix i0, sum over the remaining n - 1 indices
    #   grouping = 2 -> fix (i0, i1), sum over the remaining n - 2 indices
    #   grouping = n - 1 -> fix all but the last atom, sum over it
    #
    # For n = 3 the default grouping of 2 is the complete acoustic sum rule
    # sum_k Phi_ijk = 0.  For n = 4 the default of 3 gives sum_l Phi_ijkl
    # = 0, whereas the original fourthorder program used grouping = 2
    # (sum over both k and l), which is only a double contraction of it.
    # The groups are visited in ascending order, which is the order of the
    # original nested loops.
    ncols = natoms * ntot ** (grouping - 1) * nc

    by_prefix = {}
    for tup, (ix, jimage) in wedge.tuple_to_class.items():
        by_prefix.setdefault(tup[:grouping], []).append(
            (tup[grouping:], ix, jimage))
    for values in by_prefix.values():
        values.sort()

    nrows = ntotalindependent
    if nrows * ncols <= MAXDENSE:
        print("- Storing the coefficients in a dense matrix")
        aa = np.zeros((nrows, ncols), dtype=np.double)
        colindex = 0
        for i0 in range(natoms):
            for tail in itertools.product(range(ntot),
                                          repeat=grouping - 1):
                leading = (i0,) + tail
                entries = by_prefix.get(leading)
                if entries is None:
                    colindex += nc
                    continue
                for tribasisindex in range(nc):
                    for _rest, ix, jimage in entries:
                        first = int(naccumindependent[ix])
                        for ss in range(first,
                                        int(naccumindependent[ix + 1])):
                            tt = ss - first
                            aa[ss, colindex] += wedge.transformationarray[
                                tribasisindex, tt, jimage, ix]
                    colindex += 1
    else:
        print("- Storing the coefficients in a sparse matrix")
        rowidx = []
        colidx = []
        values = []
        colindex = 0
        for i0 in range(natoms):
            for tail in itertools.product(range(ntot),
                                          repeat=grouping - 1):
                leading = (i0,) + tail
                entries = by_prefix.get(leading)
                if entries is None:
                    colindex += nc
                    continue
                for tribasisindex in range(nc):
                    for _rest, ix, jimage in entries:
                        first = int(naccumindependent[ix])
                        for ss in range(first,
                                        int(naccumindependent[ix + 1])):
                            tt = ss - first
                            rowidx.append(ss)
                            colidx.append(colindex)
                            values.append(wedge.transformationarray[
                                tribasisindex, tt, jimage, ix])
                    colindex += 1
        print("- \t Density: {0:.2g}%".format(100. * len(values) /
                                              float(nrows * ncols)))
        aa = scipy.sparse.coo_matrix((values, (rowidx, colidx)),
                                     (nrows, ncols)).tocsr()
    return aa, aphilist


def _assemble_rust(core, phipart, wedge, irlist, grouping, n, nlist,
                   ntotalindependent):
    """Assembly through the Rust extension (same values, same order)."""
    ntot = wedge._ntot
    natoms = wedge._natoms
    entries = np.ascontiguousarray(np.asarray(irlist, dtype=np.intc))
    nirred = int(entries.shape[0])
    res = core.reconstruct_assemble(
        int(n), int(natoms), int(ntot), int(grouping),
        int(ntotalindependent), nirred,
        int(wedge.nequi.max()) if nlist else 0, int(nlist),
        np.ascontiguousarray(phipart, dtype=np.double).tobytes(),
        entries.tobytes(),
        np.ascontiguousarray(wedge.llist, dtype=np.intc).tobytes(),
        np.ascontiguousarray(wedge.nindependentbasis, dtype=np.intc).tobytes(),
        np.ascontiguousarray(wedge.independentbasis, dtype=np.intc).tobytes(),
        np.ascontiguousarray(wedge._trans_flat, dtype=np.double).tobytes(),
        np.ascontiguousarray(wedge._trans_off, dtype=np.int64).tobytes(),
        np.ascontiguousarray(wedge.nequi, dtype=np.intc).tobytes(),
        np.ascontiguousarray(wedge._keys_i32, dtype=np.intc).tobytes(),
        np.ascontiguousarray(wedge._vals_i32, dtype=np.intc).tobytes(),
    )
    nrows = int(res["nrows"])
    ncols = int(res["ncols"])
    aphilist = np.frombuffer(res["aphilist"], dtype=np.double).copy()
    if res["dense"]:
        print("- Storing the coefficients in a dense matrix")
        aa = np.frombuffer(res["aa"], dtype=np.double).reshape(
            nrows, ncols).copy()
    else:
        print("- Storing the coefficients in a sparse matrix")
        rowidx = np.frombuffer(res["rowidx"], dtype=np.intc)
        colidx = np.frombuffer(res["colidx"], dtype=np.intc)
        values = np.frombuffer(res["values"], dtype=np.double)
        print("- \t Density: {0:.2g}%".format(
            100. * values.size / float(nrows * ncols)))
        # scipy converts read-only buffers internally when needed.
        aa = scipy.sparse.coo_matrix(
            (values, (rowidx, colidx)), (nrows, ncols)).tocsr()
    return aa, aphilist


def _solve_g3_rust(core, phipart, wedge, irlist, grouping, n, nlist,
                   ntotalindependent):
    """Compressed-CSC assembly + LSQR entirely in Rust (grouping=3)."""
    ntot = wedge._ntot
    natoms = wedge._natoms
    entries = np.ascontiguousarray(np.asarray(irlist, dtype=np.intc))
    nirred = int(entries.shape[0])
    res = core.reconstruct_solve_g3(
        int(n), int(natoms), int(ntot), int(grouping),
        int(ntotalindependent), nirred,
        int(wedge.nequi.max()) if nlist else 0, int(nlist),
        1e-6, 1e-6, 1e8,
        np.ascontiguousarray(phipart, dtype=np.double).tobytes(),
        entries.tobytes(),
        np.ascontiguousarray(wedge.llist, dtype=np.intc).tobytes(),
        np.ascontiguousarray(wedge.nindependentbasis, dtype=np.intc).tobytes(),
        np.ascontiguousarray(wedge.independentbasis, dtype=np.intc).tobytes(),
        np.ascontiguousarray(wedge._trans_flat, dtype=np.double).tobytes(),
        np.ascontiguousarray(wedge._trans_off, dtype=np.int64).tobytes(),
        np.ascontiguousarray(wedge.nequi, dtype=np.intc).tobytes(),
        np.ascontiguousarray(wedge._keys_i32, dtype=np.intc).tobytes(),
        np.ascontiguousarray(wedge._vals_i32, dtype=np.intc).tobytes(),
    )
    nrows = int(res["nrows"])
    ncols = int(res["ncols"])
    nnz = int(res["nnz"])
    nactive = int(res["nactive"])
    print("- Storing the coefficients in a sparse matrix")
    print("- \t Density: {0:.2g}%".format(100. * nnz / float(nrows * ncols)))
    print("- LSQR (compressed CSC): istop={0} itn={1} active columns {2}/{3}"
          .format(int(res["istop"]), int(res["itn"]), nactive, ncols))
    return np.frombuffer(res["aphilist"], dtype=np.double).copy()


def reconstruct_ifcs(phipart, wedge, irlist, poscar, sposcar, grouping=None):
    """
    Recover the full IFC set from the irreducible set of force constants
    and the information contained in a wedge object.

    `grouping` is the number of leading atom indices held fixed by the
    translational sum rule; see ifcorder.order.GROUPING.  When omitted it
    defaults to the complete rule for the order of the wedge.
    """
    n = wedge.order
    nc = wedge.ncomp
    nlist = wedge.nlist
    natoms = len(poscar["types"])
    ntot = len(sposcar["types"])
    if grouping is None:
        grouping = GROUPING[n]
    grouping = int(grouping)
    if not 1 <= grouping <= n - 1:
        raise ValueError("grouping must be between 1 and {0} for order {1}, "
                         "got {2}".format(n - 1, n, grouping))

    naccumindependent = np.insert(
        np.cumsum(wedge.nindependentbasis[:nlist], dtype=np.intc), 0,
        np.zeros(1, dtype=np.intc))
    ntotalindependent = int(naccumindependent[-1])

    # The assembly helpers need the supercell sizes; the wedge object
    # stores them as private attributes so both paths know them.
    wedge._natoms = natoms
    wedge._ntot = ntot

    core = backend.core()
    have_trans = hasattr(wedge, "_trans_flat")
    ncols = natoms * ntot ** (grouping - 1) * nc
    solved = False
    if (core is not None and have_trans and n >= 3 and grouping > 1
            and ntotalindependent * ncols > MAXDENSE and ncols >= 1000000):
        # Huge sparse system (the fourth-order / grouping=3 reference):
        # the compressed CSC and the LSQR solver both run in Rust.
        aphilist = _solve_g3_rust(core, phipart, wedge, irlist, grouping,
                                  n, nlist, ntotalindependent)
        solved = True
        aa = None
    elif core is not None and have_trans:
        aa, aphilist = _assemble_rust(core, phipart, wedge, irlist, grouping,
                                      n, nlist, ntotalindependent)
    else:
        aa, aphilist = _assemble_python(phipart, wedge, irlist, grouping,
                                        nlist, ntotalindependent,
                                        naccumindependent)

    if solved:
        pass
    elif n == 2:
        # Translational invariance, sum_j Phi_ij = 0, written as a linear
        # constraint on the independent components: aa.T @ aphilist is its
        # residual, and the correction of smallest norm is the projection
        # of the coefficients onto the constraint surface.
        #
        # The least-squares compensation used for the anharmonic orders is
        # deliberately not reused here.  It solves a system with nrows
        # equations in ncols unknowns, which for a triplet and a quartet is
        # so large (ncols >= natoms * ntot * 27) that scipy stops the solve
        # early and the correction stays a small perturbation.  For a pair
        # the same system has only natoms * 9 unknowns and is solved
        # outright, and the correction it returns is almost exactly
        # -aphilist -- it erases the constants instead of adjusting them.
        aa = aa.toarray() if scipy.sparse.issparse(aa) else aa
        residual = aa.T.dot(aphilist)
        gram = aa.T.dot(aa)
        aphilist = aphilist - aa.dot(
            np.linalg.lstsq(gram, residual, rcond=None)[0])
    else:
        # Restore the translational invariance of the whole set through a
        # least-squares compensation, exactly as in the original code.
        diag = scipy.sparse.spdiags(aphilist, [0,], aphilist.size,
                                    aphilist.size, format="csr")
        bbs = diag.dot(aa)
        ones = np.ones_like(aphilist)
        multiplier = -scipy.sparse.linalg.lsqr(bbs, ones)[0]
        compensation = diag.dot(bbs.dot(multiplier))
        aphilist = aphilist + compensation

    # Build the final, full set of IFCs.
    phifull = IFCStore(n)
    trans_slices = getattr(wedge, "_trans_slices", None)
    for ix in range(nlist):
        nind = int(wedge.nindependentbasis[ix])
        base = int(naccumindependent[ix])
        neq = int(wedge.nequi[ix])
        if trans_slices is not None:
            trans = trans_slices[ix]
        else:
            trans = wedge.transformationarray[:, :nind, :neq, ix]
        phivec = aphilist[base:base + nind]
        for jimage in range(neq):
            key = tuple(
                int(wedge.allequilist[a, jimage, ix]) for a in range(n))
            block = phifull.block(key)
            # Every tuple belongs to exactly one class and one image slot,
            # so this block starts from zero and can simply be filled.
            block.reshape(-1)[:] = np.dot(trans[:, :, jimage], phivec)
    return phifull
