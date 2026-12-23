"""
Reduction of the atom tuples to an irreducible set ("wedge"), generalized
to tuples of N atoms.

This replaces both Wedge classes of the original programs.  Everything
that changes with N comes from ifcorder.order, and the two remaining
genuinely order-specific pieces are the enumeration of the tuple indices
(generalized with itertools.product over the very same candidate lists)
and the criterion used to decide whether some choice of periodic images
brings all pairs of a tuple within the interaction range.  The latter is
reproduced verbatim for each order, including the peculiar behavior of the
fourth-order original (see below), because changing it changes which
tuples belong to the wedge and hence every downstream result.
"""

import itertools

import numpy as np

from . import backend
from .numeric import gaussian, id2ind, ind2id, tuples_are_equal
from .order import (PERMUTATIONS, ZERO_THRESHOLD, check_order, decode_components,
                    ncomp)


def _d2cart(a, b):
    """Squared distance between two Cartesian vectors."""
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2


class Wedge:
    """
    Objects of this class allow the user to extract irreducible sets
    of force constants and to reconstruct the full IFC matrix from them,
    for tuples of either three or four atoms.
    """

    def __init__(self, poscar, sposcar, symops, dmin, nequis, shifts, frange,
                 order):
        check_order(order)
        self.poscar = poscar
        self.sposcar = sposcar
        self.symops = symops
        self.dmin = dmin
        self.nequis = nequis
        self.shifts = shifts
        self.frange = frange
        self.order = order
        self.ncomp = ncomp(order)
        self.permutations = PERMUTATIONS[order]
        self.nperm = int(self.permutations.shape[0])
        self.zero_threshold = ZERO_THRESHOLD[order]
        self._reduce()

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _rot_matrices(self, orth):
        """
        Rotation matrices for the N-th derivatives, built exactly like the
        original nested loop, only vectorized over the whole block.

        rot[iperm, isym, indexprime, index] is the product of the N entries
        of the Cartesian rotation matrix selected by the permutation; the
        product is accumulated left to right, i.e. exactly as in the
        original sources.
        """
        nperm = self.nperm
        nsym = self.symops.nsyms
        nc = self.ncomp
        n = self.order
        rot = np.empty((nperm, nsym, nc, nc), dtype=np.double)
        for iperm in range(nperm):
            perm = self.permutations[iperm]
            for isym in range(nsym):
                acc = np.ones((1,) * (2 * n), dtype=np.double)
                for r in range(n):
                    shape = [1] * (2 * n)
                    shape[r] = 3
                    shape[n + perm[r]] = 3
                    acc = acc * orth[:, :, isym].reshape(shape)
                rot[iperm, isym] = acc.reshape(nc, nc)
        return rot

    def _image_positions(self, cache, i0, atom):
        """
        Cartesian positions of the periodic images of the supercell atom
        "atom", using the shift set associated with the pair (i0, atom).
        """
        key = atom
        values = cache.get(key)
        if values is None:
            n = self.nequis[i0, atom]
            shiftset = self.shifts[i0, atom, :n]
            lattvec = self.sposcar["lattvec"]
            shifts27 = np.array(
                list(itertools.product(range(-1, 2), range(-1, 2),
                                       range(-1, 2))), dtype=np.intc)
            selected = shifts27[shiftset]
            values = (np.dot(lattvec, self.sposcar["positions"][:, atom]) +
                      np.dot(selected, lattvec.T))
            cache[key] = values
        return values

    def _within_range(self, tuple_, cache):
        """
        True if some choice of periodic images brings every pair of atoms
        of tuple_ within the interaction range.

        Order 2 carries a single displaced atom, so there is no second pair
        to bring into range: the cutoff only enters through the candidate
        list in _reduce(), which already keeps the atoms within frange of
        the first one.

        Order 3 follows straightforwardly: the minimum distance between the
        images of the second and third atom must be below the cutoff.

        Order 4 reproduces the behavior of Fourthorder_core.pyx verbatim,
        including the fact that the innermost loop only overwrites one of
        the Cartesian positions and that one of the "continue" statements
        sits one level further out than the accumulation it guards.  This
        is not a mistake to be corrected here: the reference data sets were
        produced with exactly this criterion, and every tuple that enters
        the wedge depends on it.
        """
        i0 = tuple_[0]
        frange2 = self.frange * self.frange
        if self.order == 2:
            return True
        if self.order == 3:
            car2 = self._image_positions(cache, i0, tuple_[1])
            car3 = self._image_positions(cache, i0, tuple_[2])
            d2 = ((car2[:, None, :] - car3[None, :, :]) ** 2).sum(axis=-1)
            return float(d2.min()) < frange2
        car2 = self._image_positions(cache, i0, tuple_[1])
        car3 = self._image_positions(cache, i0, tuple_[2])
        car4 = self._image_positions(cache, i0, tuple_[3])
        d2_min1 = np.inf
        d2_min2 = np.inf
        d2_min3 = np.inf
        for iaux in range(car2.shape[0]):
            p2 = car2[iaux]
            for jaux in range(car3.shape[0]):
                p3 = car3[jaux]
                # The original innermost loop only assigns this value, so
                # only the last image is ever used.
                p4 = car4[car4.shape[0] - 1]
                d2_min3 = min(d2_min3, _d2cart(p4, p3))
            if d2_min3 > frange2:
                continue
            d2_min2 = min(d2_min2, _d2cart(p4, p2))
            d2_min1 = min(d2_min1, _d2cart(p3, p2))
        if d2_min1 >= frange2:
            return False
        if d2_min2 >= frange2:
            return False
        return True

    # ------------------------------------------------------------------
    # the reduction itself
    # ------------------------------------------------------------------
    def _reduce(self):
        core = backend.core()
        if core is not None:
            self._reduce_rust(core)
            return
        n = self.order
        nc = self.ncomp
        nsym = self.symops.nsyms
        natoms = len(self.poscar["types"])
        ntot = len(self.sposcar["types"])
        ngrid = np.array([self.sposcar["na"], self.sposcar["nb"],
                          self.sposcar["nc"]], dtype=np.intc)
        orth = np.transpose(self.symops.crotations, (1, 2, 0))
        id_equi = self.symops.map_supercell(self.sposcar)
        ind_cell, ind_species = id2ind(ngrid, natoms)

        rot = self._rot_matrices(orth)
        rot2 = rot.copy()
        nonzero = np.zeros((self.nperm, nsym, nc), dtype=np.intc)
        for iperm in range(self.nperm):
            for isym in range(nsym):
                for index in range(nc):
                    rot2[iperm, isym, index, index] -= 1.
                    for j in range(nc):
                        if abs(rot2[iperm, isym, index, j]) > 1e-12:
                            nonzero[iperm, isym, index] = 1
                        else:
                            rot2[iperm, isym, index, j] = 0.

        llist = []
        equi = []
        nindependentbasis = []
        independentbasis = []
        transformation = []
        tuple_to_class = {}
        allseen = set()

        for i0 in range(natoms):
            cand = [k for k in range(ntot) if self.dmin[i0, k] < self.frange]
            cache = {}
            for combo in itertools.product(cand, repeat=n - 1):
                tuple_ = (i0,) + combo
                if not self._within_range(tuple_, cache):
                    continue
                if tuple_ in allseen:
                    continue
                # This point is only reached if the tuple is not equivalent
                # to any of the tuples already considered, including
                # permutations and symmetries.
                ix = len(llist)
                llist.append(tuple_)
                equilist = []
                equilist_set = set()
                rows = []
                nnonzero = 0
                for iperm in range(self.nperm):
                    perm = self.permutations[iperm]
                    tuple_perm = tuple(tuple_[perm[m]] for m in range(n))
                    for isym in range(nsym):
                        images = [int(id_equi[isym, t]) for t in tuple_perm]
                        vecs = [ind_cell[:, im] for im in images]
                        tuple_sym = tuple(images)
                        if not (vecs[0][0] == vecs[0][1] == vecs[0][2] == 0):
                            v0 = vecs[0]
                            rest = [(v - v0) % ngrid for v in vecs[1:]]
                            species = [ind_species[im] for im in images]
                            zero = np.zeros(3, dtype=np.intc)
                            tuple_sym = (ind2id(zero, species[0], ngrid,
                                                natoms),)
                            tuple_sym += tuple(
                                ind2id(rest[m], species[m + 1], ngrid, natoms)
                                for m in range(n - 1))
                        if ((iperm == 0 and isym == 0)
                                or not (tuples_are_equal(tuple_sym, tuple_)
                                        or tuple_sym in equilist_set)):
                            equilist.append(tuple_sym)
                            equilist_set.add(tuple_sym)
                            allseen.add(tuple_sym)
                            tuple_to_class[tuple_sym] = (ix, len(equilist) - 1)
                            if ix == len(transformation):
                                transformation.append([])
                            transformation[ix].append(rot[iperm, isym])
                        if tuples_are_equal(tuple_sym, tuple_):
                            for index in range(nc):
                                if nonzero[iperm, isym, index]:
                                    rows.append(rot2[iperm, isym, index])
                                    nnonzero += 1
                coeffi = np.zeros((max(nnonzero, nc), nc), dtype=np.double)
                for iaux in range(nnonzero):
                    coeffi[iaux] = rows[iaux]
                b, independent = gaussian(coeffi)
                nindependentbasis.append(int(independent.shape[0]))
                independentbasis.append([int(v) for v in independent])
                equi.append(equilist)
                # The transformation array of this class can be built right
                # away: its entries do not depend on any other class.
                aux = b[:, :len(independent)]
                result = np.empty((nc, len(independent), len(equilist)),
                                  dtype=np.double)
                for jimage in range(len(equilist)):
                    result[:, :, jimage] = np.dot(transformation[ix][jimage],
                                                  aux)
                if not hasattr(self, "_trans_slices"):
                    self._trans_slices = []
                self._trans_slices.append(result)

        self.nlist = len(llist)
        self.nequi = np.array([len(e) for e in equi], dtype=np.intc)
        maxnequi = int(max(self.nequi)) if self.nlist else 0
        maxindep = max(nindependentbasis) if self.nlist else 0
        self.llist = np.full((n, self.nlist), -1, dtype=np.intc)
        self.allequilist = np.full((n, maxnequi, self.nlist), -1,
                                   dtype=np.intc)
        for ix in range(self.nlist):
            for a in range(n):
                self.llist[a, ix] = llist[ix][a]
            for jimage, t in enumerate(equi[ix]):
                for a in range(n):
                    self.allequilist[a, jimage, ix] = t[a]
        self.nindependentbasis = np.array(nindependentbasis, dtype=np.intc)
        self.independentbasis = np.zeros((maxindep, self.nlist),
                                         dtype=np.intc)
        for ix in range(self.nlist):
            for jb in range(nindependentbasis[ix]):
                self.independentbasis[jb, ix] = independentbasis[ix][jb]
        self.transformationarray = np.zeros(
            (nc, maxindep, maxnequi, self.nlist), dtype=np.double)
        for ix in range(self.nlist):
            result = self._trans_slices[ix]
            nind = int(result.shape[1])
            self.transformationarray[:, :nind, :self.nequi[ix], ix] = result
        np.place(self.transformationarray,
                 np.abs(self.transformationarray) < self.zero_threshold, 0.)
        del self._trans_slices
        self.tuple_to_class = tuple_to_class

    def _reduce_rust(self, core):
        """
        Fast path of _reduce(): the reduction runs in the Rust extension.

        Every integer table is returned bit-for-bit identical to _reduce().
        Only the per-class products np.dot(transformation, aux) are still
        evaluated here, with the same calls as the pure Python loop, so
        that the rounding of the platform BLAS (which fixes the last
        digits of the force constants) is preserved.  The transformation
        slices are kept compact (`_trans_flat` and `_trans_off`) instead
        of being scattered into the mostly-zero dense array used by the
        pure Python path; the fast reconstruct path consumes them in this
        compact form.
        """
        n = self.order
        nc = self.ncomp
        nsyms = self.symops.nsyms
        natoms = len(self.poscar["types"])
        sposcar = self.sposcar
        ntot = len(sposcar["types"])
        shifts = np.ascontiguousarray(self.shifts, dtype=np.intc)
        maxequi_in = int(shifts.shape[2])
        res = core.build_wedge(
            int(n), int(natoms), int(ntot),
            int(sposcar["na"]), int(sposcar["nb"]), int(sposcar["nc"]),
            np.ascontiguousarray(self.poscar["lattvec"], dtype=np.double).tobytes(),
            np.ascontiguousarray(self.poscar["positions"].T, dtype=np.double).tobytes(),
            np.ascontiguousarray(sposcar["lattvec"], dtype=np.double).tobytes(),
            np.ascontiguousarray(sposcar["positions"].T, dtype=np.double).tobytes(),
            int(nsyms),
            np.ascontiguousarray(self.symops.crotations, dtype=np.double).tobytes(),
            np.ascontiguousarray(self.symops.ctranslations, dtype=np.double).tobytes(),
            np.ascontiguousarray(self.dmin, dtype=np.double).tobytes(),
            np.ascontiguousarray(self.nequis, dtype=np.intc).tobytes(),
            shifts.tobytes(),
            maxequi_in,
            float(self.frange),
            True,
        )
        nlist = int(res["nlist"])
        maxnequi = int(res["maxnequi"])
        maxindep = int(res["maxindep"])
        self.nlist = nlist
        self.llist = np.frombuffer(res["llist"], dtype=np.intc).reshape(
            n, nlist).copy()
        self.allequilist = np.frombuffer(
            res["allequilist"], dtype=np.intc).reshape(
                n, maxnequi, nlist).copy()
        self.nequi = np.frombuffer(res["nequi"], dtype=np.intc).reshape(
            nlist).copy()
        self.nindependentbasis = np.frombuffer(
            res["nindependentbasis"], dtype=np.intc).reshape(nlist).copy()
        self.independentbasis = np.frombuffer(
            res["independentbasis"], dtype=np.intc).reshape(
                maxindep, nlist).copy()
        keys = np.frombuffer(res["keys"], dtype=np.intc).reshape(n, -1).copy()
        vals = np.frombuffer(res["vals"], dtype=np.intc).reshape(2, -1).copy()
        nkeys = keys.shape[1]
        tuple_to_class = {}
        for k in range(nkeys):
            tup = tuple(int(keys[a, k]) for a in range(n))
            tuple_to_class[tup] = (int(vals[0, k]), int(vals[1, k]))
        self.tuple_to_class = tuple_to_class
        # Compact tables kept for the Rust fast paths.
        self._keys_i32 = keys
        self._vals_i32 = vals

        aux = np.frombuffer(res["aux"], dtype=np.double)
        aux_off = np.frombuffer(res["aux_off"], dtype=np.int64)
        hmat = np.frombuffer(res["h"], dtype=np.double).reshape(-1, nc, nc)
        h_off = np.frombuffer(res["h_off"], dtype=np.int64)
        nind_arr = self.nindependentbasis
        neq_arr = self.nequi
        sizes = []
        for ix in range(nlist):
            sizes.append(int(nc) * int(nind_arr[ix]) * int(neq_arr[ix]))
        flat = np.empty(int(sum(sizes)), dtype=np.double)
        off = np.zeros(nlist + 1, dtype=np.int64)
        views = []
        cur = 0
        for ix in range(nlist):
            nind = int(nind_arr[ix])
            neq = int(neq_arr[ix])
            size = sizes[ix]
            off[ix] = cur
            view = flat[cur:cur + size].reshape(nc, nind, neq)
            aux_i = aux[aux_off[ix]:aux_off[ix + 1]].reshape(nc, nind)
            h0 = int(h_off[ix])
            for jimage in range(neq):
                view[:, :, jimage] = np.dot(hmat[h0 + jimage], aux_i)
            # Thresholding the slice is equivalent to thresholding the
            # dense array afterwards: untouched entries are exactly zero.
            np.place(view, np.abs(view) < self.zero_threshold, 0.)
            views.append(view)
            cur += size
        off[nlist] = cur
        self._trans_flat = flat
        self._trans_off = off
        self._trans_slices = views

    # ------------------------------------------------------------------
    def build_list(self):
        """
        Build the list of irreducible displacements from the results of the
        reduction.

        Each entry is the concatenation of the first N-1 atom indices and
        the first N-1 Cartesian components of an independent IFC; the last
        component is dropped on purpose, since the three components of the
        force already provide it.
        """
        n = self.order
        nruter = []
        seen = set()
        for ix in range(self.nlist):
            atoms = [int(self.llist[a, ix]) for a in range(n)]
            for jb in range(int(self.nindependentbasis[ix])):
                comps = decode_components(n,
                                          int(self.independentbasis[jb, ix]))
                entry = tuple(atoms[:n - 1]) + tuple(comps[:n - 1])
                if entry not in seen:
                    seen.add(entry)
                    nruter.append(entry)
        return nruter


def wedge_irreducible_list(core, poscar, sposcar, symops, dmin, nequis,
                           shifts, frange, order):
    """
    Irreducible displacement list of `Wedge.build_list()` without
    building the wedge tables (used by `sow`, which needs nothing else).
    """
    n = int(order)
    natoms = int(len(poscar["types"]))
    ntot = int(len(sposcar["types"]))
    shifts = np.ascontiguousarray(shifts, dtype=np.intc)
    res = core.build_wedge(
        n, natoms, ntot,
        int(sposcar["na"]), int(sposcar["nb"]), int(sposcar["nc"]),
        np.ascontiguousarray(poscar["lattvec"], dtype=np.double).tobytes(),
        np.ascontiguousarray(poscar["positions"].T,
                             dtype=np.double).tobytes(),
        np.ascontiguousarray(sposcar["lattvec"], dtype=np.double).tobytes(),
        np.ascontiguousarray(sposcar["positions"].T,
                             dtype=np.double).tobytes(),
        int(symops.nsyms),
        np.ascontiguousarray(symops.crotations, dtype=np.double).tobytes(),
        np.ascontiguousarray(symops.ctranslations, dtype=np.double).tobytes(),
        np.ascontiguousarray(dmin, dtype=np.double).tobytes(),
        np.ascontiguousarray(nequis, dtype=np.intc).tobytes(),
        shifts.tobytes(), int(shifts.shape[2]), float(frange), False)
    nlist = int(res["nlist"])
    m = 2 * (n - 1)
    entries = np.frombuffer(res["irlist"], dtype=np.intc).reshape(-1, m)
    irlist = [tuple(int(v) for v in row) for row in entries]
    return nlist, irlist
