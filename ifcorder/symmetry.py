"""
Thin, specialized wrapper around spglib, shared by both orders.

The original programs called spglib through its C API from Cython; here
the same information is obtained through the Python API, which removes the
need to link against the spglib C library while keeping every subsequent
computation identical.
"""

import math

import numpy as np
import scipy.linalg as sp
import spglib

from . import backend
from .numeric import ind2id


def _cround(x):
    """Round half away from zero, like the C round() used by the original."""
    return math.floor(x + 0.5) if x >= 0. else math.ceil(x - 0.5)


class SymmetryOperations:
    """
    Object that contains all the interesting information about the
    crystal symmetry group of a set of atoms.
    """

    def __init__(self, lattvec, types, positions, symprec=1e-5):
        self.__lattvec = np.array(lattvec, dtype=np.double)
        self.__types = np.array(types, dtype=np.intc)
        self.__positions = np.array(positions, dtype=np.double)
        self.natoms = self.__positions.shape[0]
        self.symprec = symprec
        if (self.__positions.shape[0] != self.natoms
                or self.__positions.shape[1] != 3):
            raise ValueError("positions must be a natoms x 3 array")
        if not (self.__lattvec.shape[0] == self.__lattvec.shape[1] == 3):
            raise ValueError("lattice vectors must form a 3 x 3 matrix")
        self.__spg_get_dataset()

    def __spg_get_dataset(self):
        # The two spglib entry points do not agree on the memory layout of
        # the cell: the C function used by the original programs
        # (spg_get_dataset(lattice[3][3], ...)) reads lattice[i][j] as
        # component i of the j-th lattice vector, i.e. the vectors are the
        # *columns* of the array, which is how read_POSCAR() stores them.
        # The Python wrapper expects them as the *rows* instead, so the
        # array has to be transposed here.  Without the transpose spglib
        # analyses a different (wrong) cell and reports a symmetry group
        # that is too low -- e.g. P-1 instead of Fd-3m for diamond Si,
        # which inflates the number of inequivalent tuples and therefore
        # the number of displacement files by an order of magnitude.
        # The fractional positions are unchanged: they are coefficients of
        # the lattice vectors, whatever the layout of the array holding
        # those vectors.
        dataset = spglib.get_symmetry_dataset(
            (self.__lattvec.T, self.__positions, self.__types),
            symprec=self.symprec)
        if dataset is None:
            raise ValueError("spglib could not analyze this structure")
        if isinstance(dataset, dict):
            get = dataset.__getitem__
        else:
            def get(key):
                return getattr(dataset, key)
        self.symbol = str(get("international")).strip()
        self.__shift = np.array(get("origin_shift"), dtype=np.double)
        self.__transform = np.array(get("transformation_matrix"),
                                    dtype=np.double)
        rotations = np.array(get("rotations"), dtype=np.double)
        translations = np.array(get("translations"), dtype=np.double)
        self.nsyms = rotations.shape[0]
        self.__rotations = np.array(rotations, dtype=np.double)
        self.__translations = np.array(translations, dtype=np.double)
        self.lattice_vectors = np.asarray(self.__lattvec)
        self.types = np.asarray(self.__types)
        self.positions = np.asarray(self.__positions)
        self.origin_shift = np.asarray(self.__shift)
        self.transformation_matrix = np.asarray(self.__transform)
        self.rotations = np.asarray(self.__rotations)
        self.translations = np.asarray(self.__translations)
        # Cartesian counterparts of the rotations and translations.
        self.__build_crotations()

    def __build_crotations(self):
        self.__crotations = np.empty_like(self.__rotations)
        self.__ctranslations = np.empty_like(self.__translations)
        for i in range(self.nsyms):
            tmp2d = np.dot(
                self.__lattvec,
                np.dot(self.__rotations[i, :, :],
                       sp.inv(self.__lattvec)))
            self.__crotations[i, :, :] = tmp2d
            self.__ctranslations[i, :] = np.dot(self.__lattvec,
                                                self.__translations[i, :])
        self.crotations = np.asarray(self.__crotations)
        self.ctranslations = np.asarray(self.__ctranslations)

    def apply_all(self, r_in):
        """
        Apply all symmetry operations to a vector and return the results.
        """
        r_out = np.zeros((3, self.nsyms), dtype=np.double)
        for ii in range(self.nsyms):
            for jj in range(3):
                for kk in range(3):
                    r_out[jj, ii] += (self.__crotations[ii, jj, kk] *
                                      r_in[kk])
                r_out[jj, ii] += self.__ctranslations[ii, jj]
        return r_out

    def map_supercell(self, sposcar):
        """
        Each symmetry operation defines an atomic permutation in a
        supercell. This method returns an array with those permutations.
        The supercell must be compatible with the unit cell used to create
        the object.
        """
        positions = sposcar["positions"]
        lattvec = sposcar["lattvec"]
        ngrid = np.array([sposcar["na"], sposcar["nb"], sposcar["nc"]],
                         dtype=np.intc)
        ntot = positions.shape[1]
        natoms = ntot // (ngrid[0] * ngrid[1] * ngrid[2])

        core = backend.core()
        if core is not None:
            res = core.map_supercell(
                np.ascontiguousarray(self.__lattvec, dtype=np.double).tobytes(),
                np.ascontiguousarray(self.__positions, dtype=np.double).tobytes(),
                np.ascontiguousarray(lattvec, dtype=np.double).tobytes(),
                np.ascontiguousarray(positions.T, dtype=np.double).tobytes(),
                np.ascontiguousarray(ngrid, dtype=np.intc).tobytes(),
                int(self.nsyms),
                np.ascontiguousarray(self.crotations, dtype=np.double).tobytes(),
                np.ascontiguousarray(self.ctranslations, dtype=np.double).tobytes(),
            )
            return np.frombuffer(res, dtype=np.intc).reshape(
                self.nsyms, ntot).copy()

        # Cartesian coordinates of the motif, computed by hand to avoid any
        # change in the order of the operations.
        motif = np.empty((3, natoms), dtype=np.double)
        for i in range(natoms):
            for ii in range(3):
                motif[ii, i] = (
                    self.__positions[i, 0] * self.__lattvec[ii, 0] +
                    self.__positions[i, 1] * self.__lattvec[ii, 1] +
                    self.__positions[i, 2] * self.__lattvec[ii, 2])
        nruter = np.empty((self.nsyms, ntot), dtype=np.intc)
        vec = np.empty(3, dtype=np.intc)
        factorization = sp.lu_factor(self.__lattvec)
        for i in range(ntot):
            car = np.empty(3, dtype=np.double)
            for ii in range(3):
                car[ii] = (positions[0, i] * lattvec[ii, 0] +
                           positions[1, i] * lattvec[ii, 1] +
                           positions[2, i] * lattvec[ii, 2])
            car_sym = self.apply_all(car)
            for isym in range(self.nsyms):
                for ii in range(natoms):
                    tmp = np.empty(3, dtype=np.double)
                    for ll in range(3):
                        tmp[ll] = car_sym[ll, isym] - motif[ll, ii]
                    tmp = sp.lu_solve(factorization, tmp)
                    for ll in range(3):
                        vec[ll] = int(_cround(tmp[ll]))
                    diff = (math.fabs(vec[0] - tmp[0]) +
                            math.fabs(vec[1] - tmp[1]) +
                            math.fabs(vec[2] - tmp[2]))
                    for ll in range(3):
                        vec[ll] = vec[ll] % ngrid[ll]
                    if diff < 1e-4:
                        nruter[isym, i] = ind2id(vec, ii, ngrid, natoms)
                        break
                else:
                    raise RuntimeError(
                        "Error: equivalent atom not found for isym={0}, "
                        "atom={1}".format(isym, i))
        return nruter
