"""
Numerical helpers shared by both orders: index arithmetic on the
supercell, tuple comparisons and the specialized Gaussian elimination.

The functions below are shared verbatim implementations of what used to be
duplicated in thirdorder_core.pyx and Fourthorder_core.pyx.
"""

import numpy as np

from . import backend

EPS = 1e-10  # Tolerance of the Gaussian elimination, as in the originals.


def ind2id(icell, ispecies, ngrid, nspecies):
    """
    Merge a set of cell+atom indices into a single index into a supercell.
    """
    return (icell[0] + (icell[1] + icell[2] * ngrid[1]) * ngrid[0]
            ) * nspecies + ispecies


def id2ind(ngrid, nspecies):
    """
    Create a map from supercell indices to cell+atom indices.
    """
    ntot = ngrid[0] * ngrid[1] * ngrid[2] * nspecies
    np_icell = np.empty((3, ntot), dtype=np.intc)
    np_ispecies = np.empty(ntot, dtype=np.intc)
    for ii in range(ntot):
        tmp, np_ispecies[ii] = divmod(ii, nspecies)
        tmp, np_icell[0, ii] = divmod(tmp, ngrid[0])
        np_icell[2, ii], np_icell[1, ii] = divmod(tmp, ngrid[1])
    return np_icell, np_ispecies


def tuples_are_equal(tuple1, tuple2):
    for i in range(len(tuple1)):
        if tuple1[i] != tuple2[i]:
            return False
    return True


def gaussian(a):
    """
    Specialized version of Gaussian elimination, shared by both orders.

    Returns the matrix b relating the dependent components to the
    independent ones, plus the list of independent components.  The input
    matrix is modified in place, exactly as in the original code.

    The arithmetic is carried out on Python floats (which are IEEE double
    precision, like the C doubles used originally) and in the same order,
    so the result is bit-for-bit identical to the original implementation.
    """
    core = backend.core()
    if core is not None:
        # The Rust kernel performs the identical elimination on IEEE
        # doubles, so the result is bit-for-bit equal to the loop below.
        mat = np.ascontiguousarray(a, dtype=np.double)
        rows, col = mat.shape
        b_bytes, ind_bytes, nind = core.gaussian(mat.tobytes(), rows, col)
        b = np.frombuffer(b_bytes, dtype=np.double).reshape(col, col).copy()
        independent = np.frombuffer(ind_bytes, dtype=np.intc)[:nind].copy()
        return b, independent

    row = a.shape[0]
    col = a.shape[1]

    # Working on nested lists rather than on numpy scalars keeps this
    # routine fast in pure Python; the arithmetic is unchanged.
    a = [list(map(float, row_values)) for row_values in a]

    dependent = np.empty(col, dtype=np.intc)
    independent = np.empty(col, dtype=np.intc)
    b = np.zeros((col, col), dtype=np.double)

    irow = 0
    ndependent = 0
    nindependent = 0
    for k in range(min(row, col)):
        for i in range(row):
            if abs(a[i][k]) < EPS:
                a[i][k] = 0.
        for i in range(irow + 1, row):
            if abs(a[i][k]) - abs(a[irow][k]) > EPS:
                for j in range(k, col):
                    tmp = a[irow][j]
                    a[irow][j] = a[i][j]
                    a[i][j] = tmp
        if abs(a[irow][k]) > EPS:
            dependent[ndependent] = k
            ndependent += 1
            for j in range(col - 1, k, -1):
                a[irow][j] /= a[irow][k]
            a[irow][k] = 1.
            for i in range(row):
                if i == irow:
                    continue
                for j in range(col - 1, k, -1):
                    a[i][j] -= a[i][k] * a[irow][j] / a[irow][k]
                a[i][k] = 0.
            if irow < row - 1:
                irow += 1
        else:
            independent[nindependent] = k
            nindependent += 1
    for j in range(nindependent):
        for i in range(ndependent):
            b[dependent[i], j] = -a[i][independent[j]]
        b[independent[j], j] = 1.
    return b, independent[:nindependent]
