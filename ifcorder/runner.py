"""
The sow/reap workflow, written once for both orders.

In the original programs this sequence was duplicated in
thirdorder_vasp.py and Fourthorder_vasp.py with only the order-specific
parts changed; here every such quantity comes from ifcorder.order.
"""

import os.path
import sys

import numpy as np

from . import order as om
from .banners import doneblock, reapblock, sowblock
from .io_vasp import (build_unpermutation, normalize_SPOSCAR, read_POSCAR,
                      read_forces, write_POSCAR, xmllib)
from .reconstruct import reconstruct_ifcs
from .structure import H, SYMPREC, calc_dists, calc_frange, gen_SPOSCAR, move_atoms
from .symmetry import SymmetryOperations
from .wedge import Wedge
from .write_ifcs import write_ifcs


def parse_cutoff(spec):
    """
    Validate the cutoff argument, which is either a negative integer (nth
    neighbor) or a positive distance in nm.
    """
    spec = str(spec)
    if spec == "":
        sys.exit("Error: invalid cutoff")
    if spec[0] == "-":
        try:
            nneigh = -int(spec)
        except ValueError:
            sys.exit("Error: invalid cutoff")
        if nneigh == 0:
            sys.exit("Error: invalid cutoff")
        return nneigh, None
    try:
        frange = float(spec)
    except ValueError:
        sys.exit("Error: invalid cutoff")
    if frange == 0.:
        sys.exit("Error: invalid cutoff")
    return None, frange


def run(order, action, na, nb, nc, cutoff, disp=H, symprec=SYMPREC,
        fmt="vasp", grouping=None):
    om.check_order(order)
    action = str(action)
    if action not in ("sow", "reap"):
        sys.exit("Usage: ifcorder sow|reap -n 3|4 na nb nc "
                 "cutoff[nm/-integer]")
    if fmt != "vasp":
        sys.exit("Error: the {0} backend is not implemented "
                 "(available: vasp)".format(fmt))
    na, nb, nc = int(na), int(nb), int(nc)
    if min(na, nb, nc) < 1:
        sys.exit("Error: na, nb and nc must be positive integers")
    disp = float(disp)
    if not disp > 0.:
        # A zero or negative amplitude would make the finite-difference
        # denominator vanish and silently turn the output into inf/NaN.
        sys.exit("Error: --disp-h must be a positive number")
    if grouping is None:
        grouping = om.GROUPING[order]
    grouping = int(grouping)
    if not 1 <= grouping <= order - 1:
        sys.exit("Error: --grouping must be between 1 and {0} for order {1}"
                 .format(order - 1, order))
    nneigh, frange = parse_cutoff(cutoff)

    print("Reading POSCAR")
    poscar = read_POSCAR(".")
    natoms = len(poscar["types"])
    print("Analyzing the symmetries")
    symops = SymmetryOperations(poscar["lattvec"], poscar["types"],
                                poscar["positions"].T, symprec)
    print("- Symmetry group {0} detected".format(symops.symbol))
    print("- {0} symmetry operations".format(symops.translations.shape[0]))
    print("Creating the supercell")
    sposcar = gen_SPOSCAR(poscar, na, nb, nc)
    ntot = natoms * na * nb * nc
    print("Computing all distances in the supercell")
    dmin, nequi, shifts = calc_dists(sposcar)
    if nneigh is not None:
        frange = calc_frange(poscar, sposcar, nneigh, dmin)
        print("- Automatic cutoff: {0} nm".format(frange))
    else:
        print("- User-defined cutoff: {0} nm".format(frange))
    print("Looking for an irreducible set of {0}-order IFCs".format(
        om.ORDINAL[order]))
    wedge = Wedge(poscar, sposcar, symops, dmin, nequi, shifts, frange, order)
    print("- {0} {1} equivalence classes found".format(wedge.nlist,
                                                       om.TUPLE_NAME[order]))
    irlist = wedge.build_list()
    nirred = len(irlist)
    nruns_per = om.nruns_per_tuple(order)
    nruns = nruns_per * nirred
    print("- {0} DFT runs are needed".format(nruns))

    prefix = om.PREFIX[order]
    signs_table = om.SIGN_TABLES[order]
    slots = om.displacement_slots(order)

    if action == "sow":
        print(sowblock)
        print("Writing undisplaced coordinates to {0}.SPOSCAR".format(prefix))
        write_POSCAR(normalize_SPOSCAR(sposcar),
                     "{0}.SPOSCAR".format(prefix))
        width = len(str(nruns_per * (nirred + 1)))
        namepattern = "{0}.POSCAR.{{0:0{1}d}}".format(prefix, width)
        print("Writing displaced coordinates to {0}.POSCAR.*".format(prefix))
        for i, e in enumerate(irlist):
            for nrune in range(nruns_per):
                signs = signs_table[nrune]
                # Start numbering the files at 1 for aesthetic reasons.
                number = nirred * nrune + i + 1
                pairs = [(e[a], e[c], s * disp)
                         for (a, c), s in zip(slots, signs)]
                dsposcar = normalize_SPOSCAR(move_atoms(sposcar, pairs))
                write_POSCAR(dsposcar, namepattern.format(number))
    else:
        print(reapblock)
        print("XML ElementTree implementation: {0}".format(xmllib))
        print("Waiting for a list of vasprun.xml files on stdin")
        filelist = []
        for line in sys.stdin:
            stripped = line.strip()
            if len(stripped) == 0:
                continue
            filelist.append(stripped)
        nfiles = len(filelist)
        print("- {0} filenames read".format(nfiles))
        if nfiles != nruns:
            sys.exit("Error: {0} filenames were expected".format(nruns))
        for i in filelist:
            if not os.path.isfile(i):
                sys.exit("Error: {0} is not a regular file".format(i))
        print("Reading the forces")
        permutation = build_unpermutation(sposcar)
        forces = []
        for i in filelist:
            forces.append(read_forces(i)[permutation, :])
            print("- {0} read successfully".format(i))
            res = forces[-1].mean(axis=0)
            # print("- \t Average force:")
            # print("- \t {0} eV/(A * atom)".format(res))
        print("Computing an irreducible set of anharmonic force constants")
        phipart = np.zeros((3, nirred, ntot))
        for i, _e in enumerate(irlist):
            for nrune in range(nruns_per):
                number = nirred * nrune + i
                sign = 1
                for s in signs_table[nrune]:
                    sign *= s
                phipart[:, i, :] -= sign * forces[number].T
        phipart /= om.fd_denominator(order, disp)
        print("Reconstructing the full array")
        print("- Sum-rule grouping {0}: {1} leading atom index(es) fixed, "
              "{2} summed".format(grouping, grouping, order - grouping))
        phifull = reconstruct_ifcs(phipart, wedge, irlist, poscar, sposcar,
                                   grouping=grouping)
        fcname = om.FC_FILENAME[order]
        print("Writing the constants to {0}".format(fcname))
        write_ifcs(phifull, order, poscar, sposcar, dmin, nequi, shifts,
                   frange, fcname)
    print(doneblock)
    return 0
