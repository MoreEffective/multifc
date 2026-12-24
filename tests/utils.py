"""
Helpers shared by the tests: run multifc in a scratch directory and
compare its output against the reference data sets fc3_ref/ and fc4_ref/.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_POSCAR = Path(__file__).resolve().parent / "data" / "POSCAR"
FC2_REF = REPO_ROOT / "fc2_ref"
FC3_REF = REPO_ROOT / "fc3_ref"
FC4_REF = REPO_ROOT / "fc4_ref"
PACKAGE_ENTRY = REPO_ROOT / "multifc" / "multifc.py"
PYTHON = sys.executable

REF_DIRS = {2: FC2_REF, 3: FC3_REF, 4: FC4_REF}


def references_available(order=3):
    return REF_DIRS[order].is_dir()


def run_multifc(args, workdir, stdin=None):
    """Run the CLI in workdir and return the completed process."""
    proc = subprocess.run([PYTHON, str(PACKAGE_ENTRY)] + args,
                          cwd=str(workdir), input=stdin,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True)
    if proc.returncode != 0:
        raise AssertionError("multifc failed ({0}):\n{1}".format(
            proc.returncode, proc.stdout[-4000:]))
    return proc


def run_sow(order, workdir, na=6, nb=6, nc=6, cutoff="-13", disp="0.0015",
            extra=()):
    return run_multifc([
        "sow", "-n", str(order), str(na), str(nb), str(nc),
        str(cutoff), "--amplitude", disp
    ] + list(extra), workdir)


def run_reap(order, workdir, filelist, na=6, nb=6, nc=6, cutoff="-13",
             disp="0.0015", extra=()):
    return run_multifc([
        "reap", "-n", str(order), str(na), str(nb), str(nc),
        str(cutoff), "--amplitude", disp
    ] + list(extra), workdir, stdin="\n".join(filelist) + "\n")


def vasprun_list(order):
    """vasprun.xml paths of every reference job, in file-number order."""
    refdir = REF_DIRS[order]
    dedup = refdir / "dedup" / "dedup_filelist.txt"
    if dedup.is_file():
        return [str(refdir / line.strip())
                for line in dedup.read_text().splitlines() if line.strip()]
    jobs = sorted(refdir.glob("job-*"), key=lambda p: int(p.name.split("-")[1]))
    return [str(j / "vasprun.xml") for j in jobs]


# ----------------------------------------------------------------------
# comparison of POSCAR-like files
# ----------------------------------------------------------------------
def _read_poscar(path):
    lines = path.read_text().splitlines()
    natoms = int(lines[6].split()[0])
    return np.array([[float(x) for x in line.split()[:3]]
                     for line in lines[8:8 + natoms]])


def compare_poscar_dirs(gendir, refdir, prefix):
    """
    Compare every {prefix} file in gendir with its counterpart in refdir.

    Files are compared byte by byte first; only if they differ does the
    comparison fall back to a numeric one, so that the report can mention
    how far apart they are.
    """
    gen = sorted(p for p in Path(gendir).glob(prefix + "*"))
    ref = sorted(p for p in Path(refdir).glob(prefix + "*"))
    stats = {
        "generated": len(gen), "reference": len(ref), "identical": 0,
        "different": 0, "missing": 0, "extra": 0, "maxdiff": 0.0,
        "differing": [],
    }
    gennames = {p.name for p in gen}
    refnames = {p.name for p in ref}
    stats["missing"] = len(gennames - refnames)
    stats["extra"] = len(refnames - gennames)
    for path in gen:
        counterpart = Path(refdir) / path.name
        if not counterpart.exists():
            continue
        a = path.read_bytes()
        b = counterpart.read_bytes()
        if a == b:
            stats["identical"] += 1
            continue
        stats["different"] += 1
        stats["differing"].append(path.name)
        try:
            da = _read_poscar(path)
            db = _read_poscar(counterpart)
            stats["maxdiff"] = max(stats["maxdiff"],
                                   float(np.abs(da - db).max()))
        except Exception:
            stats["maxdiff"] = float("inf")
    return stats


# ----------------------------------------------------------------------
# comparison of force constant files
# ----------------------------------------------------------------------
def read_fc(path):
    """
    Parse a FORCE_CONSTANTS file into (nblocks, blocks).

    Each block is a tuple (r vectors, atom indices, component array).
    """
    lines = Path(path).read_text().splitlines()
    nblocks = int(lines[0].split()[0])
    idx = 1
    blocks = []
    for _ in range(nblocks):
        while lines[idx].strip() == "":
            idx += 1
        idx += 1  # block number
        rvecs = []
        while "." in lines[idx]:
            rvecs.append([float(x) for x in lines[idx].split()])
            idx += 1
        atoms = tuple(int(x) for x in lines[idx].split())
        idx += 1
        ncut = len(atoms)
        values = np.empty((3,) * ncut, dtype=np.double)
        ncomp = int(lines[idx].split()[0])  # unused, keep for clarity
        del ncomp
        for _ in range(3 ** ncut):
            fields = lines[idx].split()
            idx += 1
            comps = tuple(int(f) - 1 for f in fields[:ncut])
            values[comps] = float(fields[ncut])
        blocks.append((rvecs, atoms, values))
    return nblocks, blocks


def compare_fc(genpath, refpath):
    """
    Compare two force constant files block by block.

    The structural parts (number of blocks, lattice vectors, atom indices)
    must match exactly; the components are compared numerically.
    """
    nblocks_g, gen = read_fc(genpath)
    nblocks_r, ref = read_fc(refpath)
    stats = {
        "blocks_generated": nblocks_g, "blocks_reference": nblocks_r,
        "structural_mismatches": 0, "maxabs": 0.0, "maxrel": 0.0,
        "first_mismatch": None,
    }
    if nblocks_g != nblocks_r:
        return stats
    for i, (gb, rb) in enumerate(zip(gen, ref)):
        if gb[0] != rb[0] or gb[1] != rb[1]:
            stats["structural_mismatches"] += 1
            if stats["first_mismatch"] is None:
                stats["first_mismatch"] = i
            continue
        diff = np.abs(gb[2] - rb[2])
        scale = max(float(np.abs(rb[2]).max()), 1e-300)
        stats["maxabs"] = max(stats["maxabs"], float(diff.max()))
        stats["maxrel"] = max(stats["maxrel"], float(diff.max()) / scale)
    return stats


def sum_rule_residual(path, order, grouping):
    """
    Largest component of the translational sum-rule residual of a
    FORCE_CONSTANTS file:

        sum over the last `order - grouping` atom indices of Phi = 0

    with the first `grouping` atom positions held fixed.  A tuple is
    identified by the basis labels of those atoms and by the relative
    Cartesian vectors of the atoms after the first, as written in the file
    (rounded to 1e-6 Angstrom).  grouping = order - 1 is the complete
    acoustic sum rule; grouping = 2 for order 4 is the double contraction
    the original fourthorder program enforced.
    """
    if not 1 <= grouping <= order - 1:
        raise ValueError("invalid grouping {0} for order {1}".format(
            grouping, order))
    _nblocks, blocks = read_fc(path)
    acc = {}
    for rvecs, atoms, values in blocks:
        key = [atoms[0]]
        for a in range(1, grouping):
            key.append(tuple(round(float(x), 6) for x in rvecs[a - 1]))
            key.append(atoms[a])
        key = tuple(key)
        total = acc.get(key)
        if total is None:
            total = np.zeros_like(values)
            acc[key] = total
        total += values
    return max(float(np.abs(total).max()) for total in acc.values())


def byte_identical(path_a, path_b):
    return Path(path_a).read_bytes() == Path(path_b).read_bytes()


# ----------------------------------------------------------------------
# second-order helpers
# ----------------------------------------------------------------------
def read_poscar_positions(path):
    """Lattice vectors (Angstrom) and fractional positions of a POSCAR."""
    lines = Path(path).read_text().splitlines()
    lat = np.array([[float(x) for x in lines[i].split()] for i in range(2, 5)])
    natoms = int(lines[6].split()[0])
    pos = np.array([[float(x) for x in l.split()[:3]]
                    for l in lines[8:8 + natoms]])
    return lat, pos


def read_phonopy_fc(path):
    """
    Read a phonopy FORCE_CONSTANTS file into an (n, n, 3, 3) array.
    """
    tokens = Path(path).read_text().split()
    ntot = int(tokens[1])
    body = np.array(tokens[2:], dtype=float).reshape(ntot * ntot, 11)
    return body[:, 2:].reshape(ntot, ntot, 3, 3)


def write_vasprun_forces(path, forces):
    """
    Write a minimal vasprun.xml carrying a set of forces, so that
    multifc's reader can be exercised without running a DFT code.
    """
    with open(path, "w") as f:
        f.write('<?xml version="1.0" encoding="ISO-8859-1"?>\n')
        f.write('<modeling>\n<calculation>\n<varray name="forces">\n')
        for row in forces:
            f.write('<v> {0:.16e} {1:.16e} {2:.16e} </v>\n'.format(*row))
        f.write('</varray>\n</calculation>\n</modeling>\n')
