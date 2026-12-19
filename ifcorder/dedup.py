"""
Mark the duplicate displacement structures of a batch produced by
``ifcorder sow``, so that only the unique ones are sent to the DFT code.

A fourth-order ``sow`` run of the reference system writes 376 structures,
but only 322 of them are distinct: different irreducible quartets, or the
same quartet under a different combination of displacement signs, can
generate exactly the same displaced cell.  Running the DFT code twice on
such a pair buys nothing, so this module finds the pairs up front.

Input
-----
A directory holding ``<PREFIX>.POSCAR.<number>`` files, as written by
``ifcorder sow``.  The numbers must be the ones ``sow`` produced, because
they define the order in which ``reap`` consumes the forces.

Two criteria, applied in this order
-----------------------------------
1. *byte identity* --- the first line of every ``sow`` file is the SHA1 of
   its own body (see ``io_vasp.write_POSCAR``), so two files with the same
   body are the same cell down to the last digit.  Forces can be reused
   verbatim.
2. *structural identity* --- ``spglib`` standardisation followed by a
   canonical orientation and a sorted atom record.  This also catches
   cells that are the same crystal but list their atoms in a different
   order, or their lattice vectors in a different order or sign.
   Reusing forces is then only safe if the atom order happens to match,
   which is checked separately and reported.

Output
------
``.SKIP.<name>`` markers next to the duplicate files, ``job-<number>/``
directories holding only the unique structures, and under ``dedup/``::

    dedup_report.txt        human-readable table and summary
    dedup_report.json       machine-readable, same content
    dedup_duplicates.tsv    one row per skipped structure
    dedup_groups.tsv        one row per group of equivalent structures
    dedup_unique.txt        the numbers that still need a DFT run
    dedup_filelist.txt      one line per ``sow`` number, in order, ready
                            to be piped into ``ifcorder reap``

The file list matters: ``reap`` refuses to run unless it receives exactly
``nruns`` names, so a skipped structure must appear in it as the job of
the structure it duplicates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .order import PREFIX, SUPPORTED_ORDERS, nruns_per_tuple

try:  # spglib is already a hard dependency of the symmetry search
    import spglib
except ImportError:  # reported as a run-time error, not an import error
    spglib = None

SYMPREC = 1e-5
NDIGITS = 5
SHA1_RE = re.compile(r"^[0-9a-f]{40}$")
NAME_RE = re.compile(r"^(?P<prefix>.+?)\.POSCAR\.(?P<number>\d+)$")

# Prefix of the marker files.  A leading dot keeps them out of the
# "<PREFIX>.POSCAR.*" glob used by everything else in the project.
MARKER_PREFIX = ".SKIP."

PREFIX_ORDER = {name: order for order, name in PREFIX.items()}

ATOM_ORDER_TOL = 1e-4  # fractional-coordinate tolerance, in crystal units


class DedupError(Exception):
    """Failure carrying the exit code the CLI should return."""

    def __init__(self, message, code=1):
        super().__init__(message)
        self.code = code


# ----------------------------------------------------------------------
# POSCAR reading
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class Poscar:
    """A parsed POSCAR, keeping the raw body so its SHA1 can be redone."""

    path: Path
    header: str
    body: bytes            # everything after the first newline, verbatim
    lattice: np.ndarray    # (3, 3) in Angstrom, row vectors: cart = frac @ lat
    positions: np.ndarray  # (natoms, 3) fractional coordinates
    numbers: np.ndarray    # (natoms,) np.intc, one value per species
    labels: tuple          # element label of every atom, in file order

    @property
    def natoms(self):
        return self.positions.shape[0]


def _read_text(path):
    """Read a file without letting Python rewrite its line endings."""
    raw = Path(path).read_bytes()
    try:
        return raw, raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw, raw.decode("latin-1")


def _as_intc(values):
    return np.ascontiguousarray(np.asarray(values, dtype=np.intc))


def _as_float64(values):
    return np.ascontiguousarray(np.asarray(values, dtype=np.float64))


def read_poscar(path):
    """Parse one POSCAR, tolerating the comment or hash on the first line."""
    path = Path(path)
    raw, text = _read_text(path)
    newline = raw.find(b"\n")
    if newline < 0:
        raise DedupError("{0}: not a POSCAR (no newline)".format(path))
    header = text.split("\n", 1)[0].rstrip("\r")
    body = raw[newline + 1:]
    body_text = body.decode("utf-8", "replace")
    lines = body_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    try:
        scale_fields = [float(x) for x in lines[0].split()]
        raw_lattice = np.array([[float(x) for x in lines[i].split()[:3]]
                                for i in (1, 2, 3)], dtype=np.float64)
    except (IndexError, ValueError):
        raise DedupError("{0}: malformed lattice block".format(path))

    # The scaling factor is one number (possibly negative, meaning the
    # target cell volume) or one number per lattice vector.
    if len(scale_fields) == 1:
        factor = scale_fields[0]
        if factor < 0.0:
            volume = abs(float(np.linalg.det(raw_lattice)))
            if volume <= 0.0:
                raise DedupError("{0}: singular lattice".format(path))
            factor = (-factor / volume) ** (1.0 / 3.0)
        lattice = raw_lattice * factor
        factors = np.array([factor] * 3)
    elif len(scale_fields) == 3:
        factors = np.array(scale_fields, dtype=np.float64)
        lattice = raw_lattice * factors[:, None]
    else:
        raise DedupError("{0}: unsupported scaling factor line".format(path))

    if abs(float(np.linalg.det(lattice))) < 1e-12:
        raise DedupError("{0}: singular lattice".format(path))

    # Comment line, then either "elements / counts" (VASP5) or just
    # "counts" (VASP4, where the species are implied by the order).
    old_style = False
    try:
        counts = [int(x) for x in lines[5].split()]
        labels_line = lines[4].split()
    except (IndexError, ValueError):
        try:
            counts = [int(x) for x in lines[4].split()]
            labels_line = list(range(len(counts)))
            old_style = True
        except (IndexError, ValueError):
            raise DedupError("{0}: malformed species/counts block".format(path))
    if not counts or any(c < 0 for c in counts):
        raise DedupError("{0}: malformed atom counts".format(path))
    natoms = int(sum(counts))

    index = 6
    selective = False
    if index < len(lines) and lines[index].strip()[:1].lower() == "s":
        selective = True
        index += 1
    if index >= len(lines):
        raise DedupError("{0}: missing coordinate mode line".format(path))
    mode = lines[index].strip()[:1].lower()
    if mode not in ("d", "c", "k"):
        raise DedupError("{0}: unknown coordinate mode {1!r}".format(
            path, lines[index].strip()))
    cartesian = mode in ("c", "k")
    index += 1

    rows = lines[index:index + natoms]
    if len(rows) < natoms:
        raise DedupError("{0}: {1} atom lines expected, {2} found".format(
            path, natoms, len(rows)))
    try:
        positions = np.array([[float(x) for x in row.split()[:3]]
                              for row in rows], dtype=np.float64)
    except (IndexError, ValueError):
        raise DedupError("{0}: malformed coordinate line".format(path))

    if cartesian:
        absolute = positions * np.mean(factors)
        positions = np.linalg.solve(lattice.T, absolute.T).T

    labels = []
    for i, count in enumerate(counts):
        labels.extend([str(labels_line[i])] * count)
    unique = sorted(set(labels))
    lookup = {name: i + 1 for i, name in enumerate(unique)}
    numbers = _as_intc([lookup[name] for name in labels])

    return Poscar(path=path, header=header, body=body,
                  lattice=_as_float64(lattice),
                  positions=_as_float64(positions),
                  numbers=numbers, labels=tuple(labels))


def body_sha1(poscar):
    """SHA1 of the body, exactly as ``io_vasp.write_POSCAR`` computes it."""
    return hashlib.sha1(poscar.body).hexdigest()


def header_kind(poscar):
    """Classify the first line: 'sha1', 'sha1-stale' or 'text'."""
    if not SHA1_RE.match(poscar.header):
        return "text"
    return "sha1" if poscar.header == body_sha1(poscar) else "sha1-stale"


# ----------------------------------------------------------------------
# fingerprints
# ----------------------------------------------------------------------
def level1_key(poscar):
    """
    Byte identity.

    The key is always the SHA1 of the body and never the header, because
    ``write_POSCAR`` writes the file name there when its ``hashes`` flag is
    off, and such a header would make every file look unique.
    """
    return body_sha1(poscar)


def _cell(poscar):
    """The (lattice, positions, numbers) tuple spglib expects."""
    return (poscar.lattice, poscar.positions, poscar.numbers)


_STANDARD_CACHE = {}


def standardized(poscar, symprec=SYMPREC):
    """
    Return (lattice, positions, numbers) after spglib standardisation.

    ``no_idealize`` must stay True.  With idealisation on, spglib snaps
    the atoms onto the idealised Wyckoff positions, which erases the very
    displacements this module is comparing: on the reference set it merges
    4TH.POSCAR.048 with 4TH.POSCAR.071 (different cells) and still splits
    the genuine duplicate set {49, 96, 99, 190, 193} (322 -> 310 groups).

    Returns (cell, degraded); degraded is True when spglib could not
    standardise the cell and the raw one is handed back.
    """
    key = (str(poscar.path), float(symprec), body_sha1(poscar))
    cached = _STANDARD_CACHE.get(key)
    if cached is not None:
        return cached
    if spglib is None:
        raise DedupError("spglib is required for the structural "
                         "comparison (--level 1 skips it)", code=4)
    try:
        result = spglib.standardize_cell(_cell(poscar), to_primitive=False,
                                         no_idealize=True, symprec=symprec)
    except (RuntimeError, TypeError, ValueError):
        result = None
    if result is None:
        out = (_cell(poscar), True)
    else:
        out = ((_as_float64(result[0]), _as_float64(result[1]),
                _as_intc(result[2])), False)
    _STANDARD_CACHE[key] = out
    return out


def _orient(lattice, positions):
    """
    Remove the freedom spglib leaves inside the basis it returned.

    A crystal does not change when a lattice vector is negated (together
    with the matching fractional coordinate) or when two vectors are
    exchanged, but the numbers do, so both are fixed here.

    This does *not* undo a rotation of the basis: spglib is free to
    standardise two equivalent cells into two different settings of the
    same space group, and no permutation of the returned vectors turns
    one into the other.  That is harmless for this tool, because every
    structure of a ``sow`` batch shares one lattice, so spglib always sees
    the same input basis; comparing across batches would need a
    rotation-invariant fingerprint (Niggli-reduced metric, distance
    matrix, ...), which is deliberately out of scope.
    """
    lattice = np.array(lattice, dtype=np.float64, copy=True)
    positions = np.array(positions, dtype=np.float64, copy=True)
    for i in range(3):
        nonzero = np.nonzero(np.abs(lattice[i]) > 1e-8)[0]
        if len(nonzero) and lattice[i][nonzero[0]] < 0.0:
            lattice[i] *= -1.0
            positions[:, i] *= -1.0
    order = sorted(range(3),
                   key=lambda i: (round(float(np.linalg.norm(lattice[i])), 6),
                                  tuple(np.round(lattice[i], 6).tolist())))
    return lattice[order], positions[:, order]


def level2_key(poscar, symprec=SYMPREC, ndigits=NDIGITS):
    """
    Structural identity: same crystal, whatever the atom order.

    The atoms are standardised by spglib, given a canonical orientation,
    wrapped into the cell, rounded and finally sorted, so the fingerprint
    does not depend on the order in which the file lists its atoms nor on
    the sign of a lattice vector.  Rotations of the whole basis are not
    undone (see ``_orient``).

    The coordinate rounding is applied after a modulo, so that a value
    that rounds up to 1.0 folds back onto 0.0 instead of splitting a cell
    in two.
    """
    (lattice, positions, numbers), degraded = standardized(poscar, symprec)
    lattice, positions = _orient(lattice, positions)
    wrapped = np.round(np.mod(positions, 1.0), ndigits)
    wrapped = np.mod(wrapped, 1.0) + 0.0
    records = sorted(
        (int(n), round(float(x), ndigits), round(float(y), ndigits),
         round(float(z), ndigits))
        for n, (x, y, z) in zip(numbers.tolist(), wrapped.tolist()))
    payload = repr(np.round(lattice, 6).tolist()) + repr(records)
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()
    return ("degraded:" + digest) if degraded else digest


def same_atom_order(a, b, tol=ATOM_ORDER_TOL):
    """
    True when index i means the same atom in both files.

    This is what decides whether the forces of one structure can stand in
    for the other: ``reap`` indexes the force array by the position of the
    atom in the file, with no way to apply a permutation.
    """
    if a.natoms != b.natoms or a.labels != b.labels:
        return False
    delta = a.positions - b.positions
    delta -= np.round(delta)  # minimum image
    return bool(np.abs(delta).max() <= tol)


# ----------------------------------------------------------------------
# numbering
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class Layout:
    """How ``sow`` numbered this batch."""

    order: int
    prefix: str
    nper: int       # runs per irreducible tuple: 2, 4 or 8
    nirred: int     # number of irreducible tuples
    nruns: int      # nper * nirred
    width: int      # zero padding used when generating names

    def decode(self, number):
        """Map a 1-based ``sow`` number back to (tuple index, run index)."""
        index = number - 1
        return index % self.nirred, index // self.nirred

    def name(self, number, prefix=None):
        prefix = prefix or self.prefix
        return "{0}.POSCAR.{1:0{2}d}".format(prefix, number, self.width)

    def job(self, number, job_prefix="job"):
        return "{0}-{1:0{2}d}".format(job_prefix, number, self.width)


def parse_name(path):
    """Return (prefix, number) of a ``<PREFIX>.POSCAR.<number>`` file."""
    match = NAME_RE.match(Path(path).name)
    if match is None:
        raise DedupError("{0}: not a sow output file".format(path))
    return match.group("prefix"), int(match.group("number"))


def infer_layout(numbers, order=None, prefix=None, nper=None, nirred=None):
    """
    Work out the batch geometry from the numbers that are present.

    ``sow`` writes ``number = nirred * run + index + 1``, so the largest
    number is ``nper * nirred`` for a complete batch.
    """
    numbers = sorted(set(numbers))
    if not numbers:
        raise DedupError("no structures found")
    maximum = numbers[-1]
    if nper is None:
        if order is None:
            raise DedupError("cannot guess the number of runs per tuple "
                             "without --order or --nper")
        nper = nruns_per_tuple(order)
    if nirred is None:
        nirred = maximum // nper if maximum % nper == 0 \
            else (maximum - 1) // nper + 1
    if nirred < 1:
        raise DedupError("invalid number of irreducible tuples: "
                         "{0}".format(nirred))
    nruns = nper * nirred
    if maximum > nruns:
        raise DedupError(
            "numbering exceeds {0} = {1} x {2}; check --order/--nper/"
            "--nirred".format(nruns, nper, nirred), code=3)
    width = max(3, len(str(maximum)))
    return Layout(order=order, prefix=prefix or (PREFIX.get(order, "")
                                                 if order else ""),
                  nper=nper, nirred=nirred, nruns=nruns, width=width)


# ----------------------------------------------------------------------
# grouping
# ----------------------------------------------------------------------
@dataclass
class Item:
    """One structure of the batch."""

    number: int
    path: Path
    poscar: Poscar
    level1: str
    level2: str | None = None
    header_kind: str = "text"
    degraded: bool = False


@dataclass
class Group:
    """Structures that describe the same crystal."""

    members: list  # ascending by number

    @property
    def canonical(self):
        return self.members[0]

    @property
    def size(self):
        return len(self.members)

    @property
    def level(self):
        if self.size < 2:
            return "-"
        keys = [member.level1 for member in self.members]
        if len(set(keys)) < len(keys):
            return "sha1"
        return "spglib"

    @property
    def level2_only(self):
        """True when no two members are byte-identical."""
        if self.size < 2:
            return False
        keys = [member.level1 for member in self.members]
        return len(set(keys)) == len(keys)


class _Union:
    def __init__(self):
        self.parent = {}

    def add(self, key):
        self.parent.setdefault(key, key)

    def find(self, key):
        root = key
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[key] != root:
            self.parent[key], key = root, self.parent[key]
        return root

    def union(self, a, b):
        self.add(a)
        self.add(b)
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def group_items(items, level="both", symprec=SYMPREC, ndigits=NDIGITS):
    """
    Group the items, first by byte identity and then by structure.

    The structural fingerprint is only computed for one representative per
    byte-identical group: its other members share the body, so they are
    the same cell by construction.
    """
    union = _Union()
    for item in items:
        union.add(item.number)
    by_level1 = {}
    for item in items:
        by_level1.setdefault(item.level1, []).append(item)
    for members in by_level1.values():
        for other in members[1:]:
            union.union(members[0].number, other.number)

    if level == "both":
        representatives = sorted(
            (members[0] for members in by_level1.values()),
            key=lambda item: item.number)
        fingerprints = {}
        for item in representatives:
            item.level2 = level2_key(item.poscar, symprec, ndigits)
            item.degraded = item.level2.startswith("degraded:")
            fingerprints.setdefault(item.level2, []).append(item)
        for members in fingerprints.values():
            for other in members[1:]:
                union.union(members[0].number, other.number)

    buckets = {}
    for item in items:
        buckets.setdefault(union.find(item.number), []).append(item)
    groups = [Group(sorted(members, key=lambda item: item.number))
              for members in buckets.values()]
    groups.sort(key=lambda group: group.canonical.number)
    return groups


def _summarise(items, groups):
    distinct_level1 = len({item.level1 for item in items})
    duplicate_groups = [group for group in groups if group.size > 1]
    return {
        "files": len(items),
        "unique": len(groups),
        "skipped": sum(group.size - 1 for group in duplicate_groups),
        "groups": len(duplicate_groups),
        "max_group": max((group.size for group in duplicate_groups),
                         default=1),
        "level1_groups": distinct_level1,
        "sha1_groups": sum(1 for g in duplicate_groups if g.level == "sha1"),
        "level2_only_groups": sum(1 for g in duplicate_groups
                                  if g.level2_only),
        "level2_only_members": sum(g.size - 1 for g in duplicate_groups
                                   if g.level2_only),
    }


# ----------------------------------------------------------------------
# outputs
# ----------------------------------------------------------------------
def build_filelist(items, groups, layout, vasprun_root="",
                   template="job-{number:0{width}d}/vasprun.xml"):
    """
    One line per ``sow`` number, in order.

    ``reap`` reads the forces into ``number = nirred * run + index``, so
    the list must be complete and in order; a structure that is not
    computed points at the job of the structure it duplicates.
    """
    by_number = {item.number: item for item in items}
    canonical_of = {}
    for group in groups:
        for item in group.members:
            canonical_of[item.number] = group.canonical.number

    lines, missing, unsafe = [], [], []
    for number in range(1, layout.nruns + 1):
        if number not in by_number:
            missing.append(number)
            target = number
        else:
            target = canonical_of[number]
            if number != target:
                canonical = by_number[target]
                if not same_atom_order(by_number[number].poscar,
                                       canonical.poscar):
                    unsafe.append(number)
        job = layout.job(target)
        line = template.format(number=target, job=job, jobdir=job,
                               sow_number=number, width=layout.width)
        if vasprun_root:
            line = str(Path(vasprun_root) / line)
        lines.append(line)
    return lines, missing, unsafe


def write_if_changed(path, text):
    """Write text to path unless it already holds exactly that."""
    path = Path(path)
    if path.is_file():
        try:
            if path.read_text() == text:
                return False
        except (UnicodeDecodeError, OSError):
            pass
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return True


def write_marker(directory, item, group, layout, job_prefix="job"):
    """Mark one duplicate next to its file."""
    canonical = group.canonical
    reuse = "exact" if same_atom_order(item.poscar, canonical.poscar) \
        else "needs-permutation"
    note = ("byte-identical body; forces may be reused verbatim"
            if item.level1 == canonical.level1 else
            "same crystal, different atom order; reap cannot reuse the "
            "forces without a permutation")
    lines = [
        "# duplicate of {0} (sow number {1})".format(
            canonical.path.name, canonical.number),
        "level: {0}".format("sha1" if item.level1 == canonical.level1
                            else "spglib"),
        "canonical: {0}".format(canonical.path.name),
        "canonical_job: {0}".format(layout.job(canonical.number,
                                               job_prefix)),
        "sow_number: {0}".format(item.number),
        "i: {0}".format(layout.decode(item.number)[0]),
        "nrune: {0}".format(layout.decode(item.number)[1]),
        "body_sha1: {0}".format(item.level1),
        "fingerprint: {0}".format(item.level2 or canonical.level2 or "-"),
        "force_reuse: {0}".format(reuse),
        "note: {0}".format(note),
    ]
    marker = Path(directory) / (MARKER_PREFIX + item.path.name)
    write_if_changed(marker, "\n".join(lines) + "\n")
    return reuse


def prepare_job_dirs(directory, items, groups, layout, job_prefix="job",
                     force=False, copy=True):
    """
    Create one ``job-<number>`` directory per unique structure.

    The POSCAR is copied byte for byte, header hash included, which is
    what the reference job directories hold.
    """
    conflicts = []
    for group in groups:
        item = group.canonical
        jobdir = Path(directory) / layout.job(item.number, job_prefix)
        jobdir.mkdir(parents=True, exist_ok=True)
        if not copy:
            continue
        target = jobdir / "POSCAR"
        data = item.path.read_bytes()
        if target.is_file():
            if target.read_bytes() == data:
                continue
            if not force:
                conflicts.append(str(target))
                continue
        target.write_bytes(data)
    return conflicts


def _table(items, groups, layout):
    canonical_of, level_of = {}, {}
    for group in groups:
        for item in group.members:
            canonical_of[item.number] = group.canonical
            level_of[item.number] = ("sha1"
                                     if item.level1 == group.canonical.level1
                                     else "spglib")
    rows = []
    for item in sorted(items, key=lambda it: it.number):
        canonical = canonical_of[item.number]
        if canonical.number == item.number:
            action, target, level, reuse = "KEEP", "-", "-", "-"
        else:
            action = "SKIP"
            target = layout.name(canonical.number)
            level = level_of[item.number]
            reuse = "exact" if same_atom_order(item.poscar,
                                               canonical.poscar) \
                else "needs-permutation"
        rows.append((item.number, item.path.name, action, target, level,
                     layout.decode(item.number)[0],
                     layout.decode(item.number)[1], reuse))
    return rows


def write_reports(directory, items, groups, layout, counts, filelist,
                  missing, unsafe, warnings, argv, symprec, ndigits,
                  level, job_prefix, json_path=None):
    """Write the text table, the JSON summary and the TSV/plain lists."""
    report_dir = Path(directory)
    report_dir.mkdir(parents=True, exist_ok=True)
    rows = _table(items, groups, layout)

    width_name = max([len(row[1]) for row in rows] + [4])
    header = ("#  order {0}  prefix {1}  nper {2}  nirred {3}  nruns {4}  "
              "symprec {5:g}  no_idealize=True  ndigits {6}").format(
                  layout.order, layout.prefix, layout.nper, layout.nirred,
                  layout.nruns, symprec, ndigits)
    summary = ("#  files {files}   unique {unique}   skipped {skipped}   "
               "groups {groups}   max group {max_group}   "
               "level1 groups {level1_groups}   level2-only {level2_only_groups}\n"
               "#  sha1 groups {sha1_groups}   level2-only members "
               "{level2_only_members}").format(**counts)
    lines = [header, summary, ""]
    lines.append("  {0:>5}  {1:<{2}}  {3:<6}  {4:<24}  {5:<8}  {6:>3}  "
                 "{7:>5}  {8}".format("#", "file", width_name, "action",
                                      "canonical", "level", "i", "nrune",
                                      "reuse"))
    for number, name, action, target, level_name, i, nrune, reuse in rows:
        lines.append("  {0:>5}  {1:<{2}}  {3:<6}  {4:<24}  {5:<8}  {6:>3}  "
                     "{7:>5}  {8}".format(number, name, width_name, action,
                                          target, level_name, i, nrune,
                                          reuse))
    if warnings:
        lines.append("")
        lines.append("warnings:")
        lines.extend("  - {0}".format(text) for text in warnings)
    write_if_changed(report_dir / "dedup_report.txt", "\n".join(lines) + "\n")

    duplicate_rows = ["sow_number\tfile\tcanonical\tlevel\ti\tnrune\t"
                      "body_sha1\tfingerprint"]
    for number, name, action, target, level_name, i, nrune, reuse in rows:
        if action != "SKIP":
            continue
        item = next(it for it in items if it.number == number)
        duplicate_rows.append("\t".join([
            str(number), name, target, level_name, str(i), str(nrune),
            item.level1, item.level2 or "-"]))
    write_if_changed(report_dir / "dedup_duplicates.tsv",
                     "\n".join(duplicate_rows) + "\n")

    group_rows = ["canonical\tsize\tlevel\tmembers"]
    for group in groups:
        if group.size < 2:
            continue
        group_rows.append("\t".join([
            layout.name(group.canonical.number), str(group.size),
            group.level,
            ",".join(str(member.number) for member in group.members)]))
    write_if_changed(report_dir / "dedup_groups.tsv",
                     "\n".join(group_rows) + "\n")

    unique = [str(group.canonical.number) for group in groups]
    write_if_changed(report_dir / "dedup_unique.txt", "\n".join(unique) + "\n")
    write_if_changed(report_dir / "dedup_filelist.txt",
                     "\n".join(filelist) + "\n")

    payload = {
        "tool": "ifcorder.dedup",
        "argv": list(argv),
        "order": layout.order,
        "prefix": layout.prefix,
        "nper": layout.nper,
        "nirred": layout.nirred,
        "nruns": layout.nruns,
        "symprec": symprec,
        "ndigits": ndigits,
        "no_idealize": True,
        "level": level,
        "job_prefix": job_prefix,
        "counts": counts,
        "degraded": sum(1 for item in items if item.degraded),
        "header_kinds": {
            kind: sum(1 for item in items if item.header_kind == kind)
            for kind in ("sha1", "sha1-stale", "text")
        },
        "groups": [
            {
                "canonical": group.canonical.number,
                "members": [member.number for member in group.members],
                "size": group.size,
                "level": group.level,
                "fingerprint": group.canonical.level2,
            }
            for group in groups if group.size > 1
        ],
        "files": [
            {
                "number": number,
                "name": name,
                "action": action.lower(),
                "canonical": None if action == "KEEP" else int(
                    target.rsplit(".", 1)[-1]),
                "level": None if level_name == "-" else level_name,
                "i": i,
                "nrune": nrune,
                "force_reuse": None if reuse == "-" else reuse,
            }
            for number, name, action, target, level_name, i, nrune, reuse
            in rows
        ],
        "filelist": {
            "lines": len(filelist),
            "missing": missing,
            "unsafe_slots": unsafe,
        },
        "warnings": warnings,
    }
    text = json.dumps(payload, indent=2) + "\n"
    if json_path == "-":
        sys.stdout.write(text)
    else:
        target = Path(json_path) if json_path else \
            report_dir / "dedup_report.json"
        write_if_changed(target, text)
    return rows


# ----------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------
def _collect(directory, pattern):
    directory = Path(directory)
    if not directory.is_dir():
        raise DedupError("{0}: not a directory".format(directory))
    names = []
    for path in sorted(directory.glob(pattern)):
        if not path.is_file():
            continue
        if path.name.startswith(MARKER_PREFIX):
            continue
        if NAME_RE.match(path.name) is None:
            continue
        names.append(path)
    return names


def build_parser():
    parser = argparse.ArgumentParser(
        prog="dedup_sow",
        description="Mark the duplicate structures of an ifcorder sow "
                    "batch so that only the unique ones are computed.")
    parser.add_argument("--dir", default=".",
                        help="directory holding the sow output (default: .)")
    parser.add_argument("--order", type=int, choices=SUPPORTED_ORDERS,
                        help="order of the force constants; inferred from "
                             "the file prefix when omitted")
    parser.add_argument("--prefix",
                        help="file prefix (2ND, 3RD, 4TH, ...); inferred "
                             "from --order when omitted")
    parser.add_argument("--glob",
                        help="file pattern; default '<prefix>.POSCAR.[0-9]*'")
    parser.add_argument("--nper", type=int,
                        help="runs per irreducible tuple (default 2**(n-1))")
    parser.add_argument("--nirred", type=int,
                        help="number of irreducible tuples; inferred from "
                             "the largest number when omitted")
    parser.add_argument("--level", choices=("1", "2", "both"), default="both",
                        help="which criteria to apply (default: both)")
    parser.add_argument("--symprec", type=float, default=SYMPREC,
                        help="spglib tolerance in Angstrom (default 1e-5)")
    parser.add_argument("--ndigits", type=int, default=NDIGITS,
                        help="decimals kept in the structural fingerprint "
                             "(default 5)")
    parser.add_argument("--report-dir",
                        help="where to write the reports (default <dir>/dedup)")
    parser.add_argument("--json", help="JSON summary path, '-' for stdout")
    parser.add_argument("--job-prefix", default="job",
                        help="prefix of the job directories (default job)")
    parser.add_argument("--vasprun-root",
                        help="prefix for the paths written to the file list")
    parser.add_argument("--vasprun-template",
                        default="job-{number:0{width}d}/vasprun.xml",
                        help="template for each file-list line; fields: "
                             "{number} {job} {jobdir} {sow_number} {width}")
    parser.add_argument("--dry-run", action="store_true",
                        help="report only: no job directories, no markers")
    parser.add_argument("--force", action="store_true",
                        help="overwrite job directories that disagree")
    parser.add_argument("--allow-gaps", action="store_true",
                        help="tolerate missing numbers in the batch")
    parser.add_argument("--strict-level2", action="store_true",
                        help="fail when spglib cannot standardise a cell")
    parser.add_argument("--quiet", action="store_true")
    return parser


def _run(args):
    directory = Path(args.dir)
    prefix = args.prefix
    order = args.order
    if prefix and order is None and prefix in PREFIX_ORDER:
        order = PREFIX_ORDER[prefix]
    pattern = args.glob
    if pattern is None:
        if prefix is None and order is not None:
            prefix = PREFIX[order]
        pattern = "{0}.POSCAR.[0-9]*".format(prefix if prefix else "*")

    paths = _collect(directory, pattern)
    if not paths:
        raise DedupError("no file matching {0!r} in {1}".format(
            pattern, directory))
    if prefix is None or order is None:
        prefixes = {parse_name(path)[0] for path in paths}
        if len(prefixes) > 1:
            raise DedupError("several prefixes in {0}: {1}; use --prefix"
                             .format(directory, ", ".join(sorted(prefixes))))
        found = prefixes.pop()
        prefix = prefix or found
        if order is None:
            order = PREFIX_ORDER.get(found)
            if order is None:
                raise DedupError("cannot infer the order from prefix {0!r}; "
                                 "use --order".format(found))

    items, warnings = [], []
    for path in paths:
        poscar = read_poscar(path)
        number = parse_name(path)[1]
        kind = header_kind(poscar)
        if kind == "sha1-stale":
            warnings.append("{0}: first line is not the SHA1 of the body"
                            .format(path.name))
        items.append(Item(number=number, path=path, poscar=poscar,
                          level1=level1_key(poscar), header_kind=kind))
    duplicates = {}
    for item in items:
        if item.number in duplicates:
            raise DedupError("number {0} appears twice ({1}, {2})".format(
                item.number, duplicates[item.number].name, item.path.name))
        duplicates[item.number] = item.path
    items.sort(key=lambda item: item.number)

    layout = infer_layout([item.number for item in items], order=order,
                          prefix=prefix, nper=args.nper,
                          nirred=args.nirred)
    if args.level == "both" and spglib is None:
        raise DedupError("spglib is required for --level 2; "
                         "use --level 1 to compare bytes only", code=4)

    groups = group_items(items, level=args.level, symprec=args.symprec,
                         ndigits=args.ndigits)
    counts = _summarise(items, groups)

    if args.strict_level2 and any(item.degraded for item in items):
        bad = [item.path.name for item in items if item.degraded]
        raise DedupError("spglib could not standardise: {0}".format(
            ", ".join(bad)), code=4)

    report_dir = Path(args.report_dir) if args.report_dir else \
        directory / "dedup"

    filelist, missing, unsafe = build_filelist(
        items, groups, layout, vasprun_root=args.vasprun_root or "",
        template=args.vasprun_template)
    if unsafe:
        warnings.append(
            "{0} structure(s) duplicate another one up to the atom order "
            "only; the file list points at the canonical job, which reap "
            "cannot permute: {1}".format(
                len(unsafe), ", ".join(str(n) for n in unsafe[:10])))
    if missing:
        warnings.append("{0} number(s) missing from the batch: {1}".format(
            len(missing), ", ".join(str(n) for n in missing[:10])))
    if counts["unique"] == 1:
        warnings.append("a single unique structure: check the sow arguments")

    if not args.dry_run:
        conflicts = prepare_job_dirs(directory, items, groups, layout,
                                     job_prefix=args.job_prefix,
                                     force=args.force)
        if conflicts:
            raise DedupError("job directories disagree with the batch "
                             "(use --force to overwrite): {0}".format(
                                 ", ".join(conflicts[:5])))
        for group in groups:
            for item in group.members[1:]:
                write_marker(directory, item, group, layout,
                             job_prefix=args.job_prefix)

    write_reports(report_dir, items, groups, layout, counts, filelist,
                         missing, unsafe, warnings, sys.argv[1:],
                         args.symprec, args.ndigits, args.level,
                         args.job_prefix, json_path=args.json)

    if not args.quiet:
        print("[dedup] order {0}  prefix {1}  nper {2}  nirred {3}  "
              "nruns {4}".format(layout.order, layout.prefix, layout.nper,
                                 layout.nirred, layout.nruns))
        print("[dedup] {files} files -> {unique} unique, {skipped} duplicate "
              "in {groups} group(s), largest {max_group}".format(**counts))
        for group in groups:
            if group.size < 2:
                continue
            print("[dedup]   {0:<10} size {1}  level {2:<7} {3}".format(
                layout.name(group.canonical.number), group.size,
                group.level,
                " ".join(str(m.number) for m in group.members)))
        if args.dry_run:
            print("[dedup] dry run: no job directory, no marker")
        else:
            print("[dedup] {0} job directories, {1} markers, reports in "
                  "{2}".format(counts["unique"], counts["skipped"],
                               report_dir))
        print("[dedup] file list: {0} lines".format(len(filelist)))
        for text in warnings:
            print("[dedup] warning: {0}".format(text))

    if missing and not args.allow_gaps:
        return 3
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    try:
        return _run(args)
    except DedupError as exc:
        print("dedup: error: {0}".format(exc), file=sys.stderr)
        return exc.code


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
