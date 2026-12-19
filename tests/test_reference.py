"""
Validation of ifcorder against the reference data sets fc2_ref/, fc3_ref/
and fc4_ref/ (silicon, 6x6x6 supercell, 432 atoms).

The third-order set was generated with a displacement amplitude of
0.0015 nm, the fourth-order set with 0.004 nm, so --disp-h follows the
order; the anharmonic cutoffs (-13 and -2) were recovered from the number
of blocks in the reference force constant files.  The fourth-order
reference is a deduplicated batch: four jobs are missing and their
displacements are represented by the canonical copies listed in
fc4_ref/dedup/dedup_filelist.txt.

    sow   -> 393 files for order 3 (4 x 98 displacement patterns),
             377 files for order 4 (8 x 47)
    reap  -> FORCE_CONSTANTS_3RD with 34094 blocks,
             FORCE_CONSTANTS_4TH with 1522 blocks

The harmonic reference was produced by phonopy, which needs but a single
displacement there because the site symmetry of the displaced atom
permutes the three Cartesian directions.  There is therefore no set of
vasprun.xml files to replay; the forces are synthesised from the reference
FORCE_CONSTANTS instead and reap has to give that tensor back.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
_PACKAGE_ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, _TESTS_DIR)
sys.path.insert(0, _PACKAGE_ROOT)

from utils import (FC2_REF, FC3_REF, FC4_REF, PACKAGE_ENTRY, PYTHON,
                   byte_identical, compare_poscar_dirs, read_fc,
                   read_phonopy_fc, read_poscar_positions, run_ifcorder,
                   run_reap, run_sow, sum_rule_residual, vasprun_list,
                   write_vasprun_forces)  # noqa: E402

pytestmark = pytest.mark.skipif(
    not all(ref.is_dir() for ref in (FC3_REF, FC4_REF)),
    reason="reference data sets not available")

requires_fc2 = pytest.mark.skipif(
    not FC2_REF.is_dir(), reason="fc2_ref not available")

DISP = {3: "0.0015", 4: "0.004"}
DISP2 = "0.0015"

# A harmonic pair interacts over the whole supercell, so the cutoff is
# wider than the largest minimum-image distance (1.64 nm) and keeps every
# pair.  A smaller cutoff would zero the more distant blocks.
FC2_CUTOFF = "1.7"
# The reference FORCE_CONSTANTS carries 15 decimals, so the comparison is
# limited by its own rounding rather than by the algorithm.
FC2_ABS_TOL = 1e-9


@pytest.fixture(scope="session")
def sow_fc3(tmp_path_factory):
    workdir = tmp_path_factory.mktemp("sow_fc3")
    workdir.joinpath("POSCAR").write_bytes((FC3_REF / "POSCAR").read_bytes())
    run_sow(3, workdir, cutoff="-13", disp=DISP[3])
    return workdir


@pytest.fixture(scope="session")
def sow_fc4(tmp_path_factory):
    workdir = tmp_path_factory.mktemp("sow_fc4")
    workdir.joinpath("POSCAR").write_bytes((FC4_REF / "POSCAR").read_bytes())
    run_sow(4, workdir, cutoff="-2", disp=DISP[4])
    return workdir


@pytest.fixture(scope="session")
def reap_fc3(tmp_path_factory):
    workdir = tmp_path_factory.mktemp("reap_fc3")
    workdir.joinpath("POSCAR").write_bytes((FC3_REF / "POSCAR").read_bytes())
    run_reap(3, workdir, vasprun_list(3), cutoff="-13", disp=DISP[3])
    return workdir


@pytest.fixture(scope="session")
def reap_fc4(tmp_path_factory):
    """Fourth order with the default, complete sum rule (grouping=3)."""
    workdir = tmp_path_factory.mktemp("reap_fc4")
    workdir.joinpath("POSCAR").write_bytes((FC4_REF / "POSCAR").read_bytes())
    run_reap(4, workdir, vasprun_list(4), cutoff="-2", disp=DISP[4])
    return workdir


@pytest.fixture(scope="session")
def reap_fc4_legacy(tmp_path_factory):
    """Fourth order with the original grouping=2 (the legacy switch)."""
    workdir = tmp_path_factory.mktemp("reap_fc4_legacy")
    workdir.joinpath("POSCAR").write_bytes((FC4_REF / "POSCAR").read_bytes())
    run_reap(4, workdir, vasprun_list(4), cutoff="-2", disp=DISP[4],
             extra=["--grouping", "2"])
    return workdir


# ----------------------------------------------------------------------
# sow
# ----------------------------------------------------------------------
def test_sow_third_order_matches_reference(sow_fc3):
    files = sorted(sow_fc3.glob("3RD.POSCAR.*"))
    assert len(files) == 392, len(files)
    assert byte_identical(sow_fc3 / "3RD.SPOSCAR", FC3_REF / "3RD.SPOSCAR")
    # The reference set ships SPOSCAR and the forces, not the displaced
    # POSCAR files; compare them file by file when they are present.
    if len(list(FC3_REF.glob("3RD.POSCAR.*"))) == 392:
        stats = compare_poscar_dirs(sow_fc3, FC3_REF, "3RD")
        print(stats)
        assert stats["generated"] == 393, stats
        assert stats["reference"] == 393, stats
        assert stats["different"] == 0, stats
        assert stats["missing"] == 0 and stats["extra"] == 0
        assert stats["identical"] == 393


def test_sow_fourth_order_matches_reference(sow_fc4):
    files = sorted(sow_fc4.glob("4TH.POSCAR.*"))
    assert len(files) == 376, len(files)
    assert byte_identical(sow_fc4 / "4TH.SPOSCAR", FC4_REF / "4TH.SPOSCAR")
    if len(list(FC4_REF.glob("4TH.POSCAR.*"))) == 376:
        stats = compare_poscar_dirs(sow_fc4, FC4_REF, "4TH")
        print(stats)
        assert stats["generated"] == 377, stats
        assert stats["reference"] == 377, stats
        assert stats["different"] == 0, stats
        assert stats["missing"] == 0 and stats["extra"] == 0
        assert stats["identical"] == 377


# ----------------------------------------------------------------------
# reap
# ----------------------------------------------------------------------
def test_reap_third_order_matches_reference(reap_fc3):
    generated = reap_fc3 / "FORCE_CONSTANTS_3RD"
    reference = FC3_REF / "FORCE_CONSTANTS_3RD"
    assert byte_identical(generated, reference), (
        "third-order force constants are not byte identical")
    nb, _blocks = read_fc(generated)
    assert nb == 34094


def test_third_order_complete_sum_rule(reap_fc3):
    """For order 3, grouping=2 already is the complete rule C1."""
    path = reap_fc3 / "FORCE_CONSTANTS_3RD"
    c1 = sum_rule_residual(path, 3, 2)
    c1_ref = sum_rule_residual(FC3_REF / "FORCE_CONSTANTS_3RD", 3, 2)
    print("C1 (complete) order 3: {0:.6e} (reference {1:.6e})".format(
        c1, c1_ref))
    assert c1 == pytest.approx(c1_ref, rel=1e-12)
    assert c1 < 1e-2


def test_reap_fourth_order_legacy_grouping_matches_reference(
        reap_fc4_legacy):
    """The legacy grouping=2 switch still reproduces the reference."""
    generated = reap_fc4_legacy / "FORCE_CONSTANTS_4TH"
    reference = FC4_REF / "FORCE_CONSTANTS_4TH"
    assert byte_identical(generated, reference), (
        "fourth-order force constants with --grouping 2 are not byte "
        "identical to the reference")
    nb, _blocks = read_fc(generated)
    assert nb == 1522


def test_reap_fourth_order_complete_sum_rule(reap_fc4, reap_fc4_legacy):
    """
    The default grouping=3 enforces the complete sum rule C1
    (sum_l Phi_ijkl = 0 for every fixed (i, j, k)), whereas the original
    grouping=2 only enforces its double contraction C2
    (sum_{k,l} Phi_ijkl = 0 for every fixed (i, j)).

    Both are measured block by block: C1 groups blocks by the first three
    atom positions, C2 by the first two, summing the remainder.
    """
    full = reap_fc4 / "FORCE_CONSTANTS_4TH"
    legacy = reap_fc4_legacy / "FORCE_CONSTANTS_4TH"
    reference = FC4_REF / "FORCE_CONSTANTS_4TH"
    assert read_fc(full)[0] == 1522

    c1_full = sum_rule_residual(full, 4, 3)
    c1_legacy = sum_rule_residual(legacy, 4, 3)
    c1_ref = sum_rule_residual(reference, 4, 3)
    c2_full = sum_rule_residual(full, 4, 2)
    c2_legacy = sum_rule_residual(legacy, 4, 2)
    c2_ref = sum_rule_residual(reference, 4, 2)
    print("C1 (complete)   grouping=3: {0:.6e}  grouping=2: {1:.6e}  "
          "reference: {2:.6e}".format(c1_full, c1_legacy, c1_ref))
    print("C2 (contracted) grouping=3: {0:.6e}  grouping=2: {1:.6e}  "
          "reference: {2:.6e}".format(c2_full, c2_legacy, c2_ref))

    assert c1_legacy == pytest.approx(c1_ref, rel=1e-12)
    assert c2_legacy == pytest.approx(c2_ref, rel=1e-12)
    # grouping=3 removes the complete-rule residual by orders of magnitude.
    assert c1_full < 1e-2 * c1_legacy
    # The two schemes are different projections: the complete-rule result
    # does not have to satisfy C2 at the legacy level, but it should stay
    # at least comparable in magnitude.
    assert c2_full < c1_legacy


# ----------------------------------------------------------------------
# second order (harmonic) against fc2_ref
# ----------------------------------------------------------------------
@pytest.fixture(scope="session")
def sow_fc2(tmp_path_factory):
    workdir = tmp_path_factory.mktemp("sow_fc2")
    workdir.joinpath("POSCAR").write_bytes((FC2_REF / "POSCAR").read_bytes())
    run_sow(2, workdir, cutoff=FC2_CUTOFF, disp=DISP2)
    return workdir


@requires_fc2
def test_sow_second_order_sposcar_matches_phonopy(sow_fc2):
    """
    The harmonic supercell has to be phonopy's, atom for atom, so that the
    reference force constants refer to the same atoms as ifcorder's
    displaced POSCAR files.
    """
    lat_gen, pos_gen = read_poscar_positions(sow_fc2 / "2ND.SPOSCAR")
    lat_ref, pos_ref = read_poscar_positions(FC2_REF / "SPOSCAR")
    assert pos_gen.shape == pos_ref.shape
    assert np.abs(lat_gen - lat_ref).max() < 1e-12
    assert np.abs(pos_gen - pos_ref).max() < 1e-12


@requires_fc2
def test_sow_second_order_displacement_count(sow_fc2):
    """
    A pair needs one displaced atom, so the minimal set is one run per
    (atom, direction) and its opposite: three directions of the first atom
    and their two signs.
    """
    files = sorted(sow_fc2.glob("2ND.POSCAR.*"))
    assert len(files) == 6
    assert len({p.name for p in files}) == 6


@requires_fc2
def test_reap_second_order_reproduces_phonopy(sow_fc2, tmp_path):
    """
    Turn the reference harmonic constants into forces, F = -Phi.u, for
    every displacement ifcorder wrote, and check that reap gives Phi back.
    """
    fc_ref = read_phonopy_fc(FC2_REF / "FORCE_CONSTANTS")
    lat, spos = read_poscar_positions(sow_fc2 / "2ND.SPOSCAR")

    jobs = tmp_path / "jobs"
    jobs.mkdir()
    filelist = []
    for path in sorted(sow_fc2.glob("2ND.POSCAR.*"),
                       key=lambda p: int(p.name.rsplit(".", 1)[1])):
        _, displaced = read_poscar_positions(path)
        u = displaced - spos
        u -= np.round(u)                 # minimum image, fractional
        u = u @ lat                      # Cartesian displacement, in A
        target = jobs / (path.name + ".vasprun.xml")
        write_vasprun_forces(target, -np.einsum("ijab,jb->ia", fc_ref, u))
        filelist.append(str(target))

    workdir = tmp_path / "reap_fc2"
    workdir.mkdir()
    workdir.joinpath("POSCAR").write_bytes((FC2_REF / "POSCAR").read_bytes())
    run_reap(2, workdir, filelist, cutoff=FC2_CUTOFF, disp=DISP2)

    # The phonopy layout: the two atom counts, then one four-line block
    # (indices plus a 3x3) per pair of supercell atoms.
    lines = (workdir / "FORCE_CONSTANTS").read_text().splitlines()
    assert lines[0] == " 432  432"
    assert len(lines) == 1 + 4 * 432 * 432

    generated = read_phonopy_fc(workdir / "FORCE_CONSTANTS")
    assert generated.shape == fc_ref.shape
    diff = float(np.abs(generated - fc_ref).max())
    print("second order: max abs difference {0:.3e} (largest reference "
          "value {1:.3f})".format(diff, np.abs(fc_ref).max()))
    assert diff < FC2_ABS_TOL


# ----------------------------------------------------------------------
# compatibility wrappers and argument handling
# ----------------------------------------------------------------------
def test_thirdorder_wrapper_matches_cli(tmp_path, sow_fc3):
    workdir = tmp_path / "wrap3"
    workdir.mkdir()
    workdir.joinpath("POSCAR").write_bytes((FC3_REF / "POSCAR").read_bytes())
    wrapper = Path(__file__).resolve().parents[1] / "bin" / "thirdorder_vasp.py"
    subprocess.run([PYTHON, str(wrapper), "sow", "6", "6", "6", "-13",
                    "--disp-h", DISP[3]], cwd=str(workdir), check=True,
                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    cli_files = sorted(p.name for p in sow_fc3.glob("3RD*"))
    wrap_files = sorted(p.name for p in workdir.glob("3RD*"))
    assert wrap_files == cli_files
    for name in cli_files:
        assert byte_identical(workdir / name, sow_fc3 / name), name


def test_fourthorder_wrapper_matches_cli(tmp_path, sow_fc4):
    workdir = tmp_path / "wrap4"
    workdir.mkdir()
    workdir.joinpath("POSCAR").write_bytes((FC4_REF / "POSCAR").read_bytes())
    wrapper = Path(__file__).resolve().parents[1] / "bin" / "fourthorder_vasp.py"
    subprocess.run([PYTHON, str(wrapper), "sow", "6", "6", "6", "-2",
                    "--disp-h", DISP[4]], cwd=str(workdir), check=True,
                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    cli_files = sorted(p.name for p in sow_fc4.glob("4TH*"))
    wrap_files = sorted(p.name for p in workdir.glob("4TH*"))
    assert wrap_files == cli_files
    for name in cli_files:
        assert byte_identical(workdir / name, sow_fc4 / name), name


def test_format_option_selects_the_backend(tmp_path):
    """
    --format defaults to vasp and may be given either before or after the
    action.  The old spelling `ifcorder vasp sow ...`, where the code was
    a positional argument, keeps working as well.
    """

    def sow_files(name, prefix=(), suffix=()):
        workdir = tmp_path / name
        workdir.mkdir()
        workdir.joinpath("POSCAR").write_bytes(
            (FC3_REF / "POSCAR").read_bytes())
        run_ifcorder(list(prefix) + ["sow", "-n", "3", "2", "2", "2", "-1"]
                     + list(suffix), workdir)
        return {p.name: p.read_bytes() for p in workdir.glob("3RD*")}

    default = sow_files("default")
    after = sow_files("after", suffix=["--format", "vasp"])
    before = sow_files("before", prefix=["--format", "vasp"])
    legacy = sow_files("legacy", prefix=["vasp"])
    assert default, "no displacement files were written"
    assert after == default
    assert before == default
    assert legacy == default


def test_invalid_arguments_are_rejected(tmp_path):
    def run(args):
        return subprocess.run([PYTHON, str(PACKAGE_ENTRY)] + args,
                              cwd=str(tmp_path), stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True)

    out = run(["sow", "-n", "3", "6", "6", "6", "0"])
    assert out.returncode != 0 and "invalid cutoff" in out.stdout
    out = run(["sow", "-n", "3", "0", "6", "6", "-13"])
    assert out.returncode != 0 and "positive integers" in out.stdout
    out = run(["sow", "6", "6", "6", "-13"])
    assert out.returncode != 0  # --order is mandatory
    out = run(["sow", "-n", "5", "6", "6", "6", "-13"])
    assert out.returncode != 0  # unsupported order
    out = run(["sow", "-n", "3", "6", "6", "6", "-13", "--format", "qe"])
    assert out.returncode != 0  # only vasp is implemented
    out = run(["sow", "-n", "3", "6", "6", "6", "-13", "--grouping", "3"])
    assert out.returncode != 0 and "grouping" in out.stdout
    out = run(["sow", "-n", "4", "6", "6", "6", "-2", "--grouping", "0"])
    assert out.returncode != 0 and "grouping" in out.stdout


def test_reap_checks_the_number_of_files(tmp_path):
    workdir = tmp_path / "reap_bad"
    workdir.mkdir()
    workdir.joinpath("POSCAR").write_bytes((FC4_REF / "POSCAR").read_bytes())
    short = vasprun_list(4)[:10]
    proc = subprocess.run(
        [PYTHON, str(PACKAGE_ENTRY), "reap", "-n", "4", "6", "6", "6",
         "-2", "--disp-h", DISP[4]],
        cwd=str(workdir), input="\n".join(short) + "\n",
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert proc.returncode != 0
    assert "filenames were expected" in proc.stdout


# ----------------------------------------------------------------------
# order tables
# ----------------------------------------------------------------------
def test_order_tables_are_consistent():
    from ifcorder.order import (GROUPING, SIGN_TABLES, PERMUTATIONS,
                                displacement_slots, fd_denominator, ncomp,
                                nruns_per_tuple)

    shapes = {2: (2, 2), 3: (6, 3), 4: (24, 4)}
    for order in (2, 3, 4):
        assert GROUPING[order] == order - 1
        assert PERMUTATIONS[order].shape == shapes[order]
        assert ncomp(order) == 3 ** order
        assert nruns_per_tuple(order) == 2 ** (order - 1)
        assert len(SIGN_TABLES[order]) == nruns_per_tuple(order)
        # every run must use a different sign combination
        assert len(set(SIGN_TABLES[order])) == len(SIGN_TABLES[order])
        assert len(displacement_slots(order)) == order - 1
    # VASP forces are in eV/A while displacements are in nm: the
    # denominators below are those used by the original programs, written
    # in two arithmetically equivalent ways (hence the tolerance).
    assert abs(fd_denominator(2, 1e-3) - 20. * 1e-3) <= 1e-15 * 2e-2
    assert abs(fd_denominator(3, 1e-3) - 400. * 1e-3 ** 2) <= 1e-15 * 4e-4
    assert abs(fd_denominator(4, 1e-3) - 8000. * 1e-3 ** 3) <= 1e-15 * 8e-6


def test_poscar_with_atom_labels_is_accepted(tmp_path):
    """The reference POSCAR carries a label column after the coordinates."""
    from ifcorder.io_vasp import read_POSCAR

    workdir = tmp_path / "labels"
    workdir.mkdir()
    workdir.joinpath("POSCAR").write_bytes((FC3_REF / "POSCAR").read_bytes())
    cwd = os.getcwd()
    os.chdir(workdir)
    try:
        poscar = read_POSCAR(".")
    finally:
        os.chdir(cwd)
    assert poscar["positions"].shape[0] == 3
    assert poscar["positions"].shape[1] == 2
    assert list(poscar["types"]) == [0, 0]
