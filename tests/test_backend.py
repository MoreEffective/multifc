"""Differential tests: Rust backend vs pure Python backend.

The compiled extension is optional; when it is not built these tests are
skipped and the rest of the suite exercises the pure Python path.  When it
is present, every check compares the Rust output byte for byte with the
pure Python reference implementation on the same input.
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

from utils import (FIXTURE_POSCAR, PACKAGE_ENTRY, PYTHON,
                   write_vasprun_forces)  # noqa: E402

try:
    from sowreap import _core  # noqa: F401
    HAVE_CORE = True
except Exception:  # pragma: no cover - depends on the build
    HAVE_CORE = False

pytestmark = pytest.mark.skipif(not HAVE_CORE, reason="Rust extension not built")


def _run(args, workdir, backend, stdin=None):
    env = dict(os.environ)
    env["SOWREAP_BACKEND"] = backend
    return subprocess.run([PYTHON, PACKAGE_ENTRY] + args, cwd=str(workdir),
                          input=stdin, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, env=env)


def test_gaussian_is_bit_identical():
    import sowreap.backend as bk
    from sowreap.numeric import gaussian

    rng = np.random.default_rng(11)
    core = bk._CORE
    try:
        for rows, cols in [(10, 5), (5, 10), (27, 27), (81, 81), (200, 81),
                           (1200, 27), (1, 1), (2, 3)]:
            a = rng.standard_normal((rows, cols))
            a[rng.random(a.shape) < 0.6] = 0.0
            if rows > 1:
                a[1] = a[0] * 0.5
            bk._CORE = None
            b_ref, ind_ref = gaussian(a.copy())
            bk._CORE = core
            b_rs, ind_rs = gaussian(a.copy())
            assert np.array_equal(b_ref, b_rs)
            assert np.array_equal(ind_ref, ind_rs)
            assert b_ref.dtype == b_rs.dtype and ind_ref.dtype == ind_rs.dtype
    finally:
        bk._CORE = core


def test_map_supercell_is_bit_identical():
    if not FIXTURE_POSCAR.is_file():
        pytest.skip("test fixture POSCAR not available")
    import sowreap.backend as bk
    from sowreap.io_vasp import read_POSCAR
    from sowreap.structure import gen_SPOSCAR
    from sowreap.symmetry import SymmetryOperations

    cwd = os.getcwd()
    os.chdir(str(FIXTURE_POSCAR.parent))
    try:
        poscar = read_POSCAR(".")
    finally:
        os.chdir(cwd)
    symops = SymmetryOperations(poscar["lattvec"], poscar["types"],
                                poscar["positions"].T, 1e-5)
    core = bk._CORE
    try:
        for size in [(2, 2, 2), (2, 3, 4), (4, 4, 4)]:
            sp = gen_SPOSCAR(poscar, *size)
            bk._CORE = None
            ref = symops.map_supercell(sp)
            bk._CORE = core
            got = symops.map_supercell(sp)
            assert np.array_equal(ref, got), size
            assert ref.dtype == got.dtype
    finally:
        bk._CORE = core


# The fourth order is not parametrised here: the pure Python wedge takes
# about a minute for order 4 even on a tiny cell (the linear systems have
# size 81 with thousands of rows for every class).  Its Rust path is
# covered byte for byte by the reference tests in test_reference.py.
@pytest.mark.parametrize("order,cutoff", [(2, "1.0"), (3, "-1")])
def test_small_system_outputs_match_python(tmp_path, order, cutoff):
    """sow files and reap output of a 2x2x2 cell, Python vs Rust."""
    if not FIXTURE_POSCAR.is_file():
        pytest.skip("test fixture POSCAR not available")
    prefix = {2: "2ND", 3: "3RD", 4: "4TH"}[order]
    fcname = {2: "FORCE_CONSTANTS", 3: "FORCE_CONSTANTS_3RD",
              4: "FORCE_CONSTANTS_4TH"}[order]
    py_dir = tmp_path / "py"
    rs_dir = tmp_path / "rs"
    py_dir.mkdir()
    rs_dir.mkdir()
    poscar_bytes = FIXTURE_POSCAR.read_bytes()
    for d in (py_dir, rs_dir):
        (d / "POSCAR").write_bytes(poscar_bytes)
    sow_args = ["sow", "-n", str(order), "2", "2", "2", cutoff,
                "--amplitude", "0.0015"]
    p_py = _run(sow_args, py_dir, "python")
    p_rs = _run(sow_args, rs_dir, "rust")
    assert p_py.returncode == 0, p_py.stdout[-2000:]
    assert p_rs.returncode == 0, p_rs.stdout[-2000:]
    names_py = sorted(p.name for p in py_dir.glob(prefix + "*"))
    names_rs = sorted(p.name for p in rs_dir.glob(prefix + "*"))
    assert names_py == names_rs
    for name in names_py:
        assert (py_dir / name).read_bytes() == (rs_dir / name).read_bytes(), name
    files = sorted(py_dir.glob(prefix + ".POSCAR.*"),
                   key=lambda p: int(p.name.rsplit(".", 1)[1]))
    assert files
    rng = np.random.default_rng(5)
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    filelist = []
    for path in files:
        lines = path.read_text().splitlines()
        natoms = sum(int(x) for x in lines[6].split())
        target = jobs / (path.name + ".vasprun.xml")
        write_vasprun_forces(target, rng.standard_normal((natoms, 3)) * 0.05)
        filelist.append(str(target))
    stdin = "\n".join(filelist) + "\n"
    reap_args = ["reap", "-n", str(order), "2", "2", "2", cutoff,
                 "--amplitude", "0.0015"]
    r_py = _run(reap_args, py_dir, "python", stdin=stdin)
    r_rs = _run(reap_args, rs_dir, "rust", stdin=stdin)
    assert r_py.returncode == 0, r_py.stdout[-2000:]
    assert r_rs.returncode == 0, r_rs.stdout[-2000:]
    assert (py_dir / fcname).read_bytes() == (rs_dir / fcname).read_bytes()
