# multifc

Unified tool for computing **second-, third- and fourth-order** interatomic
force constants (IFCs) from a minimal set of finite displacements.

`multifc` merges and generalizes the earlier `thirdorder_vasp.py` and
`Fourthorder_vasp.py` programs into one order-parameterized workflow:

* `multifc sow -n 2|3|4 ...` writes a symmetry-reduced set of displaced
  supercells (POSCAR);
* run the DFT calculations (VASP);
* `multifc reap -n 2|3|4 ...` collects the forces from `vasprun.xml` and
  reconstructs the force constants.

Highlights:

* one implementation for orders **2, 3 and 4** (`-n 2` gives the harmonic
  constants, `-n 3` / `-n 4` the anharmonic ones);
* outputs `FORCE_CONSTANTS` in the phonopy layout (2nd order) and
  `FORCE_CONSTANTS_3RD` / `FORCE_CONSTANTS_4TH` in the ShengBTE block
  layout (3rd / 4th order);
* configurable displacement amplitude (`--amplitude`, nm) and enforcement of
  the translational sum rule (`--grouping N`);
* a pure Python reference implementation plus an optional Rust extension
  (PyO3, abi3 wheel) that accelerates the heavy kernels (8-114x measured);
* memory-lean reconstruction: sparse storage instead of multi-GB dense
  tensors.

Usage, options, backend details, benchmarks and validation notes are in
[Manual.md](Manual.md).

## Testing status

The program has so far been tested **only on silicon (Si) systems** (and
only on VASP output): the 2nd-, 3rd- and 4th-order reference sets of a
6x6x6 supercell (432 atoms) and the 2-atom Si cell in `tests/data/POSCAR`.
Other materials, crystal symmetries and DFT codes have not been validated.
Before relying on results for another system, check the translational sum
rules and compare a small case against known force constants.

## Installation

Requirements: **Python >= 3.9** with **numpy, scipy, spglib**, and for the
accelerated build a **Rust toolchain** (only needed to compile, not to run).
The pure Python implementation needs no compiler; the Rust extension is
optional and is used automatically when present.

### 1. From source with the Rust extension (recommended)

From the repository root:

```
# one-time setup of the toolchain (Linux also needs a C linker and the
# Python development headers, e.g. apt install build-essential python3-dev)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

python3 -m pip install .        # builds the extension and installs `multifc`
multifc --version
```

`pip` fetches `maturin` itself in an isolated build environment; for
`python3 -m pip install --no-build-isolation .` install it first with
`python3 -m pip install maturin`.  Use a virtual environment
(`python3 -m venv ~/venvs/multifc`) if you do not want to touch the system
Python.

For development without installing, `./build_rs.sh` compiles the extension
into `multifc/_core.abi3.so`; the source tree can then be run directly:

```
python3 multifc.py sow -n 3 6 6 6 -13
```

### 2. Prebuilt wheel for a cluster (build once, install everywhere)

Build the wheel on one machine with the **same OS and CPU architecture** as
the cluster and copy it over:

```
# build machine, in the repository root (needs Rust; pip install maturin)
python3 -m maturin build --release -o dist
scp dist/multifc-1.0-cp39-abi3-*.whl cluster:~/

# cluster (no compiler needed)
python3 -m pip install --user ~/multifc-1.0-cp39-abi3-*.whl
export PATH="$HOME/.local/bin:$PATH"       # pip --user installs scripts here
multifc --version
```

The wheel is abi3 (`cp39-abi3`): one build covers every Python >= 3.9 and
needs no numpy or scipy headers at build time.  It is **not** portable
across operating systems or CPU architectures, so build one wheel per
platform; on Linux `maturin build` emits a manylinux wheel for recent glibc.
In batch jobs `~/.local/bin` may not be on `PATH`; export it in the job
script or use a virtual environment.

### 3. Pure Python only (no Rust at all)

```
python3 -m pip install -r requirements.txt
python3 multifc.py --help
```

`multifc.py` works from any directory (also via a symlink in `~/.local/bin`)
and runs the reference implementation: same results as the Rust backend on
all bit-exact paths, 8-28x slower (114x for fourth-order `--grouping 3`).
Set `MULTIFC_BACKEND=python` to force the pure Python fallback even when the
extension is installed, or `MULTIFC_BACKEND=rust` to require it.

### Verifying the installation

```
multifc --version
python3 -c "import multifc.backend as b; print('Rust extension active:', b.enabled())"

mkdir /tmp/try && cd /tmp/try
cp <path-to>/multifc/tests/data/POSCAR .
multifc sow -n 2 2 2 2 -2        # writes 2ND.SPOSCAR and 2ND.POSCAR.1..4
```

Run the tests with `python3 -m pytest tests -v` (`pip install pytest`).
Tests that compare against the reference data sets are skipped unless the
private `fc2_ref/`, `fc3_ref/`, `fc4_ref/` directories are placed next to
the repository; everything else, including the Rust-vs-Python differential
tests, runs without them.  See [Manual.md](Manual.md) for details.

## License

GPL-3.0-or-later.  `multifc` is derived from the GPLv3-or-later `thirdorder`
program (Copyright (C) 2012-2018 Wu Li, Jesús Carrete Montaña, Natalio Mingo
Bisquert, Antti J. Karttunen and Genadi Naydenov) and the `fourthorder`
program (Copyright (C) 2021 Zherui Han, Xiaolong Yang, Wu Li, Tianli Feng and
Xiulin Ruan); see the `LICENSE` file.
