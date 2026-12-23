# ifcorder

Unified tool for computing **second-, third- and fourth-order** interatomic
force constants (IFCs) from a minimal set of displacements.

`ifcorder` merges the two earlier programs `thirdorder_vasp.py` and
`Fourthorder_vasp.py`, which were implementations of the same algorithm
specialized for tuples of three and four atoms.  That algorithm is also
valid for tuples of two atoms, i.e. for the harmonic constants, so the
second order is supported as well.  Everything that is
common is now implemented once; everything that depends on the order of
the force constants lives in a single table, `ifcorder/order.py`.

## Installation

Requirements: **Python >= 3.9** with **numpy, scipy, spglib**, and for the
accelerated build a **Rust toolchain** (only needed to compile, not to run).
The pure Python implementation needs no compiler at all; the Rust extension
is optional and is used automatically when present.  Pick the route that
matches the target machine.

### 1. From source with the Rust extension (recommended)

On a workstation or on a cluster that has Rust, from the repository root:

```
# one-time setup of the toolchain (Linux also needs a C linker and the
# Python development headers, e.g. apt install build-essential python3-dev)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

python3 -m pip install .        # builds the extension and installs `ifcorder`
ifcorder --version
```

`pip` fetches `maturin` itself in an isolated build environment; if you
prefer `python3 -m pip install --no-build-isolation .`, install it first
with `python3 -m pip install maturin`.  Run the install inside a virtual
environment (`python3 -m venv ~/venvs/ifcorder`) if you do not want to
touch the system Python.

For development without installing, `./build_rs.sh` compiles the extension
and places `ifcorder/_core.abi3.so` inside the package; the source tree can
then be run directly:

```
python3 ifcorder.py sow -n 3 6 6 6 -13     # or: PYTHONPATH=. python3 -m ifcorder ...
```

### 2. Prebuilt wheel for a cluster (build once, install everywhere)

The cluster usually has no compiler or no network on the compute nodes, so
build the wheel on one machine with the **same OS and CPU architecture** as
the cluster and copy it over:

```
# build machine, in the repository root (needs Rust; pip install maturin)
python3 -m maturin build --release -o dist
scp dist/ifcorder-1.0-cp39-abi3-*.whl cluster:~/

# cluster (no compiler needed)
python3 -m pip install --user ~/ifcorder-1.0-cp39-abi3-*.whl
export PATH="$HOME/.local/bin:$PATH"       # pip --user installs scripts here
ifcorder --version
```

The wheel is abi3 (`cp39-abi3`): one build covers every Python >= 3.9, and
it bundles no dependency on numpy or scipy headers.  It is **not**
portable across operating systems or CPU architectures (a Linux wheel will
not run on macOS and an x86_64 wheel will not run on aarch64), so build one
wheel per platform; on Linux `maturin build` emits a manylinux wheel that
runs on any recent glibc.  If the cluster stack is older than that, compile
there with route 1.  In batch jobs `~/.local/bin` may not be on `PATH`;
either export it in the job script or use a virtual environment.

### 3. Pure Python only (no Rust at all)

```
python3 -m pip install -r requirements.txt
python3 ifcorder.py --help
```

The script `ifcorder.py` re-executes `python -m ifcorder` with the source
directory on `PYTHONPATH`, so it works from any directory, also through a
symbolic link placed in `~/.local/bin`.  This is the reference
implementation: it produces the same results as the Rust backend on the
bit-exact paths, but is 8-28x slower (114x for fourth-order `--grouping 3`).
The command `ifcorder` from routes 1 and 2 is the same program with the
extension compiled in; set `IFCORDER_BACKEND=python` to force this fallback
even when the extension is installed.

### Verifying the installation

```
ifcorder --version
python3 -c "import ifcorder.backend as b; print('Rust extension active:', b.enabled())"

mkdir /tmp/try && cd /tmp/try && cp <path-to>/fc3_ref/POSCAR .
ifcorder sow -n 2 2 2 2 -2      # writes 2ND.SPOSCAR and 2ND.POSCAR.1..4
```

For the full validation against the reference data sets run
`python3 -m pytest tests -v -s` (needs `pip install pytest`) or
`tests/run.sh`; the reference directories `fc3_ref/` and `fc4_ref/` must be
next to the repository.  `IFCORDER_BACKEND=python python3 -m pytest tests`
repeats the suite on the reference implementation (about 9 minutes instead
of 1).

## Usage

```
ifcorder sow|reap -n 2|3|4 na nb nc cutoff[nm/-integer] [--format vasp] [--grouping N]
```

* `-n/--order 2|3|4` picks the order of the force constants (mandatory).
  `2` gives the harmonic constants, `3` and `4` the anharmonic ones.
* `cutoff` is an interaction range in nm, or `-<n>` to use the radius of
  the `n`-th neighbor shell automatically.
* `--format/-f` selects the DFT code whose files are read; it defaults to
  `vasp` (POSCAR + vasprun.xml) and may be written before or after the
  action.  Only `vasp` is implemented so far.
* `--amplitude` sets the displacement amplitude in nm (default `1e-3`, the
  value used by the original programs).
* `--symprec` sets the tolerance of the symmetry search (default `1e-5`).
* `--grouping N` sets how many leading atom indices are held fixed by the
  translational sum rule on `reap`; the remaining `order - N` indices are
  summed.  It defaults to `order - 1`, the complete acoustic sum rule
  (e.g. `sum_l Phi_ijkl = 0`).  `--grouping 2` restores the behavior of
  the original `thirdorder`/`fourthorder` programs, which for fourth
  order only enforced the double contraction `sum_{k,l} Phi_ijkl = 0`.

Examples:

```
ifcorder sow  -n 2 6 6 6 -13            # harmonic constants, 13th neighbours
ifcorder sow  -n 3 6 6 6 -13            # third order, 13th neighbours
ifcorder sow  -n 4 6 6 6 -2             # fourth order, 2nd neighbours
ifcorder sow  -n 3 6 6 6 0.999542 --amplitude 0.0015
ifcorder --format vasp sow -n 3 6 6 6 -13     # the backend, spelled out

find job* -name vasprun.xml | sort -n | ifcorder reap -n 3 6 6 6 -13

find job* -name vasprun.xml | sort -n > filelist
ifcorder reap -n 3 6 6 6 -13 < filelist

# fourth order with the original sum-rule grouping (matches the reference)
ifcorder reap -n 4 6 6 6 -2 --grouping 2 < filelist
```

The older spelling `ifcorder vasp sow ...`, where the code was a
positional argument, is still accepted and means the same as
`--format vasp`.

`reap` expects, on standard input, the list of `vasprun.xml` files in the
same order in which `sow` numbered them, and writes the constants to a
file named after the order.  The harmonic ones go to `FORCE_CONSTANTS` in
the phonopy layout (the two atom counts, then one 3x3 block per pair of
supercell atoms — the format phonopy and ShengBTE exchange); the
anharmonic ones go to `FORCE_CONSTANTS_3RD` / `FORCE_CONSTANTS_4TH` in the
ShengBTE block layout.

### Calling it from anywhere

`ifcorder.py` at the top of this directory is the entry point.  It only
re-executes the package with `python -m ifcorder`, after resolving its
own **real** path, so it can be linked into any directory that is on
`$PATH` — including links with a `.py` suffix, which would otherwise
shadow the package (`'ifcorder' is not a package`).

### Rust acceleration backend

The numerical kernels that dominate the run time are also implemented in
Rust and exposed as the extension module `ifcorder._core` (sources in
`rs/`, built with PyO3 and maturin as an abi3 wheel for Python >= 3.9).
When the extension can be imported it is used automatically.  Set
`IFCORDER_BACKEND=python` to force the pure Python code (the reference
implementation, also used for differential testing) or
`IFCORDER_BACKEND=rust` to require the extension.

What runs in Rust:

* Gaussian elimination (`numeric.gaussian`), `SymmetryOperations.map_supercell`,
  the wedge reduction and `build_list` (the per-class `np.dot` products
  stay in numpy so the platform BLAS rounding is unchanged);
* the assembly of the reconstruction linear system (`aa`, `aphilist`),
  the automatic cutoff `calc_frange`, the `FORCE_CONSTANTS*` formatting
  and writing, the parallel `vasprun.xml` parser and the displaced POSCAR
  writer (SHA1 header included);
* for the huge fourth-order `--grouping 3` system: a compressed CSC of
  the row-scaled matrix (only the ~20 500 nonzero columns of 30 232 088
  are stored) and a Rust port of scipy's LSQR on it.

Fidelity: the exact paths reproduce the Python arithmetic operation by
operation (same loop order, IEEE f64, same accumulation order into
scipy's coo->csr, same numpy/BLAS calls for the small products that fix
the last digits).  The output files of `sow`, `FORCE_CONSTANTS`,
`FORCE_CONSTANTS_3RD` and `FORCE_CONSTANTS_4TH --grouping 2` are byte
identical to the reference data sets and to the pure Python backend (see
`tests/test_backend.py` for the differential tests).  `--grouping 3` is
numerically equivalent rather than bit-identical (accepted trade-off:
scipy's own LSQR iterate depends on the BLAS reduction order).  On the
reference the 1522 blocks give a complete-sum-rule residual of
`9.83e-4` (Python baseline `1.95e-3`), the on-site block is `-42.72339`
(baseline `-42.72338`), and the largest block difference to the Python
baseline is `0.0023`, i.e. 0.005 % of the largest constant.

Building and installing is described in "Installation" above.

Measured on the 6x6x6 Si reference (432 atoms, Xeon E5-2697 v2, macOS):

| Command | pure Python | Rust |
| --- | --- | --- |
| `sow -n 3 6 6 6 -13` | 8.0 s | 1.0 s |
| `sow -n 4 6 6 6 -2` | 48.3 s | 1.7 s |
| `reap -n 3 ... -13` | 44.4 s | 5.1 s |
| `reap -n 4 ... -2 --grouping 2` | 58.3 s | 2.5 s |
| `reap -n 4 ... -2 --grouping 3` | 261.6 s | 2.3 s |

## How the two programs were merged

| Old location | New location | Handling |
| --- | --- | --- |
| `thirdorder_common.gen_SPOSCAR`, `calc_dists`, `calc_frange` | `ifcorder/structure.py` | shared (the two versions were identical) |
| `thirdorder_common.move_two_atoms`, `Fourthorder_common.move_three_atoms` | `structure.move_atoms(poscar, pairs)` | one function, any number of displaced atoms |
| `thirdorder_core.SymmetryOperations`, `Fourthorder_core.SymmetryOperations` | `ifcorder/symmetry.py` | shared, spglib via its Python API |
| `thirdorder_core.Wedge`, `Fourthorder_core.Wedge` | `ifcorder/wedge.py` | one class parameterized by the order |
| `reconstruct_ifcs` (both) | `ifcorder/reconstruct.py` | one function parameterized by the order |
| `gaussian` (both) | `ifcorder/numeric.py` | shared (the two copies were identical) |
| `write_ifcs` (both) | `ifcorder/write_ifcs.py` | one function parameterized by the order |
| `read_POSCAR`, `write_POSCAR`, `normalize_SPOSCAR`, `read_forces`, `build_unpermutation` (both) | `ifcorder/io_vasp.py` | shared |
| the two `__main__` blocks | `ifcorder/runner.py` + `ifcorder/cli.py` | one workflow, order taken from `order.py` |

Order-dependent quantities are collected in `ifcorder/order.py`:
permutation tables, sign tables of the displacements, output file
prefixes, number of runs per irreducible tuple, the finite-difference
denominator, and the numerical format of the force constants.  Their
sequencing was copied verbatim from the original sources, because it
determines the numbering of the displacement files and the ordering of
the blocks in the output files.

The second order needed no new algorithm: it is the same reduction with
`N = 2`, so only entries in those tables and a writer emitting the phonopy
layout had to be added.

## Differences with respect to the original programs

1. **Displacement amplitude is an option.**  The originals hard-coded
   `H = 1e-3 nm`.  It is now `--amplitude`, still defaulting to `1e-3`.
2. **POSCAR files with atom labels are accepted.**  Tools such as VASPKIT
   append a label to the coordinate lines (`0.0 0.0 0.0 Si001`), which
   the original reader rejected.
3. **Memory.**  The fourth-order reconstruction used to allocate a dense
   `(3,3,3,3,natoms,ntot,ntot,ntot)` tensor; for the reference system
   (432 atoms) that is about 105 GB.  Only the tuples covered by the
   wedge ever take a nonzero value, so the tensor is now stored sparsely
   (a missing tuple means zero, exactly like an untouched entry of the
   dense array).  The same applies to the transformation array, which no
   longer pre-allocates `nperm x nsyms` images per class.  The
   third-order reconstruction of the reference set now peaks at about
   3 GB.
4. **No compiled extension.**  Symmetry is obtained from `spglib` through
   its Python API instead of linking the spglib C library from Cython.
5. **Second order included.**  The originals left the harmonic constants
   to phonopy and only computed the anharmonic ones; here `-n 2` produces
   the `FORCE_CONSTANTS` file from the same machinery.
6. **Sum-rule grouping is explicit, with the complete rule as default.**
   Both original programs hard-coded a grouping of 2, i.e. they fixed the
   first two atom indices and summed over the rest.  For third order that
   is already the complete acoustic sum rule; for fourth order it fixes
   `(i, j)` and sums over both `k` and `l`, which is only a double
   contraction of `sum_l Phi_ijkl = 0`.  Here `--grouping N` selects how
   many leading indices are held fixed, defaulting to `order - 1` (the
   complete rule).  `--grouping 2` restores the original behavior; use it
   to reproduce the fourth-order reference data.  See the validation
   section for the numerical effect.

## Validation against the reference data sets

Run `tests/run.sh` (or `python -m pytest tests -v`).

All three reference sets are silicon in a 6x6x6 supercell (432 atoms).
The third-order set was generated with a displacement amplitude of
**0.0015 nm** and the fourth-order set with **0.004 nm**; the fourth-order
set is a deduplicated batch whose 376 displacements are listed in
`fc4_ref/dedup/dedup_filelist.txt`:

```
fc2_ref/     1 displacement (phonopy)                   FORCE_CONSTANTS, 432 x 432 pairs
fc3_ref/   392 displacement files  (4 x 98 patterns)   FORCE_CONSTANTS_3RD, 34094 blocks
fc4_ref/   376 displacement files  (8 x 47 patterns)   FORCE_CONSTANTS_4TH,   1522 blocks
```

The cutoffs (`-13` -> 0.9995 nm and `-2` -> 0.4200 nm) were recovered
from the number of blocks in the reference files.  The harmonic set needs
a single displacement because the site symmetry of the displaced atom (the
three-fold axes along `<111>`) already permutes the three Cartesian
directions among themselves; ifcorder needs six — the three directions of
the first atom and their opposites — and a cutoff wide enough (1.7 nm) to
keep every pair.

Results:

| Check | Result |
| --- | --- |
| `sow -n 2 6 6 6 1.7 --amplitude 0.0015` | `2ND.SPOSCAR` reproduces `fc2_ref/SPOSCAR` to `3e-16` |
| `reap -n 2` over harmonic forces synthesised from `fc2_ref/FORCE_CONSTANTS` | `FORCE_CONSTANTS` reproduces the reference to `1e-11` absolute (`8e-13` of the largest value) |
| `sow -n 3 6 6 6 -13 --amplitude 0.0015` | 393 files (SPOSCAR + 392 displacements); `3RD.SPOSCAR` **byte identical** to `fc3_ref` |
| `sow -n 4 6 6 6 -2 --amplitude 0.004` | 377 files (SPOSCAR + 376 displacements); `4TH.SPOSCAR` **byte identical** to `fc4_ref` |
| `reap -n 3` over the 392 reference `vasprun.xml` | `FORCE_CONSTANTS_3RD` **byte identical** (34094 blocks) |
| `reap -n 4 --amplitude 0.004 --grouping 2` over the dedup list | `FORCE_CONSTANTS_4TH` **byte identical** (1522 blocks) |
| `reap -n 4 --amplitude 0.004` (default `--grouping 3`) | complete sum rule `sum_l Phi_ijkl = 0` is enforced; differs from the reference, see below |

`fc2_ref` carries no `vasprun.xml` to replay — phonopy's single
displacement is not one of ifcorder's — so the harmonic forces are
synthesised from the reference constants with `F = -Phi.u` and `reap` has
to give that tensor back.  The `1e-11` reached that way is the rounding of
the fifteen decimals the reference file stores, not a limit of the
algorithm.

One algorithmic difference is worth spelling out.  The anharmonic
reconstruction enforces the translational sum rule with the least-squares
compensation of the original programs: a system with `nrows` equations in
`ncols` unknowns.  For a triplet and a quartet `ncols` is large (at least
`natoms * ntot * 27`) and scipy stops the solve early, so the compensation
stays a small perturbation.  For a pair the same system has only
`natoms * 9` unknowns, is solved outright, and the correction it returns
is almost exactly `-aphilist` — it erases the constants rather than
adjusting them.  The harmonic case therefore uses the explicit
smallest-norm projection onto `sum_j Phi_ij = 0` instead, which leaves an
already invariant set untouched.

The fourth-order sum-rule grouping changes the result substantially.
With `--grouping 2` (reference behavior) the enforced constraint is the
double contraction C2 (`sum_{k,l} Phi_ijkl = 0` for fixed `(i, j)`, 69 984
unknowns); its residual is `6.2e-4` for the reference, while the complete
rule C1 (`sum_l Phi_ijkl = 0` for fixed `(i, j, k)`) has residual `3.75`
because the force constants are truncated.  With the default
`--grouping 3` the solver has 30 233 088 unknowns and C1 drops to
`2.0e-3` (default lsqr stopping), but every block moves: the on-site
`Phi_xxxx` goes from `-38.2629` to `-42.7234` (-11.7 %), the largest
block difference is `4.46`, and the relative Frobenius change is
`1.2e-2`.  The reference is therefore only reproduced with
`--grouping 2`; the default grouping 3 enforces the complete rule on the
truncated support, which shifts part of the missing long-range sum into
the short-range constants.  Cost on the 432-atom reference: 250 s versus
50 s for `--grouping 2` with the pure Python backend, and 2.3 s versus
2.5 s with the Rust backend; the grouping-3 numbers quoted above are
those of the Python baseline (the Rust solver is numerically equivalent,
with C1 residual `9.83e-4`).
