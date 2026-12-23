#!/bin/sh
# Build the Rust acceleration module (ifcorder._core) and place it inside
# the Python package directory.  Requires a Rust toolchain (cargo) and
# maturin (pip install maturin).
set -e
cd "$(dirname "$0")"
python3 -m maturin build --release -o dist
python3 - <<'PY'
import glob
import zipfile
from pathlib import Path

wheels = sorted(glob.glob("dist/ifcorder-*.whl"))
assert wheels, "no wheel was built"
with zipfile.ZipFile(wheels[-1]) as z:
    for name in z.namelist():
        if name.startswith("ifcorder/_core") and (
                name.endswith(".so") or name.endswith(".pyd")):
            out = Path("ifcorder") / Path(name).name
            out.write_bytes(z.read(name))
            print("placed", out)
PY
