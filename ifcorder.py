#!/usr/bin/env python3
"""Executable entry point.

This file only re-executes the package with `python -m ifcorder`.

Importing `ifcorder.cli` directly from here cannot be made robust: the
package and this script share the name "ifcorder", so as soon as this
file is reached through a symbolic link (or run from inside the package
directory) `import ifcorder` resolves to *this file* instead of the
package and fails with "'ifcorder' is not a package".  Going through
`-m ifcorder` sidesteps the clash entirely, and realpath() makes it work
through symbolic links as well.
"""

import os
import sys

_HERE = os.path.dirname(os.path.realpath(__file__))
_PYTHONPATH = _HERE
if os.environ.get("PYTHONPATH"):
    _PYTHONPATH += os.pathsep + os.environ["PYTHONPATH"]
os.environ["PYTHONPATH"] = _PYTHONPATH
os.execv(sys.executable,
         [sys.executable, "-m", "ifcorder"] + sys.argv[1:])
