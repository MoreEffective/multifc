#!/usr/bin/env python3
"""Compatibility wrapper: same as `ifcorder ... --order 4 --format vasp`.

Drop-in replacement for the original Fourthorder_vasp.py: the arguments
are exactly `sow|reap na nb nc cutoff[nm/-integer]`.
"""

import os
import sys

sys.path.insert(0,
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ifcorder.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] + ["--order", "4"]))
