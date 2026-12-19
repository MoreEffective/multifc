#!/usr/bin/env python3
"""Mark the duplicate structures of an ifcorder sow batch.

Scans the ``<PREFIX>.POSCAR.*`` files written by ``ifcorder sow``, finds
the ones that describe a cell already present in the batch, writes a
``.SKIP.<name>`` marker next to each of them, builds one ``job-<number>``
directory per unique structure and emits a file list that ``ifcorder
reap`` accepts unchanged.

Run ``dedup_sow.py --help`` for the options.
"""

import os
import sys

sys.path.insert(0,
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ifcorder.dedup import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
