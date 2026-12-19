#!/bin/sh
# Run the full validation of ifcorder against fc3_ref/ and fc4_ref/.
#
# The suite builds the wedges from scratch for both orders, so it takes a
# few minutes.
set -e
cd "$(dirname "$0")/.."
# Use $PYTHON if the caller set it, otherwise the python3 (or python) on
# PATH --- never a machine-specific absolute path.
PYTHON=${PYTHON:-$(command -v python3 || command -v python)}
exec "$PYTHON" -m pytest tests -v -s
