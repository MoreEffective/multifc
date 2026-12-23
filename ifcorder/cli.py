#  ifcorder, help compute anharmonic IFCs from minimal sets of displacements
#
#  Unified replacement for the thirdorder and fourthorder programs.
#
#  This program is free software: you can redistribute it and/or modify
#  it under the terms of the GNU General Public License as published by
#  the Free Software Foundation, either version 3 of the License, or
#  (at your option) any later version.
"""Unified command line interface for computing anharmonic IFCs."""

import argparse
import sys

from . import __version__
from .order import SUPPORTED_ORDERS
from .runner import run
from .structure import H, SYMPREC

PROG = "ifcorder"

ACTIONS = ("sow", "reap")

# Only VASP is implemented; the option exists so that further DFT codes
# can be added without changing the command line syntax again.
SUPPORTED_FORMATS = ("vasp",)
DEFAULT_FORMAT = "vasp"

USAGE = """ifcorder sow|reap -n 2|3|4 na nb nc cutoff[nm/-integer] [--format vasp] [--grouping N]

  The order of the force constants is selected with -n/--order:

    ifcorder sow  -n 2 6 6 6 -13            second-order (harmonic) IFCs
    ifcorder reap -n 2 6 6 6 -13 < filelist
    ifcorder sow  -n 3 6 6 6 -13            third-order force constants
    ifcorder reap -n 3 6 6 6 -13 < filelist
    ifcorder sow  -n 4 6 6 6 -2             fourth-order force constants
    ifcorder reap -n 4 6 6 6 -2 --grouping 2 < filelist

  cutoff may be a distance in nm or, if negative, minus the index of the
  neighbor shell whose radius should be used automatically.

  --format selects the DFT code whose output is read; it defaults to
  "vasp", which reads POSCAR and vasprun.xml.  It may be given either
  before or after the action.

  --grouping N (reap only) sets how many leading atom indices the
  translational sum rule holds fixed; the remaining order - N indices
  are summed.  It defaults to order - 1, the complete acoustic sum rule.
  --grouping 2 restores the grouping of the original thirdorder and
  fourthorder programs; for fourth order that is only a double
  contraction of the complete rule.

  reap writes the constants to the file named after the order:
  FORCE_CONSTANTS for the harmonic case (phonopy layout, the format
  phonopy and ShengBTE exchange) and FORCE_CONSTANTS_3RD /
  FORCE_CONSTANTS_4TH for the anharmonic ones (ShengBTE block layout)."""


def _add_arguments(parser, fmt_default):
    """Attach the arguments that both actions share."""
    parser.add_argument("na", type=int, help="supercell size along a")
    parser.add_argument("nb", type=int, help="supercell size along b")
    parser.add_argument("nc", type=int, help="supercell size along c")
    parser.add_argument("cutoff",
                        help="interaction range in nm, or -<n> for the nth "
                             "neighbor shell")
    parser.add_argument("-n", "--order", type=int, choices=SUPPORTED_ORDERS,
                        required=True,
                        help="order of the force constants (2, 3 or 4)")
    parser.add_argument("--amplitude", type=float, default=H, dest="disp",
                        help="magnitude of the finite displacements in nm "
                             "(default: {0})".format(H))
    parser.add_argument("--symprec", type=float, default=SYMPREC,
                        help="tolerance of the symmetry search "
                             "(default: {0})".format(SYMPREC))
    parser.add_argument("--grouping", type=int, default=None,
                        help="number of leading atom indices held fixed "
                             "by the translational sum rule (default: "
                             "order-1, the complete rule; pass 2 for the "
                             "legacy third/fourth-order behavior)")
    add_format_option(parser, fmt_default)


def add_format_option(parser, default):
    """
    Add --format to a parser.

    The subcommand parsers use argparse.SUPPRESS as their default so that
    an explicit --format given before the action is not overwritten.
    """
    parser.add_argument("--format", "-f", dest="fmt",
                        choices=SUPPORTED_FORMATS, default=default,
                        help="DFT code whose input/output files are used "
                             "(default: {0})".format(DEFAULT_FORMAT))
    return parser


def build_parser():
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="Compute second-, third- or fourth-order interatomic "
                    "force constants from a minimal set of displacements.",
        epilog=USAGE,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version",
                        version="{0} {1}".format(PROG, __version__))
    add_format_option(parser, DEFAULT_FORMAT)
    actions = parser.add_subparsers(dest="action", required=True,
                                    metavar="sow|reap")
    sow = actions.add_parser("sow", help="write the displacement files")
    _add_arguments(sow, argparse.SUPPRESS)
    reap = actions.add_parser("reap",
                              help="collect the forces and write the "
                                   "force constants")
    _add_arguments(reap, argparse.SUPPRESS)
    return parser


def normalize_argv(argv):
    """
    Accept the legacy spelling `ifcorder vasp sow ...`, where the DFT code
    was a positional argument, by turning it into --format.
    """
    argv = list(argv)
    if argv and argv[0] in SUPPORTED_FORMATS and argv[0] not in ACTIONS:
        fmt = argv.pop(0)
        if not any(a in ("-f", "--format") or a.startswith("--format=")
                   for a in argv):
            argv = ["--format", fmt] + argv
    return argv


def main(argv=None):
    argv = normalize_argv(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(argv)
    return run(order=args.order, action=args.action, na=args.na,
               nb=args.nb, nc=args.nc, cutoff=args.cutoff, disp=args.disp,
               symprec=args.symprec, fmt=args.fmt, grouping=args.grouping)
