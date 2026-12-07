"""OpenFF parameters for a SMILES ligand: gaff_params.py with OpenFF as the default.

OpenFF shares GAFF2's functional forms, so one module, gaff_params.py,
parameterizes, caches and reads both; the ligand force field is an argument
there. This is its OpenFF entry point, not a second implementation:

    python openff_params.py "CC1CCCCC1"                  # openff-2.2.1
    python openff_params.py --ligand-ff openff-2.3.0 --out ligand.json "CC1CCCCC1"

Run it as a FILE, like gaff_params.py, where boonza, the OpenFF toolkit and
AmberTools are installed.
"""

from __future__ import annotations

import sys

try:
    from . import gaff_params as _gp
except ImportError:  # run as a file: no package around it
    import importlib.util
    from pathlib import Path

    _spec = importlib.util.spec_from_file_location(
        "gaff_params", Path(__file__).with_name("gaff_params.py"))
    _gp = importlib.util.module_from_spec(_spec)
    sys.modules.setdefault("gaff_params", _gp)
    _spec.loader.exec_module(_gp)

#: The OpenFF release taken when none is named.
DEFAULT_OPENFF = "openff-2.2.1"


def parameters_for(smiles: str, *, ligand_ff: str = DEFAULT_OPENFF, **kwargs):
    """gaff_params.parameters_for, for an OpenFF force field."""
    return _gp.parameters_for(smiles, ligand_ff=ligand_ff, **kwargs)


def compute(smiles: str, *, ligand_ff: str = DEFAULT_OPENFF, **kwargs):
    """gaff_params.compute, for an OpenFF force field."""
    return _gp.compute(smiles, ligand_ff=ligand_ff, **kwargs)


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    if not any(a in ("--ligand-ff", "--ligand_ff") for a in argv):
        argv = ["--ligand-ff", DEFAULT_OPENFF, *argv]
    return _gp.main(argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
