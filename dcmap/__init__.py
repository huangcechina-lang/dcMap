"""dcMap: genetic association of directed cell-cell communication channels and ligand-receptor pairs."""
import os as _os


def _read_version():
    """Version string from the VERSION file next to the package."""
    f = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "VERSION")
    try:
        with open(f) as h:
            return h.read().strip() or "unknown"
    except OSError:
        return "unknown"


__version__ = _read_version()
