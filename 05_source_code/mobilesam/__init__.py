"""
MobileSAM Package Initializer for Southern Railway OHE-MRI Inspection.
"""

from pathlib import Path
import sys

# Ensure package directory and project root are discoverable on sys.path
_PKG_DIR = Path(__file__).resolve().parent
_SRC_DIR = _PKG_DIR.parent
_PROJECT_ROOT = _SRC_DIR.parent

for _p in [str(_PROJECT_ROOT), str(_SRC_DIR), str(_PKG_DIR)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

__version__ = "1.0.0"
