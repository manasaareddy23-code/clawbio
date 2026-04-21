"""
conftest.py — fine-mapping test configuration.

Multiple skills in this repo share a local sub-package named ``core``.
This conftest ensures fine-mapping's own ``core`` package is active when
fine-mapping tests run, preventing cross-skill module-cache collisions.

Note: fine-mapping tests import ``core`` at *module level*, so the autouse
fixture here clears the cache during *collection* via the module-scope setup
rather than per-test.  The per-test fixture also re-activates fine-mapping's
core to handle cases where gwas-lookup tests ran between collection and
execution.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SKILL_DIR = Path(__file__).resolve().parents[1]
_SKILL_DIR_STR = str(SKILL_DIR)


def _activate_fine_mapping_core() -> None:
    """Clear cached ``core`` entries and ensure fine-mapping's dir is first."""
    for key in list(sys.modules):
        if key == "core" or key.startswith("core."):
            del sys.modules[key]
    if _SKILL_DIR_STR in sys.path:
        sys.path.remove(_SKILL_DIR_STR)
    sys.path.insert(0, _SKILL_DIR_STR)


# Run at import time (collection phase) so module-level ``from core.X import``
# in the test file resolves to fine-mapping's core.
_activate_fine_mapping_core()


@pytest.fixture(autouse=True)
def _fine_mapping_core_isolation():
    """Re-activate fine-mapping's ``core`` package before every test."""
    _activate_fine_mapping_core()
    yield
    # Optionally clean up so downstream skills aren't affected
    for key in list(sys.modules):
        if key == "core" or key.startswith("core."):
            del sys.modules[key]
