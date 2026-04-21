"""
conftest.py — gwas-lookup test configuration.

Multiple skills in this repo share a local sub-package named ``core``.
When pytest collects and runs the full suite in a single process, the first
skill whose test module does ``import core`` wins the ``sys.modules`` cache.
If that skill is *fine-mapping* (whose ``core`` package has no ``normalise``
module), the subsequent gwas-lookup tests fail with::

    ModuleNotFoundError: No module named 'core.normalise'

This conftest provides an autouse fixture that:
  1. Removes any stale ``core`` entries from ``sys.modules`` before each test.
  2. Ensures ``skills/gwas-lookup`` is at the front of ``sys.path`` so the
     next ``import core`` resolves to gwas-lookup's own ``core`` package.
  3. Cleans up after each test so the next skill's ``core`` is not poisoned.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SKILL_DIR = Path(__file__).resolve().parents[1]
_SKILL_DIR_STR = str(SKILL_DIR)


def _activate_gwas_lookup_core() -> None:
    """Clear cached ``core`` entries and ensure gwas-lookup's dir is first."""
    for key in list(sys.modules):
        if key == "core" or key.startswith("core."):
            del sys.modules[key]
    if _SKILL_DIR_STR in sys.path:
        sys.path.remove(_SKILL_DIR_STR)
    sys.path.insert(0, _SKILL_DIR_STR)


@pytest.fixture(autouse=True)
def _gwas_lookup_core_isolation():
    """Activate gwas-lookup's ``core`` package for every test in this dir."""
    _activate_gwas_lookup_core()
    yield
    # Clean up so we don't poison other skills run after us
    for key in list(sys.modules):
        if key == "core" or key.startswith("core."):
            del sys.modules[key]
