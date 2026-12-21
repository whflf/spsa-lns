"""
Noise-source plugins.

Each plugin lives in its own file and registers itself via
``@register("kind")``.  Importing this package auto-loads every plugin so
the registry is populated.
"""
from __future__ import annotations

import importlib
import pkgutil

_SKIP = {"base", "registry"}

for _mod in pkgutil.iter_modules(__path__):
    if _mod.name in _SKIP or _mod.name.startswith("_"):
        continue
    importlib.import_module(f"{__name__}.{_mod.name}")

from spsa_lns.scenarios.registry import all_sources, build, get, register  # noqa: E402,F401
