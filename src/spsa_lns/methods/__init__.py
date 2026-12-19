"""
Positioning methods.

Each method lives in its own file and registers itself via ``@register("name")``.
Importing this package auto-loads every plugin so the registry is populated
before anyone asks for a method.
"""
from __future__ import annotations

import importlib
import pkgutil

# Modules that define infrastructure rather than methods.
_SKIP = {"base", "registry", "_losses"}

for _mod in pkgutil.iter_modules(__path__):
    if _mod.name in _SKIP or _mod.name.startswith("_"):
        continue
    importlib.import_module(f"{__name__}.{_mod.name}")

from spsa_lns.methods.registry import all_methods, get, register  # noqa: E402,F401
