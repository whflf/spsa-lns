from __future__ import annotations

from typing import Any

_registry: dict[str, type] = {}


def register(kind: str):
    def wrap(cls):
        if kind in _registry:
            raise KeyError(f"noise source {kind!r} already registered")
        _registry[kind] = cls
        cls._kind = kind
        return cls
    return wrap


def get(kind: str) -> type:
    if kind not in _registry:
        raise KeyError(f"unknown noise source {kind!r}; known: {sorted(_registry)}")
    return _registry[kind]


def all_sources() -> list[str]:
    return sorted(_registry)


def build(spec: list[dict[str, Any]]) -> list:
    out = []
    for item in spec:
        params = dict(item)
        kind = params.pop("kind")
        out.append(get(kind)(**params))
    return out
