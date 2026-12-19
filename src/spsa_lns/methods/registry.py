from __future__ import annotations

_registry: dict[str, type] = {}


def register(name: str):
    def wrap(cls):
        if name in _registry:
            raise KeyError(f"method {name!r} already registered")
        _registry[name] = cls
        cls._registered_name = name
        return cls
    return wrap


def get(name: str) -> type:
    if name not in _registry:
        raise KeyError(f"unknown method {name!r}; known: {sorted(_registry)}")
    return _registry[name]


def all_methods() -> list[str]:
    return sorted(_registry)
