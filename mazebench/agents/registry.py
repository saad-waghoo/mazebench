"""Name -> agent class. Deep agents are imported lazily so tabular use never needs torch."""
from __future__ import annotations

from .base import Agent
from .tabular import TABULAR_AGENTS

DEEP_AGENTS = ("dqn", "double_dqn")
ALL_AGENTS = tuple(TABULAR_AGENTS) + DEEP_AGENTS


def agent_class(name: str):
    if name in TABULAR_AGENTS:
        return TABULAR_AGENTS[name]
    if name in DEEP_AGENTS:
        from .dqn import DEEP_AGENT_CLASSES
        return DEEP_AGENT_CLASSES[name]
    raise ValueError(f"unknown algorithm {name!r}; choose from {', '.join(ALL_AGENTS)}")


def make_agent(name: str, **params) -> Agent:
    return agent_class(name)(**params)


def resolve_algos(spec: str | list[str]) -> list[str]:
    """'all', 'tabular', 'deep' or a comma-separated list."""
    if isinstance(spec, (list, tuple)):
        names = list(spec)
    elif spec == "all":
        names = list(ALL_AGENTS)
    elif spec == "tabular":
        names = list(TABULAR_AGENTS)
    elif spec == "deep":
        names = list(DEEP_AGENTS)
    else:
        names = [s.strip() for s in spec.split(",") if s.strip()]
    for n in names:
        if n not in ALL_AGENTS:
            raise ValueError(f"unknown algorithm {n!r}; choose from {', '.join(ALL_AGENTS)}")
    return names
