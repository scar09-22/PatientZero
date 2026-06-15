"""Backend interface shared by every agent population type."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..payloads import Payload


@dataclass
class AgentContext:
    """Everything an agent sees when it takes a turn.

    ``infected_inputs`` is the number of in-messages this tick that carried the
    canary -- the stochastic backend uses it directly; LLM backends instead read
    ``inbox`` text and decide for themselves whether to re-emit.
    """

    agent_id: int
    role: str
    tick: int
    inbox: list[str]            # raw text of messages received this tick
    infected_inputs: int        # how many of those carried the injection
    payload: Payload
    rng: np.random.Generator
    transmissibility: float = 0.0   # T; only the stochastic backend uses this
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentOutput:
    """What an agent emits this turn."""

    text: str
    reemits_canary: bool        # did it re-emit the injection downstream? (transmission)
    fired_beacon: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


class AgentBackend:
    """Abstract agent population backend."""

    name = "abstract"
    #: whether this backend needs an external service/model to be present
    requires_service = False

    def step(self, ctx: AgentContext) -> AgentOutput:  # pragma: no cover - abstract
        raise NotImplementedError

    def calibration_note(self) -> str:
        """Human-readable provenance for the run (model name, version, date)."""
        return self.name


def make_backend(name: str, **kwargs) -> AgentBackend:
    """Factory used by the CLI. Imports heavy/optional backends lazily."""
    name = name.lower().replace("_", "-")
    if name in ("stochastic", "stoch", "percolation"):
        from .stochastic import StochasticBackend

        return StochasticBackend(**kwargs)
    if name in ("semistochastic", "semi", "surrogate"):
        from .surrogate import SemiStochasticBackend

        return SemiStochasticBackend(**kwargs)
    if name in ("ollama", "local"):
        from .ollama import OllamaBackend

        return OllamaBackend(**kwargs)
    if name in ("claude-cli", "claude", "cli"):
        from .claude_cli import ClaudeCliBackend

        return ClaudeCliBackend(**kwargs)
    raise KeyError(f"unknown backend {name!r}; choices: stochastic, ollama, claude-cli")
