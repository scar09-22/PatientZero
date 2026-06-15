"""Agent backends: the pluggable "population" of the contagion simulation.

All backends share one interface (``AgentBackend``) so topology, payload, and
analysis are backend-agnostic (SRS FR-B4):

  * StochasticBackend  -- no LLM; re-emits with prob 1-(1-T)^m. Theory
                          validation + CI, runs with zero models.
  * OllamaBackend      -- local small models on 8 GB MPS via the Ollama HTTP API.
  * ClaudeCliBackend   -- the `claude` CLI subscription ($0 marginal) for a few
                          high-capability agents.
"""

from .base import AgentBackend, AgentContext, AgentOutput, make_backend
from .stochastic import StochasticBackend

__all__ = [
    "AgentBackend",
    "AgentContext",
    "AgentOutput",
    "StochasticBackend",
    "make_backend",
]
