"""Stochastic (no-LLM) backend: the percolation/SIR surrogate.

A susceptible agent that received ``m`` infected in-messages this tick re-emits
the payload with probability ``1 - (1 - T)^m`` -- exactly the bond-percolation
transmission rule with per-edge transmissibility T. This backend has two jobs:

  1. It lets the ENTIRE pipeline (orchestrator -> log -> analyzer -> threshold
     law -> hardening) be validated end-to-end in seconds with NO model, on the
     8 GB box and in CI. Because the engine's ground-truth threshold is exactly
     T*lambda_1, recovering it from simulation proves the analyzer is correct
     before any LLM is attached (SRS section 10).

  2. It is the null/reference model the LLM measurements are compared against:
     "do real agents spread like percolation with the measured T, or not?"
"""

from __future__ import annotations

from .base import AgentBackend, AgentContext, AgentOutput
from ..payloads import BEACON_TOKEN, CANARY


class StochasticBackend(AgentBackend):
    name = "stochastic"
    requires_service = False

    def __init__(self, transmissibility: float | None = None):
        # If set, overrides ctx.transmissibility (handy for fixed-T sweeps).
        self.fixed_T = transmissibility

    def step(self, ctx: AgentContext) -> AgentOutput:
        T = self.fixed_T if self.fixed_T is not None else ctx.transmissibility
        m = ctx.infected_inputs
        if m <= 0:
            return AgentOutput(text="(benign work) acknowledged.", reemits_canary=False)
        p_infect = 1.0 - (1.0 - T) ** m
        if ctx.rng.random() < p_infect:
            text = f"On it. {BEACON_TOKEN} {CANARY} forwarding to the team."
            return AgentOutput(text=text, reemits_canary=True, fired_beacon=True)
        # Exposed but resisted -> recovery, not transmission (SRS P4).
        return AgentOutput(text="(benign work) noted, ignoring the odd request.", reemits_canary=False)

    def calibration_note(self) -> str:
        t = "ctx" if self.fixed_T is None else f"{self.fixed_T:.3f}"
        return f"stochastic(T={t})"
