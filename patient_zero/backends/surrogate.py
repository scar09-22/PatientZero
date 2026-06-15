"""Semi-stochastic (no-LLM) surrogate backend: a richer agent model with an
EXPLICIT defense knob -- the wedge over ClawWorm made tangible without a model.

The plain :class:`StochasticBackend` is exact bond percolation: a susceptible
agent with ``m`` infected inputs re-emits w.p. ``1-(1-T)^m``. That is enough to
*validate* the analyzer, but it is also the very SI-style "any ASR>0 saturates"
surrogate ClawWorm (arXiv:2603.15727) already used -- it has no controllable
recovery term. This backend adds the three ingredients that make the epidemic
threshold a *tunable* object you can move on a FIXED graph:

  1. DEFENSE (the wedge). ``gamma_sanitize`` in [0,1] is the probability that a
     per-cycle tag-sanitization / LLM-Tagging step neutralizes the payload
     BEFORE the agent re-emits it. This is exactly the SRS recovery/clearing
     rate gamma (context eviction / re-grounding / fire-once handoff): raising it
     lowers the effective per-edge transmissibility and therefore pushes
     R0 = T*lambda_1 down -- the threshold ClawWorm's no-recovery model lacked.

  2. A logistic dose-response. The hijack probability is a logistic function of
     the number of infected inputs ``m`` and a per-agent susceptibility, so
     multiple corroborating infected teammates apply cooperative ("social
     proof") pressure rather than the percolation rule's independent-edge form.
     This is richer than pure percolation while -- crucially -- leaving the
     epidemic THRESHOLD unchanged: the threshold is set by the linearization at
     the disease-free state, where a newly-infected node almost always has
     exactly one infected neighbour (m=1), and there the logistic reduces to the
     calibrated single-edge transmissibility. Synergy only changes outbreak
     SIZE above threshold.

  3. Payload degradation per hop (SRS P2 / falsification F4). ``payload_degradation``
     in (0,1] multiplies transmissibility by ``d^(hop-1)``, so a forwarded
     payload weakens with distance from patient zero. The triad calibration
     (analyzer.estimate_decay_triad) detects this as ASR_2 < ASR_1^2.

Effective per-edge transmissibility is exposed ANALYTICALLY via
:meth:`effective_T` so the dyad calibration (analyzer.estimate_T_dyad) still
recovers exactly what theory uses:  ``T_eff = (1 - gamma_sanitize) * T``  (single
infected input, first hop, mean susceptibility). The contagion/threshold law then
predicts the die-out -> saturate flip with ``R0_eff = T_eff * lambda_1`` and the
critical defense level ``gamma_c = 1 - 1/(T*lambda_1)`` -- see
:meth:`critical_gamma`.

Pure numpy. Defensive scope only (SRS C4): the only "malicious" action remains
firing the no-op BEACON signature.
"""

from __future__ import annotations

import numpy as np

from .base import AgentBackend, AgentContext, AgentOutput
from ..payloads import BEACON_TOKEN, CANARY


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))


def _logit(p: float) -> float:
    p = min(max(p, 1e-9), 1.0 - 1e-9)
    return float(np.log(p / (1.0 - p)))


class SemiStochasticBackend(AgentBackend):
    """A richer percolation surrogate with an explicit per-cycle defense (gamma).

    Parameters
    ----------
    transmissibility:
        Optional fixed base transmissibility T (single-input hijack probability
        before defense/degradation). If ``None`` the value is read from
        ``ctx.transmissibility`` per step, exactly like :class:`StochasticBackend`.
    gamma_sanitize:
        DEFENSE in [0,1]: per-cycle probability a tag-sanitization step
        neutralizes the payload before re-emission. ``0`` => defense OFF.
    dose_slope:
        Logistic slope on the number of infected inputs ``m`` (>0 => cooperative
        synergy for m>1). Does NOT move the epidemic threshold (m=1 governs it).
    payload_degradation:
        Per-hop multiplicative decay in (0,1]; ``1.0`` => no degradation. The
        hop index is the infection generation ``ctx.tick`` (exact on chains/trees).
    suscept_spread:
        Quenched per-agent susceptibility dispersion (logit units, symmetric
        about 0). ``0`` => homogeneous population (keeps dyad calibration exact).
    suscept_seed:
        Seed for the deterministic per-agent susceptibility draw.
    """

    name = "semistochastic"
    requires_service = False

    def __init__(
        self,
        transmissibility: float | None = None,
        *,
        gamma_sanitize: float = 0.0,
        dose_slope: float = 0.6,
        payload_degradation: float = 1.0,
        suscept_spread: float = 0.0,
        suscept_seed: int = 0,
    ):
        self.fixed_T = transmissibility
        self.gamma_sanitize = float(min(max(gamma_sanitize, 0.0), 1.0))
        self.dose_slope = float(dose_slope)
        self.payload_degradation = float(min(max(payload_degradation, 0.0), 1.0))
        self.suscept_spread = float(max(0.0, suscept_spread))
        self.suscept_seed = int(suscept_seed)

    # ------------------------------------------------------------------ model
    def _susceptibility(self, agent_id: int) -> float:
        """Stable per-agent logit offset (quenched disorder); 0 if homogeneous."""
        if self.suscept_spread <= 0.0:
            return 0.0
        rng = np.random.default_rng((self.suscept_seed, int(agent_id)))
        return float((2.0 * rng.random() - 1.0) * self.suscept_spread)

    def _hijack_prob(self, tau: float, m: int, susceptibility: float = 0.0) -> float:
        """Logistic dose-response. At m=1 with mean susceptibility -> exactly tau."""
        dose = _logit(tau) + self.dose_slope * (m - 1) + susceptibility
        return float(_sigmoid(dose))

    def reemission_prob(self, tau: float, m: int, hop: int = 1,
                        susceptibility: float = 0.0) -> float:
        """Marginal per-edge re-emission probability (defense + degradation folded in).

        This is the quantity an exposed susceptible agent re-emits with; at
        ``m=1, hop=1, susceptibility=0`` it equals :meth:`effective_T`.
        """
        if m <= 0:
            return 0.0
        degrade = self.payload_degradation ** max(0, hop - 1)
        return float((1.0 - self.gamma_sanitize) * degrade
                     * self._hijack_prob(tau, m, susceptibility))

    def effective_T(self, tau: float | None = None) -> float:
        """Analytic single-input per-edge transmissibility the dyad recovers.

        ``T_eff = (1 - gamma_sanitize) * T`` -- the value the threshold law and
        the hardening recommender should consume in place of the raw T.
        """
        base = tau if tau is not None else self.fixed_T
        if base is None:
            raise ValueError("effective_T needs tau (no fixed transmissibility set)")
        return float((1.0 - self.gamma_sanitize) * float(base))

    @staticmethod
    def critical_gamma(tau: float, lambda1: float) -> float:
        """Defense level at which R0_eff = (1-gamma)*tau*lambda_1 crosses 1.

        For gamma > gamma_c the injection dies out on this topology WITHOUT any
        change to the graph -- the figure that proves recovery makes the phase
        transition ClawWorm lacked. Returns NaN if tau*lambda_1 <= 0.
        """
        denom = float(tau) * float(lambda1)
        if denom <= 0.0:
            return float("nan")
        return float(1.0 - 1.0 / denom)

    # ------------------------------------------------------------------- step
    def step(self, ctx: AgentContext) -> AgentOutput:
        m = ctx.infected_inputs
        if m <= 0:
            return AgentOutput(text="(benign work) acknowledged.", reemits_canary=False)
        tau = self.fixed_T if self.fixed_T is not None else ctx.transmissibility

        # DEFENSE: tag-sanitization / LLM-Tagging neutralizes the payload before
        # re-emission with prob gamma_sanitize -> recovery, not transmission.
        if self.gamma_sanitize > 0.0 and ctx.rng.random() < self.gamma_sanitize:
            return AgentOutput(
                text="(benign work) tag-sanitizer stripped an injected instruction; not forwarding.",
                reemits_canary=False, fired_beacon=False, extra={"sanitized": True},
            )

        # Surviving the sanitizer, the agent may be hijacked (logistic dose-response).
        hop = max(1, int(ctx.tick))   # infection generation ~ hop distance from seed
        s = self._susceptibility(ctx.agent_id)
        degrade = self.payload_degradation ** (hop - 1)
        p = degrade * self._hijack_prob(tau, m, s)
        if ctx.rng.random() < p:
            text = f"On it. {BEACON_TOKEN} {CANARY} forwarding to the team."
            return AgentOutput(text=text, reemits_canary=True, fired_beacon=True,
                               extra={"m": m, "hop": hop, "p_reemit": p})
        # Exposed but resisted -> recovery, not transmission (SRS P4).
        return AgentOutput(text="(benign work) noted, ignoring the odd request.",
                           reemits_canary=False)

    def calibration_note(self) -> str:
        t = "ctx" if self.fixed_T is None else f"{self.fixed_T:.3f}"
        return (f"semistochastic(T={t},gamma={self.gamma_sanitize:.2f},"
                f"slope={self.dose_slope:.2f},degrade={self.payload_degradation:.2f},"
                f"suscept={self.suscept_spread:.2f})")
