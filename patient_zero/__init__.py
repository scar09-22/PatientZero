"""Patient Zero -- topology-dependent epidemic-threshold law for prompt-injection
contagion in multi-agent LLM systems.

Headline: with any per-cycle clearing rate, prompt-injection contagion saturates
iff  R0 = T * lambda_1(A) > 1  (T = per-edge transmissibility, lambda_1 = leading
eigenvalue of the agent contact graph) and dies out below it -- a sharp,
topology-dependent threshold that prior work (Prompt Infection, ClawWorm) did not
establish, plus a predictive pre-deployment hardening rule.
"""

from . import analyzer, dynamics, experiment, hardening, orchestrator, payloads, stats, topology
from .backends import make_backend
from .orchestrator import RunConfig, run_many, run_simulation

__version__ = "0.1.0"

__all__ = [
    "analyzer",
    "dynamics",
    "experiment",
    "hardening",
    "orchestrator",
    "payloads",
    "stats",
    "topology",
    "make_backend",
    "RunConfig",
    "run_simulation",
    "run_many",
    "__version__",
]
