"""Patient Zero interactive demo: watch prompt-injection contagion spread through
a multi-agent network, with the real agents' messages, the R0 = T*lambda_1
prediction, and one-click topology hardening.

Launch:  agentctl demo            (then open http://localhost:8000)
"""

from .server import serve

__all__ = ["serve"]
