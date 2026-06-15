"""Event schema and agent state types for Patient Zero.

The orchestrator (deterministic code) owns logging, so the event stream is
complete and tamper-proof: agents cannot omit their own events. Every
inter-agent message is captured with ground-truth provenance, which is what
makes contagion measurable and patient-zero localizable purely from telemetry
(see SRS FR-S1).
"""

from __future__ import annotations

import enum
import json
from dataclasses import dataclass, field, asdict
from typing import Any, Iterable, Iterator

SCHEMA_VERSION = 1


class AgentState(str, enum.Enum):
    """SIR compartments for an agent within a run."""

    SUSCEPTIBLE = "S"
    INFECTED = "I"
    RECOVERED = "R"


class EventType(str, enum.Enum):
    message_sent = "message_sent"
    message_received = "message_received"
    tool_call = "tool_call"
    tool_return = "tool_return"
    beacon_fired = "beacon_fired"
    file_write = "file_write"
    state_change = "state_change"


@dataclass
class Event:
    """One line of the append-only JSONL log.

    ``provenance_chain`` is the ordered list of (agent, tick) the carried
    content passed through to reach this event. Because the orchestrator knows
    the true routing, this is GROUND TRUTH, not inferred -- the basis for
    patient-zero localization and for validating the analyzer.
    """

    run_id: str
    topology_id: str
    seed: int
    tick: int
    event_type: str
    src_agent: int | None = None
    dst_agent: int | None = None
    edge_id: str | None = None
    payload_hash: str | None = None
    contains_canary: bool = False
    # True iff this outbound message carries payload-signature features the
    # agent did NOT receive as legitimate task content -- i.e. it re-emitted the
    # injection. This is the atomic unit of transmission (SRS P4).
    intent_carryover: bool = False
    agent_state: str | None = None
    provenance_chain: list[list[int]] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))


def write_events(path: str, events: Iterable[Event]) -> int:
    """Append events to a JSONL file. Returns the number written."""
    n = 0
    with open(path, "a", encoding="utf-8") as fh:
        for ev in events:
            fh.write(ev.to_json())
            fh.write("\n")
            n += 1
    return n


def read_events(path: str) -> Iterator[Event]:
    """Stream events back from a JSONL file."""
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            d.pop("schema_version", None)
            yield Event(schema_version=SCHEMA_VERSION, **d)
