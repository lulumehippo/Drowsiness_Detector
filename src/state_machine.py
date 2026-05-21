"""Event state machine.

Tracks how long each event (drowsy, yawning, distracted, phone) has
been continuously active. Each per-event ``EventState`` keeps both the
elapsed seconds and a ``critical`` flag that flips on once the
configured ``critical_seconds`` threshold is crossed.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, Iterable


@dataclass
class EventState:
    """State for a single event type."""

    name: str
    label: str
    critical_seconds: float
    active: bool = False
    started_at: float = 0.0
    elapsed_seconds: float = 0.0
    critical: bool = False
    last_seen_at: float = 0.0

    def update(self, condition: bool, now: float, hold_seconds: float = 0.3) -> None:
        """Update active/elapsed based on the current observation.

        ``hold_seconds`` debounces brief detector misses so the event
        stays active across short detector drop-outs.
        """

        if condition:
            self.last_seen_at = now
            if not self.active:
                self.active = True
                self.started_at = now
                self.elapsed_seconds = 0.0
                self.critical = False
            else:
                self.elapsed_seconds = now - self.started_at
                if self.elapsed_seconds >= self.critical_seconds:
                    self.critical = True
            return

        if self.active and (now - self.last_seen_at) <= hold_seconds:
            self.elapsed_seconds = now - self.started_at
            return

        self.active = False
        self.elapsed_seconds = 0.0
        self.critical = False


@dataclass
class StateMachine:
    """Container of named ``EventState`` objects with timing logic."""

    events: Dict[str, EventState] = field(default_factory=dict)

    def register(self, name: str, label: str, critical_seconds: float) -> None:
        self.events[name] = EventState(
            name=name, label=label, critical_seconds=critical_seconds
        )

    def update(self, observations: Dict[str, bool], now: float | None = None) -> None:
        moment = now if now is not None else time.time()
        for name, condition in observations.items():
            if name in self.events:
                self.events[name].update(condition, moment)

    def active_events(self) -> Iterable[EventState]:
        return (event for event in self.events.values() if event.active)

    def critical_events(self) -> Iterable[EventState]:
        return (event for event in self.events.values() if event.critical)

    def any_critical(self) -> bool:
        return any(event.critical for event in self.events.values())
