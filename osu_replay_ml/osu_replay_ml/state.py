"""Read-only, process-independent interface for an offline simulation clock."""
from dataclasses import dataclass
from math import isfinite
from typing import Iterable, Iterator, Literal, Protocol

Phase = Literal["start", "tick", "pause", "resume", "seek", "end"]


@dataclass(frozen=True, slots=True)
class GameState:
    attempt_id: str
    seq: int
    phase: Phase
    map_time_ms: float
    tick_ms: float = 8.0
    first_object_ms: float | None = None

    def __post_init__(self):
        if not self.attempt_id or self.seq < 0:
            raise ValueError("attempt_id must be nonempty and seq nonnegative")
        if self.phase not in {"start", "tick", "pause", "resume", "seek", "end"}:
            raise ValueError("invalid gameplay phase")
        if not isfinite(self.map_time_ms) or not isfinite(self.tick_ms) or self.tick_ms <= 0:
            raise ValueError("map_time_ms must be finite and tick_ms finite and positive")
        if self.first_object_ms is not None and not isfinite(self.first_object_ms):
            raise ValueError("first_object_ms must be finite when supplied")


class OfflineEventSource(Protocol):
    """Read only: offline producers yield immutable snapshots, not controls."""
    def __iter__(self) -> Iterator[GameState]: ...


def iter_offline_ticks(
    times_ms: Iterable[float], *, attempt_id: str, tick_ms: float = 8.0,
    first_object_ms: float | None = None,
) -> Iterator[GameState]:
    """Turn a finite nondecreasing replay timeline into start/tick/end events."""
    it = iter(times_ms)
    start = next(it, None)
    if start is None:
        return
    yield GameState(attempt_id, 0, "start", start, tick_ms, first_object_ms)
    yield GameState(attempt_id, 1, "tick", start, tick_ms, first_object_ms)
    previous = start
    seq = 2
    for current in it:
        if current < previous:
            raise ValueError("offline tick times must be nondecreasing")
        yield GameState(attempt_id, seq, "tick", current, tick_ms, first_object_ms)
        previous = current
        seq += 1
    yield GameState(attempt_id, seq, "end", previous, tick_ms, first_object_ms)
