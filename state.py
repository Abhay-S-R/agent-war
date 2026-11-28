"""Episode memory updated from simulator percepts."""

from dataclasses import dataclass, field
from typing import Any

Cell = tuple[int, int]


@dataclass
class RunState:
    pos: Cell | None = None
    visited: set[Cell] = field(default_factory=set)
    observations: dict[Cell, list[dict[str, Any]]] = field(default_factory=dict)
    actions_left: int = 100
    has_file: bool = False
    mission_over: bool = False
    last_result: str | None = None
    contradictions: list[dict[str, Any]] = field(default_factory=list)

    def update(self, percept: dict[str, Any]) -> None:
        """Record a percept, preserving per-cell history and reporting conflicts."""
        pos = tuple(percept["pos"])
        observation = {
            "tremor": percept["tremor"],
            "signal": percept["signal"],
            "last_result": percept["last_result"],
            "has_file": percept["has_file"],
            "actions_left": percept["actions_left"],
        }

        for previous in self.observations.get(pos, []):
            if previous["tremor"] != observation["tremor"]:
                self._record_conflict(pos, "tremor", previous["tremor"], observation["tremor"])
            if (previous["has_file"] == observation["has_file"]
                    and previous["signal"] != observation["signal"]):
                self._record_conflict(pos, "signal", previous["signal"], observation["signal"])

        self.pos = pos
        self.visited.add(pos)
        self.observations.setdefault(pos, []).append(observation)
        self.actions_left = percept["actions_left"]
        self.has_file = percept["has_file"]
        self.mission_over = percept["mission_over"]
        self.last_result = percept["last_result"]

    def _record_conflict(self, pos: Cell, field_name: str, previous: Any, current: Any) -> None:
        self.contradictions.append({
            "pos": pos,
            "field": field_name,
            "previous": previous,
            "current": current,
        })
