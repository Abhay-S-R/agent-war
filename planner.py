"""Safe routing and exploration choices for one mission."""

from dataclasses import dataclass

from knowledge import Cell
from sim import DIRS, MP, SIZE, manhattan, neighbours

Action = tuple[str, ...]


@dataclass(frozen=True)
class Plan:
    status: str
    action: Action | None
    target: Cell | None
    path: tuple[Cell, ...]
    reason: str


def shortest_safe_path(start: Cell, goal: Cell, safe_cells: set[Cell]) -> list[Cell]:
    """Return a shortest path including both endpoints, or [] if unreachable."""
    if start not in safe_cells or goal not in safe_cells:
        return []
    if start == goal:
        return [start]

    queue = [start]
    previous: dict[Cell, Cell | None] = {start: None}
    for cell in queue:
        for adjacent in neighbours(cell):
            if adjacent not in safe_cells or adjacent in previous:
                continue
            previous[adjacent] = cell
            if adjacent == goal:
                path = [goal]
                while path[-1] != start:
                    path.append(previous[path[-1]])
                return list(reversed(path))
            queue.append(adjacent)
    return []


def information_gain(location: Cell, file_candidates: set[Cell]) -> float:
    """Expected number of file candidates eliminated by sensing at location."""
    if not file_candidates:
        return 0.0
    groups: dict[str, int] = {}
    for candidate in file_candidates:
        distance = manhattan(location, candidate)
        reading = (
            "FOUND" if distance == 0 else
            "STRONG" if distance == 1 else
            "WEAK" if distance == 2 else
            "NONE"
        )
        groups[reading] = groups.get(reading, 0) + 1
    count = len(file_candidates)
    expected_remaining = sum(size * size for size in groups.values()) / count
    return count - expected_remaining


def plan_next_action(
    pos: Cell,
    safe_cells: set[Cell],
    visited: set[Cell],
    file_candidates: set[Cell],
    actions_left: int,
    has_file: bool = False,
) -> Plan:
    """Choose a proven-safe exploration step or a safe return/extraction step."""
    if actions_left <= 0:
        return Plan("NO_ACTIONS", None, None, (), "No actions remain.")

    safe = set(safe_cells) | {pos, MP}
    if has_file:
        home_path = shortest_safe_path(pos, MP, safe)
        if not home_path:
            return Plan("NO_SAFE_RETURN", None, MP, (), "No route to MP is proven safe.")
        if len(home_path) == 1:
            return Plan("EXTRACT", ("EXTRACT",), MP, tuple(home_path), "At MP while carrying the file.")
        if len(home_path) > actions_left:
            return Plan("NO_SAFE_RETURN", None, MP, tuple(home_path), "Not enough actions to return and extract.")
        return _move_plan(home_path, MP, "Return to MP along proven-safe cells.")

    destinations = sorted((safe - visited) - {pos})
    routes: dict[Cell, list[Cell]] = {}
    for destination in destinations:
        path = shortest_safe_path(pos, destination, safe)
        if not path:
            continue
        home_path = shortest_safe_path(destination, MP, safe)
        if not home_path:
            continue
        required = len(path) - 1 + len(home_path) - 1 + 1  # outbound, return, EXTRACT
        if required <= actions_left:
            routes[destination] = path

    if not routes:
        return Plan("NO_PROVEN_MOVE", None, None, (), "No unvisited safe destination fits the return budget.")

    if len(file_candidates) == 1:
        certain_file = next(iter(file_candidates))
        if certain_file in routes:
            return _move_plan(routes[certain_file], certain_file, "The only remaining file candidate is proven safe.")

    target = min(
        routes,
        key=lambda cell: (
            -information_gain(cell, file_candidates),
            len(routes[cell]) - 1,
            cell,
        ),
    )
    gain = information_gain(target, file_candidates)
    return _move_plan(routes[target], target, f"Explore a proven-safe cell; expected information gain {gain:.2f} candidates.")


def _move_plan(path: list[Cell], target: Cell, reason: str) -> Plan:
    if len(path) < 2:
        return Plan("NO_PROVEN_MOVE", None, target, tuple(path), "No movement step is available.")
    start, next_cell = path[0], path[1]
    delta = (next_cell[0] - start[0], next_cell[1] - start[1])
    direction = next((name for name, offset in DIRS.items() if offset == delta), None)
    if direction is None:
        raise ValueError(f"path contains non-adjacent cells: {start}, {next_cell}")
    return Plan("MOVE", ("MOVE", direction), target, tuple(path), reason)
