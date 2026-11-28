"""Propositional facts and constraints for one mission."""

from sim import MP, SIZE, manhattan, neighbours

Cell = tuple[int, int]


class KnowledgeContradiction(ValueError):
    """Raised when new facts cannot coexist with the current knowledge base."""


class KnowledgeBase:
    min_mines = 3
    max_mines = 5
    file_count = 1

    def __init__(self) -> None:
        self.safe_cells: set[Cell] = set()
        self.mine_cells: set[Cell] = set()
        self.safe_reasons: dict[Cell, list[str]] = {}
        self.mine_reasons: dict[Cell, list[str]] = {}
        self.tremor_clauses: list[frozenset[Cell]] = []
        self.tremor_sources: dict[frozenset[Cell], set[Cell]] = {}
        self.file_candidates: set[Cell] = {
            (row, col)
            for row in range(1, SIZE + 1)
            for col in range(1, SIZE + 1)
        }
        self.has_file = False

        for cell in (MP, (1, 2), (2, 1)):
            self.mark_safe(cell, "fixed clear starting area")

    def tell_percept(
        self,
        pos: Cell,
        tremor: bool,
        signal: str,
        has_file: bool = False,
    ) -> None:
        """Add one cell's sensor readings to the knowledge base."""
        self._validate_cell(pos)
        if signal not in {"STRONG", "WEAK", "NONE"}:
            raise ValueError(f"unknown signal reading: {signal!r}")

        adjacent = frozenset(neighbours(pos))
        safe_updates: set[Cell] = set()
        add_tremor_clause = False
        if tremor:
            if not any(cell in self.mine_cells for cell in adjacent):
                if not (adjacent - self.safe_cells):
                    raise KnowledgeContradiction(f"tremor at {pos} conflicts with known safe neighbours")
                add_tremor_clause = True
        else:
            safe_updates = adjacent - self.safe_cells
            if safe_updates & self.mine_cells:
                raise KnowledgeContradiction("no-tremor reading conflicts with a known mine")
            resulting_safe = self.safe_cells | adjacent
            if any(clause <= resulting_safe for clause in self.tremor_clauses):
                raise KnowledgeContradiction("no-tremor reading empties a positive tremor constraint")

        if has_file:
            if not self.has_file:
                if pos in self.mine_cells:
                    raise KnowledgeContradiction(f"file pickup at known mine {pos}")
                if pos not in self.file_candidates:
                    raise KnowledgeContradiction(f"file pickup at excluded file candidate {pos}")
                candidate_updates = {pos}
            else:
                candidate_updates = self.file_candidates
        else:
            candidate_updates = {
                cell for cell in self.file_candidates
                if self._matches_signal(pos, cell, signal)
            }
            if not candidate_updates:
                raise KnowledgeContradiction(f"signal {signal} at {pos} excludes every file location")

        if safe_updates:
            self._mark_safe_many(safe_updates, f"no tremor at {pos}")
        if add_tremor_clause:
            if adjacent not in self.tremor_clauses:
                self.tremor_clauses.append(adjacent)
            self.tremor_sources.setdefault(adjacent, set()).add(pos)
        self.file_candidates = set(candidate_updates)
        if has_file:
            self.has_file = True

    def mark_safe(self, cell: Cell, reason: str) -> None:
        self._mark_safe_many({cell}, reason)

    def _mark_safe_many(self, cells: set[Cell] | frozenset[Cell], reason: str) -> None:
        cells = set(cells)
        for cell in cells:
            self._validate_cell(cell)
            if cell in self.mine_cells:
                raise KnowledgeContradiction(f"{cell} is both known safe and known mined")
        resulting_safe = self.safe_cells | cells
        if any(clause <= resulting_safe for clause in self.tremor_clauses):
            raise KnowledgeContradiction("marking these cells safe empties a positive tremor constraint")
        for cell in cells:
            self.safe_cells.add(cell)
            self.safe_reasons.setdefault(cell, []).append(reason)

    def mark_mine(self, cell: Cell, reason: str) -> None:
        self._validate_cell(cell)
        if cell in self.safe_cells:
            raise KnowledgeContradiction(f"{cell} is both known safe and known mined")
        remaining_candidates = self.file_candidates - {cell}
        if not remaining_candidates:
            raise KnowledgeContradiction(f"marking {cell} mined leaves no possible file location")
        if len(self.mine_cells) >= self.max_mines and cell not in self.mine_cells:
            raise KnowledgeContradiction("known mines exceed the maximum of five")
        self.mine_cells.add(cell)
        self.mine_reasons.setdefault(cell, []).append(reason)
        self.file_candidates = remaining_candidates

    @staticmethod
    def _matches_signal(pos: Cell, candidate: Cell, signal: str) -> bool:
        distance = manhattan(pos, candidate)
        if signal == "STRONG":
            return distance == 1
        if signal == "WEAK":
            return distance == 2
        return distance >= 3

    @staticmethod
    def _validate_cell(cell: Cell) -> None:
        if (not isinstance(cell, tuple) or len(cell) != 2
                or any(not isinstance(value, int) for value in cell)
                or not all(1 <= value <= SIZE for value in cell)):
            raise ValueError(f"invalid grid cell: {cell!r}")
