"""Small model checker for the mission's positive mine constraints."""

from dataclasses import dataclass

from knowledge import Cell, KnowledgeBase
from sim import SIZE


class InconsistentKnowledgeBase(ValueError):
    """Raised when no battlefield satisfies the facts and mission rules."""


@dataclass(frozen=True)
class InferenceResult:
    status: str  # "true", "false", or "unknown"
    explanation: tuple[str, ...]


class InferenceEngine:
    def __init__(self, knowledge: KnowledgeBase) -> None:
        self.knowledge = knowledge

    def is_proven_safe(self, cell: Cell) -> InferenceResult:
        self.knowledge._validate_cell(cell)
        self._ensure_consistent()
        if cell in self.knowledge.safe_cells:
            reasons = tuple(self.knowledge.safe_reasons.get(cell, ()))
            return InferenceResult("true", reasons or (f"{cell} is a known safe cell",))
        if cell in self.knowledge.mine_cells:
            reasons = tuple(self.knowledge.mine_reasons.get(cell, ()))
            return InferenceResult("false", reasons or (f"{cell} is a known mine",))

        safe_model = self._has_model({cell: False})
        mine_model = self._has_model({cell: True})
        if safe_model and mine_model:
            return InferenceResult("unknown", (
                f"Both mine and safe assignments for {cell} fit the current constraints.",
            ))
        if safe_model:
            return InferenceResult("true", (self._no_model_explanation(cell, assumed_mine=True),))
        return InferenceResult("false", (self._no_model_explanation(cell, assumed_mine=False),))

    def is_proven_mine(self, cell: Cell) -> InferenceResult:
        self.knowledge._validate_cell(cell)
        self._ensure_consistent()
        if cell in self.knowledge.mine_cells:
            reasons = tuple(self.knowledge.mine_reasons.get(cell, ()))
            return InferenceResult("true", reasons or (f"{cell} is a known mine",))
        if cell in self.knowledge.safe_cells:
            reasons = tuple(self.knowledge.safe_reasons.get(cell, ()))
            return InferenceResult("false", reasons or (f"{cell} is a known safe cell",))

        safe_model = self._has_model({cell: False})
        mine_model = self._has_model({cell: True})
        if safe_model and mine_model:
            return InferenceResult("unknown", (
                f"Both mine and safe assignments for {cell} fit the current constraints.",
            ))
        if mine_model:
            return InferenceResult("true", (self._no_model_explanation(cell, assumed_mine=False),))
        return InferenceResult("false", (self._no_model_explanation(cell, assumed_mine=True),))

    def possible_file_cells(self) -> set[Cell]:
        self._ensure_consistent()
        possible = {
            cell for cell in self.knowledge.file_candidates
            if self._has_model({cell: False})
        }
        if not possible:
            raise InconsistentKnowledgeBase("no candidate cell can hold the file outside the mines")
        return possible

    def _ensure_consistent(self) -> None:
        if not self.knowledge.file_candidates or not self._has_model({}):
            raise InconsistentKnowledgeBase("no battlefield satisfies the current knowledge base")

    def _no_model_explanation(self, cell: Cell, assumed_mine: bool) -> str:
        sources = sorted({
            source
            for clause in self.knowledge.tremor_clauses
            for source in self.knowledge.tremor_sources.get(clause, ())
        })
        condition = "mined" if assumed_mine else "safe"
        source_list = ", ".join(map(str, sources)) if sources else "none recorded"
        return (
            f"Model checking found no model with {cell} assumed {condition} under the full "
            f"constraint set: {len(self.knowledge.tremor_clauses)} tremor clauses from "
            f"{source_list}; mine count {self.knowledge.min_mines}–{self.knowledge.max_mines}; "
            f"and exactly one file outside the mines among "
            f"{len(self.knowledge.file_candidates)} candidates."
        )

    def _has_model(self, assumptions: dict[Cell, bool]) -> bool:
        """Search only cells needed by tremor clauses and the current query."""
        assignment = {cell: True for cell in self.knowledge.mine_cells}
        assignment.update({cell: False for cell in self.knowledge.safe_cells})
        for cell, is_mine in assumptions.items():
            previous = assignment.get(cell)
            if previous is not None and previous != is_mine:
                return False
            assignment[cell] = is_mine
        return self._search(assignment)

    def _search(self, assignment: dict[Cell, bool]) -> bool:
        assignment = assignment.copy()
        while True:
            mine_count = sum(assignment.values())
            if mine_count > self.knowledge.max_mines:
                return False

            changed = False
            unresolved: list[frozenset[Cell]] = []
            for clause in self.knowledge.tremor_clauses:
                if any(assignment.get(cell) is True for cell in clause):
                    continue
                remaining = [cell for cell in clause if cell not in assignment]
                if not remaining:
                    return False
                if len(remaining) == 1:
                    assignment[remaining[0]] = True
                    changed = True
                else:
                    unresolved.append(clause)
            if changed:
                continue
            break

        mine_count = sum(assignment.values())
        unknown_count = SIZE * SIZE - len(assignment)
        if mine_count > self.knowledge.max_mines:
            return False

        file_candidates = self.knowledge.file_candidates
        has_safe_file_candidate = any(assignment.get(cell) is False for cell in file_candidates)
        can_leave_file_candidate_safe = any(cell not in assignment for cell in file_candidates)
        if not has_safe_file_candidate and not can_leave_file_candidate_safe:
            return False
        reserve_one_safe = not has_safe_file_candidate
        max_possible_mines = mine_count + unknown_count - int(reserve_one_safe)
        if max_possible_mines < self.knowledge.min_mines:
            return False

        if not unresolved:
            return True

        clause = min(
            (clause for clause in unresolved if not any(assignment.get(cell) is True for cell in clause)),
            key=len,
        )
        for cell in sorted(clause):
            if cell in assignment:
                continue
            branch = assignment.copy()
            branch[cell] = True
            if self._search(branch):
                return True
        return False
