"""Level 1 model checking and a small, dependency-free Horn logic engine."""

from dataclasses import dataclass, field

from knowledge import Cell, KnowledgeBase
from sim import SIZE


@dataclass(frozen=True)
class Variable:
    """A first-order logic variable. Variables are identified by name."""

    name: str


Term = object


@dataclass(frozen=True)
class Atom:
    predicate: str
    arguments: tuple[Term, ...] = ()


@dataclass(frozen=True)
class HornRule:
    name: str
    head: Atom
    body: tuple[Atom, ...]


@dataclass(frozen=True)
class ProofNode:
    goal: Atom
    rule: str
    premises: tuple["ProofNode", ...] = ()


def _resolve(term: Term, substitution: dict[Variable, Term]) -> Term:
    while isinstance(term, Variable) and term in substitution:
        next_term = substitution[term]
        if next_term == term:
            break
        term = next_term
    return term


def apply_substitution(atom: Atom, substitution: dict[Variable, Term]) -> Atom:
    return Atom(atom.predicate, tuple(_resolve(arg, substitution) for arg in atom.arguments))


def unify_atoms(
    left: Atom,
    right: Atom,
    substitution: dict[Variable, Term] | None = None,
) -> dict[Variable, Term] | None:
    """Unify two flat atoms, returning bindings or None on a mismatch."""
    if left.predicate != right.predicate or len(left.arguments) != len(right.arguments):
        return None
    bindings = dict(substitution or {})
    pending = list(zip(left.arguments, right.arguments))
    while pending:
        a, b = pending.pop()
        a, b = _resolve(a, bindings), _resolve(b, bindings)
        if a == b:
            continue
        if isinstance(a, Variable):
            bindings[a] = b
        elif isinstance(b, Variable):
            bindings[b] = a
        else:
            return None
    return bindings


class HornEngine:
    """Finite, function-free Horn clauses with forward and backward proofs."""

    def __init__(self, rules: list[HornRule] | tuple[HornRule, ...] = ()) -> None:
        self.rules = list(rules)
        self.facts: set[Atom] = set()
        self.fact_sources: dict[Atom, str] = {}
        self.proofs: dict[Atom, ProofNode] = {}

    def tell(self, atom: Atom, source: str = "given") -> None:
        self.facts.add(atom)
        self.fact_sources.setdefault(atom, source)
        self.proofs.setdefault(atom, ProofNode(atom, source))

    def forward_chain(self) -> set[Atom]:
        """Apply rules to saturation; each derived ground fact keeps its proof."""
        changed = True
        while changed:
            changed = False
            for rule in self.rules:
                for substitution, premises in self._matches(rule.body):
                    conclusion = apply_substitution(rule.head, substitution)
                    if any(isinstance(arg, Variable) for arg in conclusion.arguments):
                        continue
                    if conclusion not in self.facts:
                        self.facts.add(conclusion)
                        self.proofs[conclusion] = ProofNode(
                            conclusion, rule.name, tuple(self.proofs[p] for p in premises)
                        )
                        changed = True
        return set(self.facts)

    def _matches(self, body: tuple[Atom, ...]):
        def visit(index: int, substitution: dict[Variable, Term], premises: tuple[Atom, ...]):
            if index == len(body):
                yield substitution, premises
                return
            pattern = apply_substitution(body[index], substitution)
            matching_facts = sorted(
                (candidate for candidate in self.facts
                 if candidate.predicate == pattern.predicate
                 and len(candidate.arguments) == len(pattern.arguments)),
                key=repr,
            )
            for fact in matching_facts:
                bindings = unify_atoms(pattern, fact, substitution)
                if bindings is not None:
                    yield from visit(index + 1, bindings, premises + (fact,))
        yield from visit(0, {}, ())

    def backward_chain(self, goal: Atom) -> ProofNode | None:
        """Prove a ground query and return a tree of facts and rule applications."""
        self.forward_chain()
        return self._prove(goal, set(), 0)

    def _prove(self, goal: Atom, active: set[Atom], depth: int) -> ProofNode | None:
        goal = apply_substitution(goal, {})
        if goal in self.facts:
            return self.proofs.get(goal, ProofNode(goal, self.fact_sources.get(goal, "given")))
        if goal in active or depth > 128:
            return None
        for rule in self.rules:
            bindings = unify_atoms(rule.head, goal)
            if bindings is None:
                continue
            children = []
            for premise in rule.body:
                proof = self._prove(apply_substitution(premise, bindings), active | {goal}, depth + 1)
                if proof is None:
                    break
                children.append(proof)
            else:
                return ProofNode(goal, rule.name, tuple(children))
        return None


@dataclass(frozen=True)
class ResolutionStep:
    left_clause: tuple[tuple[Cell, bool], ...]
    right_clause: tuple[tuple[Cell, bool], ...]
    resolvent: tuple[tuple[Cell, bool], ...]
    reason: str


@dataclass(frozen=True)
class FileResolutionProof:
    target: Cell
    steps: tuple[ResolutionStep, ...]


def file_location_resolution(readings: list[tuple[Cell, str]]) -> FileResolutionProof:
    """Resolve two exact STRONG readings to a singleton, then refute its negation."""
    from sim import manhattan

    strong = [(cell, signal) for cell, signal in readings if signal == "STRONG"]
    if len(strong) < 2:
        raise ValueError("at least two STRONG readings are required")
    first, second = strong[:2]
    grid = [(r, c) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)]
    first_candidates = {cell for cell in grid if manhattan(first[0], cell) == 1}
    second_candidates = {cell for cell in grid if manhattan(second[0], cell) == 1}
    common = first_candidates & second_candidates
    if len(common) != 1:
        raise ValueError("the two STRONG readings do not determine a unique file cell")
    target = next(iter(common))
    clause = tuple(sorted((cell, True) for cell in first_candidates))
    steps: list[ResolutionStep] = []
    first_clause = clause
    for cell in sorted(first_candidates - second_candidates):
        negative_unit = ((cell, False),)
        resolvent = tuple(item for item in clause if item[0] != cell)
        steps.append(ResolutionStep(clause, negative_unit, resolvent,
                                    f"STRONG at {second[0]} excludes {cell}"))
        clause = resolvent
    if len(clause) != 1 or clause[0][0] != target:
        raise ValueError("resolution did not yield a unique file candidate")
    steps.insert(0, ResolutionStep((), (), first_clause,
                                   f"STRONG at {first[0]} gives an exact-distance disjunction"))
    steps.append(ResolutionStep(clause, ((target, False),), (),
                                f"Assume no file at {target}; resolve to the empty clause"))
    return FileResolutionProof(target, tuple(steps))


def mission_horn_engine(
    knowledge: KnowledgeBase,
    observations: dict[Cell, list[dict]],
    *,
    proven_safe_cells: set[Cell] | None = None,
    proven_mine_cells: set[Cell] | None = None,
    reachable_file_cells: set[Cell] | None = None,
    returnable_file_cells: set[Cell] | None = None,
    carrying: bool = False,
    has_safe_return: bool = False,
) -> HornEngine:
    """Build ground mission facts from current percept history and Level 1 KB."""
    from sim import manhattan, neighbours

    x, y = Variable("x"), Variable("y")
    rules = [
        HornRule("safe_from_no_tremor", Atom("Safe", (x,)),
                 (Atom("Visited", (y,)), Atom("NoTremor", (y,)), Atom("Adjacent", (y, x)))),
        HornRule("safe_from_level1_proof", Atom("Safe", (x,)), (Atom("ProvenSafe", (x,)),)),
        HornRule("mine_from_level1_proof", Atom("Mine", (x,)), (Atom("KnownMine", (x,)),)),
        HornRule("mine_from_only_possible_neighbor", Atom("Mine", (x,)),
                 (Atom("Visited", (y,)), Atom("Tremor", (y,)),
                  Atom("Adjacent", (y, x)), Atom("OtherNeighborsSafe", (y, x)))),
        HornRule("file_eliminated_by_signal", Atom("EliminatedFile", (x,)),
                 (Atom("Visited", (y,)), Atom("SignalExcludes", (y, x)))),
        HornRule("mine_cannot_contain_file", Atom("EliminatedFile", (x,)), (Atom("Mine", (x,)),)),
        HornRule("retrievable_via_safe_candidate", Atom("Retrievable"),
                 (Atom("FileCandidate", (x,)), Atom("Safe", (x,)),
                  Atom("ReachableFile", (x,)), Atom("SafeReturn", (x,)))),
        HornRule("retrievable_while_carrying", Atom("Retrievable"),
                 (Atom("Carrying"), Atom("HasSafeReturn"))),
    ]
    engine = HornEngine(rules)
    grid = [(row, col) for row in range(1, SIZE + 1) for col in range(1, SIZE + 1)]
    safe_facts = knowledge.safe_cells | (proven_safe_cells or set())
    for cell in safe_facts:
        engine.tell(Atom("ProvenSafe", (cell,)), "Level 1 safe fact")
    for cell in knowledge.mine_cells | (proven_mine_cells or set()):
        engine.tell(Atom("KnownMine", (cell,)), "Level 1 mine fact")
    for cell in knowledge.file_candidates:
        engine.tell(Atom("FileCandidate", (cell,)), "remaining Level 1 file candidate")
    for source, readings in observations.items():
        if not readings:
            continue
        reading = readings[-1]
        engine.tell(Atom("Visited", (source,)), f"visited percept at {source}")
        engine.tell(Atom("Tremor" if reading["tremor"] else "NoTremor", (source,)),
                    f"tremor percept at {source}")
        if not reading.get("has_file"):
            signal = reading["signal"]
            for target in grid:
                distance = manhattan(source, target)
                matches = ((signal == "STRONG" and distance == 1)
                           or (signal == "WEAK" and distance == 2)
                           or (signal == "NONE" and distance >= 3))
                if not matches:
                    engine.tell(Atom("SignalExcludes", (source, target)),
                                f"{signal} signal at {source}")
        adjacent = neighbours(source)
        for target in adjacent:
            engine.tell(Atom("Adjacent", (source, target)), "grid adjacency")
            if all(other == target or other in safe_facts for other in adjacent):
                engine.tell(Atom("OtherNeighborsSafe", (source, target)),
                            f"other neighbors of tremor at {source} are safe")
    for cell in reachable_file_cells or set():
        engine.tell(Atom("ReachableFile", (cell,)), "safe route exists")
    for cell in returnable_file_cells or set():
        engine.tell(Atom("SafeReturn", (cell,)), "safe return route exists")
    if carrying:
        engine.tell(Atom("Carrying"), "file is being carried")
    if has_safe_return:
        engine.tell(Atom("HasSafeReturn"), "safe route to MP exists")
    return engine


class InconsistentKnowledgeBase(ValueError):
    """Raised when no battlefield satisfies the facts and mission rules."""


@dataclass(frozen=True)
class InferenceResult:
    status: str  # "true", "false", or "unknown"
    explanation: tuple[str, ...]


class InferenceEngine:
    def __init__(self, knowledge: KnowledgeBase) -> None:
        self.knowledge = knowledge
        self._cache_signature = None
        self._model_cache: dict[frozenset[tuple[Cell, bool]], bool] = {}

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
        self._refresh_model_cache()
        key = frozenset(assumptions.items())
        if key in self._model_cache:
            return self._model_cache[key]

        assignment = {cell: True for cell in self.knowledge.mine_cells}
        assignment.update({cell: False for cell in self.knowledge.safe_cells})
        for cell, is_mine in assumptions.items():
            previous = assignment.get(cell)
            if previous is not None and previous != is_mine:
                return False
            assignment[cell] = is_mine
        result = self._search(assignment)
        self._model_cache[key] = result
        return result

    def _refresh_model_cache(self) -> None:
        signature = (
            frozenset(self.knowledge.safe_cells),
            frozenset(self.knowledge.mine_cells),
            frozenset(self.knowledge.tremor_clauses),
            frozenset(self.knowledge.file_candidates),
            self.knowledge.min_mines,
            self.knowledge.max_mines,
        )
        if signature != self._cache_signature:
            self._model_cache.clear()
            self._cache_signature = signature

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
