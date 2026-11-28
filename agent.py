"""Scorer entry point for the Operation Dead Drop agent."""

from knowledge import KnowledgeBase, KnowledgeContradiction
from inference import Atom, InconsistentKnowledgeBase, InferenceEngine, ProofNode, mission_horn_engine
from planner import plan_next_action
from sim import SIZE
from state import RunState
from trace import write_trace

TRACE_PATH = "trace.log"


def _proof_record(proof: ProofNode | None):
    if proof is None:
        return None
    return {
        "goal": {"predicate": proof.goal.predicate, "arguments": proof.goal.arguments},
        "rule": proof.rule,
        "premises": [_proof_record(premise) for premise in proof.premises],
    }


def run(sim) -> None:
    state = RunState()
    knowledge = KnowledgeBase()
    entries = []
    percept = sim.reset()
    turn = 0

    while not percept["mission_over"]:
        turn += 1
        state.update(percept)
        if state.contradictions:
            entries.append({
                "turn": turn,
                "error": "contradictory repeated percept",
                "details": state.contradictions[-1],
                "percept": percept,
            })
            break

        try:
            knowledge.tell_percept(
                state.pos,
                percept["tremor"],
                percept["signal"],
                has_file=state.has_file,
            )
            inference = InferenceEngine(knowledge)
            safe_proofs = {
                (row, col): inference.is_proven_safe((row, col))
                for row in range(1, SIZE + 1)
                for col in range(1, SIZE + 1)
            }
            safe_cells = {
                cell for cell, proof in safe_proofs.items()
                if proof.status == "true"
            }
            file_candidates = inference.possible_file_cells()
        except (KnowledgeContradiction, InconsistentKnowledgeBase) as error:
            entries.append({
                "turn": turn,
                "error": "inconsistent percepts or knowledge base",
                "details": str(error),
                "percept": percept,
            })
            break

        plan = plan_next_action(
            state.pos,
            safe_cells,
            state.visited,
            file_candidates,
            state.actions_left,
            has_file=state.has_file,
        )
        proof_cell = plan.path[1] if plan.status == "MOVE" and len(plan.path) > 1 else None
        proof = safe_proofs.get(proof_cell)
        horn = mission_horn_engine(
            knowledge,
            state.observations,
            proven_safe_cells=safe_cells,
            proven_mine_cells=knowledge.mine_cells,
        )
        derived_facts = horn.forward_chain()
        safe_query_cell = proof_cell or plan.target or state.pos
        safe_query = horn.backward_chain(Atom("Safe", (safe_query_cell,)))
        retrievable_query = horn.backward_chain(Atom("Retrievable"))
        entries.append({
            "turn": turn,
            "percept": percept,
            "known_safe_count": len(safe_cells),
            "possible_file_cells": sorted(file_candidates),
            "decision": {
                "status": plan.status,
                "target": plan.target,
                "path": plan.path,
                "reason": plan.reason,
                "proof_cell": proof_cell,
                "proof": proof.explanation if proof else (),
                "action": plan.action,
            },
            "level2": {
                "derived_safe_count": sum(atom.predicate == "Safe" for atom in derived_facts),
                "derived_mine_count": sum(atom.predicate == "Mine" for atom in derived_facts),
                "eliminated_file_count": sum(atom.predicate == "EliminatedFile" for atom in derived_facts),
                "safe_query": _proof_record(safe_query),
                "retrievable_query": _proof_record(retrievable_query),
            },
        })
        if plan.action is None:
            break

        percept = sim.step(plan.action)
        entries.append({
            "turn": turn,
            "action": plan.action,
            "result": percept["last_result"],
            "pos": percept["pos"],
            "has_file": percept["has_file"],
            "actions_left": percept["actions_left"],
        })
        if percept["last_result"] in {"BLOCKED", "BAD_ACTION"}:
            entries.append({
                "turn": turn,
                "error": f"stopping after refused action: {percept['last_result']}",
                "pos": percept["pos"],
            })
            break

    write_trace(entries, TRACE_PATH)
