import unittest

from inference import (
    Atom,
    HornEngine,
    HornRule,
    Variable,
    apply_substitution,
    file_location_resolution,
    mission_horn_engine,
    unify_atoms,
)
from knowledge import KnowledgeBase
from sim import neighbours
from state import RunState


class HornEngineTests(unittest.TestCase):
    def test_unification_binds_variables_and_applies_substitution(self):
        x, y = Variable("x"), Variable("y")
        pattern = Atom("Adjacent", (x, y))
        ground = Atom("Adjacent", ((2, 2), (2, 3)))

        substitution = unify_atoms(pattern, ground)

        self.assertIsNotNone(substitution)
        self.assertEqual(apply_substitution(pattern, substitution), ground)

    def test_unification_fails_when_repeated_variable_conflicts(self):
        x = Variable("x")

        self.assertIsNone(unify_atoms(Atom("Same", (x, x)), Atom("Same", ("north", "south"))))

    def test_forward_chaining_derives_safe_from_visited_no_tremor(self):
        x, y = Variable("x"), Variable("y")
        rule = HornRule("safe_from_no_tremor", Atom("Safe", (x,)), (
            Atom("Visited", (y,)),
            Atom("NoTremor", (y,)),
            Atom("Adjacent", (y, x)),
        ))
        engine = HornEngine([rule])
        engine.tell(Atom("Visited", ((3, 3),)))
        engine.tell(Atom("NoTremor", ((3, 3),)))
        engine.tell(Atom("Adjacent", ((3, 3), (3, 4))))

        facts = engine.forward_chain()

        self.assertIn(Atom("Safe", ((3, 4),)), facts)
        proof = engine.backward_chain(Atom("Safe", ((3, 4),)))
        self.assertEqual(proof.rule, "safe_from_no_tremor")
        self.assertEqual(len(proof.premises), 3)

    def test_forward_chaining_derives_mine_when_all_other_neighbors_are_safe(self):
        x, y = Variable("x"), Variable("y")
        rule = HornRule("mine_from_only_possible_neighbor", Atom("Mine", (x,)), (
            Atom("Tremor", (y,)),
            Atom("Adjacent", (y, x)),
            Atom("OtherNeighborsSafe", (y, x)),
        ))
        engine = HornEngine([rule])
        engine.tell(Atom("Tremor", ((4, 4),)))
        engine.tell(Atom("Adjacent", ((4, 4), (4, 5))))
        engine.tell(Atom("OtherNeighborsSafe", ((4, 4), (4, 5))))

        self.assertIn(Atom("Mine", ((4, 5),)), engine.forward_chain())

    def test_backward_chaining_proves_retrievable_and_returns_the_proof_tree(self):
        x = Variable("x")
        rule = HornRule("retrievable_via_safe_candidate", Atom("Retrievable"), (
            Atom("FileCandidate", (x,)),
            Atom("Safe", (x,)),
            Atom("ReachableFile", (x,)),
            Atom("SafeReturn", (x,)),
        ))
        engine = HornEngine([rule])
        cell = (5, 6)
        for predicate in ("FileCandidate", "Safe", "ReachableFile", "SafeReturn"):
            engine.tell(Atom(predicate, (cell,)))

        proof = engine.backward_chain(Atom("Retrievable"))

        self.assertIsNotNone(proof)
        self.assertEqual(proof.rule, "retrievable_via_safe_candidate")
        self.assertEqual(len(proof.premises), 4)

    def test_mission_rules_derive_safe_and_file_eliminations_from_percepts(self):
        kb = KnowledgeBase()
        state = RunState()
        percept = {
            "pos": (1, 1), "tremor": False, "signal": "NONE",
            "last_result": "START", "has_file": False,
            "actions_left": 100, "mission_over": False,
        }
        state.update(percept)
        kb.tell_percept((1, 1), tremor=False, signal="NONE")
        engine = mission_horn_engine(kb, state.observations)

        facts = engine.forward_chain()

        self.assertIn(Atom("Safe", ((1, 2),)), facts)
        self.assertIn(Atom("EliminatedFile", ((1, 1),)), facts)
        self.assertEqual(engine.backward_chain(Atom("Safe", ((1, 2),))).rule, "safe_from_no_tremor")

    def test_two_signal_readings_produce_a_resolution_refutation(self):
        proof = file_location_resolution([((2, 2), "STRONG"), ((2, 4), "STRONG")])

        self.assertEqual(proof.target, (2, 3))
        self.assertGreaterEqual(len(proof.steps), 4)
        self.assertEqual(proof.steps[-1].resolvent, ())
        self.assertIn("(2, 2)", proof.steps[0].reason)
        self.assertIn("(2, 4)", proof.steps[-2].reason)


if __name__ == "__main__":
    unittest.main()
