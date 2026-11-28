import unittest

from inference import InconsistentKnowledgeBase, InferenceEngine
from knowledge import KnowledgeBase
from sim import neighbours


class InferenceTests(unittest.TestCase):
    def test_known_safe_cell_returns_proof(self):
        engine = InferenceEngine(KnowledgeBase())

        result = engine.is_proven_safe((1, 1))

        self.assertEqual(result.status, "true")
        self.assertTrue(any("fixed clear" in reason for reason in result.explanation))

    def test_single_remaining_tremor_neighbour_is_proven_mine(self):
        kb = KnowledgeBase()
        kb.tell_percept((4, 4), tremor=True, signal="WEAK")
        cells = neighbours((4, 4))
        for cell in cells[:-1]:
            kb.mark_safe(cell, "additional percept")
        engine = InferenceEngine(kb)

        result = engine.is_proven_mine(cells[-1])

        self.assertEqual(result.status, "true")
        self.assertTrue(any("tremor" in reason.lower() for reason in result.explanation))
        self.assertTrue(any("from (4, 4)" in reason for reason in result.explanation))

    def test_unconstrained_cell_is_unknown(self):
        result = InferenceEngine(KnowledgeBase()).is_proven_safe((5, 5))

        self.assertEqual(result.status, "unknown")

    def test_reuses_model_checks_for_the_same_knowledge_snapshot(self):
        engine = InferenceEngine(KnowledgeBase())
        original_search = engine._search
        calls = 0

        def count_searches(assignment):
            nonlocal calls
            calls += 1
            return original_search(assignment)

        engine._search = count_searches
        first = engine.is_proven_safe((5, 5))
        calls_after_first_query = calls
        second = engine.is_proven_safe((5, 5))

        self.assertEqual(first, second)
        self.assertEqual(calls, calls_after_first_query)

    def test_global_minimum_mine_count_can_prove_remaining_cells_mined(self):
        kb = KnowledgeBase()
        remaining = {(8, 6), (8, 7), (8, 8)}
        for row in range(1, 9):
            for col in range(1, 9):
                cell = (row, col)
                if cell not in remaining and cell not in kb.safe_cells:
                    kb.mark_safe(cell, "test constraint")
        engine = InferenceEngine(kb)

        self.assertEqual(engine.is_proven_mine((8, 6)).status, "true")
        self.assertEqual(engine.is_proven_mine((8, 7)).status, "true")
        self.assertEqual(engine.is_proven_mine((8, 8)).status, "true")

    def test_proof_explanation_does_not_claim_a_redundant_tremor_clause_is_cause(self):
        kb = KnowledgeBase()
        remaining = {(8, 6), (7, 5), (8, 8)}
        for row in range(1, 9):
            for col in range(1, 9):
                cell = (row, col)
                if cell not in remaining and cell not in kb.safe_cells:
                    kb.mark_safe(cell, "test constraint")
        clause = frozenset(neighbours((8, 5)))
        kb.tremor_clauses.append(clause)
        kb.tremor_sources[clause] = {(8, 5)}

        result = InferenceEngine(kb).is_proven_mine((8, 6))

        self.assertEqual(result.status, "true")
        self.assertTrue(any("full constraint set" in reason for reason in result.explanation))
        self.assertTrue(any("mine count 3–5" in reason for reason in result.explanation))

    def test_possible_file_cells_excludes_cells_forced_mined(self):
        kb = KnowledgeBase()
        kb.tell_percept((4, 4), tremor=True, signal="STRONG")
        candidates = neighbours((4, 4))
        for cell in candidates[:-1]:
            kb.mark_safe(cell, "additional percept")

        possible = InferenceEngine(kb).possible_file_cells()

        self.assertEqual(possible, set(candidates[:-1]))

    def test_inconsistent_constraints_are_reported(self):
        kb = KnowledgeBase()
        for cell in [(2, 3), (3, 3), (4, 3), (5, 3), (6, 3), (7, 3)]:
            kb.tremor_clauses.append(frozenset({cell}))

        with self.assertRaises(InconsistentKnowledgeBase):
            InferenceEngine(kb).is_proven_safe((8, 8))

    def test_no_world_with_a_file_outside_all_mines_is_reported(self):
        kb = KnowledgeBase()
        file_cell = (4, 4)
        kb.file_candidates = {file_cell}
        for cell in [(2, 2), (3, 2), file_cell]:
            kb.tremor_clauses.append(frozenset({cell}))

        with self.assertRaises(InconsistentKnowledgeBase):
            InferenceEngine(kb).possible_file_cells()


if __name__ == "__main__":
    unittest.main()
