import unittest

from knowledge import KnowledgeBase, KnowledgeContradiction
from sim import SIZE, neighbours


class KnowledgeBaseTests(unittest.TestCase):
    def test_starts_with_fixed_clear_cells_and_all_file_candidates(self):
        kb = KnowledgeBase()

        self.assertTrue({(1, 1), (1, 2), (2, 1)} <= kb.safe_cells)
        self.assertEqual(len(kb.file_candidates), SIZE * SIZE)
        self.assertEqual((kb.min_mines, kb.max_mines, kb.file_count), (3, 5, 1))

    def test_no_tremor_proves_in_grid_neighbours_safe(self):
        kb = KnowledgeBase()
        kb.tell_percept((1, 1), tremor=False, signal="NONE")

        self.assertEqual(set(neighbours((1, 1))), {(1, 2), (2, 1)})
        self.assertTrue(set(neighbours((1, 1))) <= kb.safe_cells)

    def test_non_corner_edge_has_only_three_in_grid_neighbours(self):
        kb = KnowledgeBase()
        kb.tell_percept((1, 4), tremor=False, signal="NONE")

        self.assertEqual(set(neighbours((1, 4))), {(1, 3), (1, 5), (2, 4)})
        self.assertTrue({(1, 3), (1, 5), (2, 4)} <= kb.safe_cells)

    def test_tremor_true_records_disjunction_without_marking_all_mines(self):
        kb = KnowledgeBase()
        kb.tell_percept((4, 4), tremor=True, signal="NONE")
        clause = frozenset(neighbours((4, 4)))

        self.assertIn(clause, kb.tremor_clauses)
        self.assertTrue(clause.isdisjoint(kb.mine_cells))
        self.assertTrue(clause.isdisjoint(kb.safe_cells))

    def test_signal_filters_file_candidates_by_exact_distance(self):
        cases = (("STRONG", 1), ("WEAK", 2), ("NONE", 3))
        for signal, minimum_distance in cases:
            with self.subTest(signal=signal):
                kb = KnowledgeBase()
                kb.tell_percept((4, 4), tremor=False, signal=signal)
                distances = [abs(r - 4) + abs(c - 4) for r, c in kb.file_candidates]
                if signal == "NONE":
                    self.assertTrue(all(distance >= minimum_distance for distance in distances))
                else:
                    self.assertEqual(set(distances), {minimum_distance})

    def test_none_signal_does_not_filter_after_pickup(self):
        kb = KnowledgeBase()
        kb.tell_percept((4, 4), tremor=False, signal="NONE", has_file=True)

        self.assertEqual(kb.file_candidates, {(4, 4)})

    def test_marking_mine_removes_file_candidate(self):
        kb = KnowledgeBase()
        kb.mark_mine((3, 3), "test fact")

        self.assertIn((3, 3), kb.mine_cells)
        self.assertNotIn((3, 3), kb.file_candidates)

    def test_cell_cannot_be_both_safe_and_mine(self):
        kb = KnowledgeBase()
        with self.assertRaises(KnowledgeContradiction):
            kb.mark_mine((1, 1), "contradict fixed safe cell")

    def test_no_tremor_conflicting_with_positive_clause_is_rejected(self):
        kb = KnowledgeBase()
        kb.tell_percept((4, 4), tremor=True, signal="NONE")
        for cell in neighbours((4, 4)):
            with self.subTest(cell=cell):
                if cell == neighbours((4, 4))[-1]:
                    with self.assertRaises(KnowledgeContradiction):
                        kb.mark_safe(cell, "conflicting sensor fact")
                else:
                    kb.mark_safe(cell, "sensor fact")

    def test_contradictory_no_tremor_percept_does_not_partially_update_facts(self):
        kb = KnowledgeBase()
        kb.tell_percept((4, 4), tremor=True, signal="WEAK")
        safe_before = set(kb.safe_cells)

        with self.assertRaises(KnowledgeContradiction):
            kb.tell_percept((4, 4), tremor=False, signal="WEAK")

        self.assertEqual(kb.safe_cells, safe_before)

    def test_contradictory_signal_does_not_partially_update_percept(self):
        kb = KnowledgeBase()
        kb.tell_percept((4, 4), tremor=False, signal="STRONG")
        safe_before = set(kb.safe_cells)
        candidates_before = set(kb.file_candidates)

        with self.assertRaises(KnowledgeContradiction):
            kb.tell_percept((5, 5), tremor=False, signal="WEAK")

        self.assertEqual(kb.safe_cells, safe_before)
        self.assertEqual(kb.file_candidates, candidates_before)


if __name__ == "__main__":
    unittest.main()
