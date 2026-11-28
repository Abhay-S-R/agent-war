import unittest

from planner import information_gain, plan_next_action, shortest_safe_path


class PlannerTests(unittest.TestCase):
    def test_shortest_safe_path_uses_only_proven_safe_cells(self):
        safe = {(1, 1), (1, 2), (2, 1), (2, 2), (3, 2), (3, 1)}

        path = shortest_safe_path((1, 1), (3, 1), safe)

        self.assertEqual(path, [(1, 1), (2, 1), (3, 1)])

    def test_shortest_safe_path_returns_empty_when_route_crosses_unknown_cells(self):
        path = shortest_safe_path((1, 1), (3, 1), {(1, 1), (3, 1)})

        self.assertEqual(path, [])

    def test_shortest_safe_path_can_follow_the_board_edge(self):
        safe = {(1, 1), (1, 2), (1, 3), (1, 4)}

        self.assertEqual(
            shortest_safe_path((1, 1), (1, 4), safe),
            [(1, 1), (1, 2), (1, 3), (1, 4)],
        )

    def test_information_gain_uses_expected_remaining_candidates(self):
        candidates = {(2, 3), (2, 4), (4, 2), (4, 4)}

        self.assertEqual(information_gain((2, 2), candidates), 2.5)
        self.assertEqual(information_gain((6, 6), candidates), 0.0)

    def test_exploration_prefers_a_safe_destination_with_more_information(self):
        target = (2, 2)
        low_information_target = (6, 6)
        safe = {
            (1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6),
            (2, 2), (2, 3), (2, 6), (3, 6), (4, 6), (5, 6), (6, 6),
        }
        visited = safe - {target, low_information_target}
        candidates = {(2, 3), (2, 4), (4, 2), (4, 4)}

        plan = plan_next_action((1, 1), safe, visited, candidates, actions_left=100)

        self.assertEqual(plan.status, "MOVE")
        self.assertEqual(plan.target, target)
        self.assertEqual(plan.action, ("MOVE", "E"))

    def test_exploration_does_not_spend_actions_needed_to_return_and_extract(self):
        plan = plan_next_action(
            (1, 1), {(1, 1), (1, 2)}, {(1, 1)}, {(1, 2)}, actions_left=2,
        )

        self.assertEqual(plan.status, "NO_PROVEN_MOVE")
        self.assertIsNone(plan.action)

    def test_single_file_candidate_is_selected_directly(self):
        target = (1, 2)
        plan = plan_next_action(
            (1, 1), {(1, 1), target}, {(1, 1)}, {target}, actions_left=10,
        )

        self.assertEqual(plan.target, target)
        self.assertEqual(plan.action, ("MOVE", "E"))

    def test_carrier_extracts_at_mp(self):
        plan = plan_next_action(
            (1, 1), {(1, 1)}, {(1, 1)}, set(), actions_left=1, has_file=True,
        )

        self.assertEqual(plan.status, "EXTRACT")
        self.assertEqual(plan.action, ("EXTRACT",))

    def test_carrier_uses_exact_budget_for_return_and_extraction(self):
        plan = plan_next_action(
            (2, 1), {(1, 1), (1, 2), (2, 1)}, {(1, 1), (2, 1)}, set(),
            actions_left=2, has_file=True,
        )

        self.assertEqual(plan.status, "MOVE")
        self.assertEqual(plan.action, ("MOVE", "S"))

    def test_carrier_returns_to_mp_over_safe_path(self):
        plan = plan_next_action(
            (2, 1), {(1, 1), (1, 2), (2, 1)}, {(1, 1), (2, 1)}, set(),
            actions_left=4, has_file=True,
        )

        self.assertEqual(plan.status, "MOVE")
        self.assertEqual(plan.target, (1, 1))
        self.assertEqual(plan.action, ("MOVE", "S"))

    def test_carrier_stops_if_safe_return_path_is_unknown(self):
        plan = plan_next_action(
            (3, 3), {(3, 3)}, {(3, 3)}, set(), actions_left=10, has_file=True,
        )

        self.assertEqual(plan.status, "NO_SAFE_RETURN")
        self.assertIsNone(plan.action)


if __name__ == "__main__":
    unittest.main()
