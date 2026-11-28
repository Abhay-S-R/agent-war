import unittest

from state import RunState


class RunStateTests(unittest.TestCase):
    def test_starts_empty(self):
        state = RunState()

        self.assertIsNone(state.pos)
        self.assertEqual(state.visited, set())
        self.assertEqual(state.observations, {})
        self.assertEqual(state.actions_left, 100)
        self.assertFalse(state.has_file)
        self.assertFalse(state.mission_over)

    def test_update_tracks_position_observation_and_status(self):
        state = RunState()
        state.update({
            "pos": (1, 1),
            "tremor": False,
            "signal": "NONE",
            "last_result": "START",
            "has_file": False,
            "actions_left": 100,
            "mission_over": False,
        })

        self.assertEqual(state.pos, (1, 1))
        self.assertEqual(state.visited, {(1, 1)})
        self.assertEqual(state.observations[(1, 1)][0]["signal"], "NONE")
        self.assertEqual(state.last_result, "START")

    def test_revisit_keeps_history_and_surfaces_conflict(self):
        state = RunState()
        first = {
            "pos": (3, 4), "tremor": False, "signal": "WEAK",
            "last_result": "OK", "has_file": False,
            "actions_left": 20, "mission_over": False,
        }
        state.update(first)
        state.update({**first, "tremor": True, "actions_left": 10})

        self.assertEqual(len(state.observations[(3, 4)]), 2)
        self.assertEqual(state.contradictions[0]["field"], "tremor")
        self.assertEqual(state.contradictions[0]["previous"], False)
        self.assertEqual(state.contradictions[0]["current"], True)

    def test_signal_change_after_pickup_is_not_conflicting(self):
        state = RunState()
        state.update({
            "pos": (4, 4), "tremor": False, "signal": "STRONG",
            "last_result": "OK", "has_file": False,
            "actions_left": 20, "mission_over": False,
        })
        state.update({
            "pos": (4, 4), "tremor": False, "signal": "NONE",
            "last_result": "FOUND_FILE", "has_file": True,
            "actions_left": 19, "mission_over": False,
        })

        self.assertTrue(state.has_file)
        self.assertEqual(state.contradictions, [])

    def test_terminal_percept_updates_state(self):
        state = RunState()
        state.update({
            "pos": (1, 1), "tremor": False, "signal": "NONE",
            "last_result": "EXTRACTED", "has_file": True,
            "actions_left": 4, "mission_over": True,
        })

        self.assertTrue(state.mission_over)
        self.assertTrue(state.has_file)
        self.assertEqual(state.actions_left, 4)


if __name__ == "__main__":
    unittest.main()
