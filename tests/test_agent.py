import json
import tempfile
import unittest
from pathlib import Path

import agent
from sim import Sim


class AgentIntegrationTests(unittest.TestCase):
    def test_agent_finds_file_returns_to_mp_and_extracts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            map_file = root / "mission.json"
            map_file.write_text(json.dumps({
                "size": 8,
                "mp": [1, 1],
                "file": [1, 2],
                "mines": [[8, 8], [8, 7], [7, 8]],
                "actions": 100,
            }), encoding="utf-8")
            sim = Sim(map_file, root, root)
            trace_file = root / "trace.log"
            old_trace_path = agent.TRACE_PATH
            agent.TRACE_PATH = trace_file
            try:
                agent.run(sim)
            finally:
                agent.TRACE_PATH = old_trace_path

            self.assertEqual(sim.summary()["file_extracted"], True)
            self.assertEqual(sim.summary()["agent_alive"], True)
            self.assertIn('"result": "EXTRACTED"', trace_file.read_text(encoding="utf-8"))

    def test_agent_handles_a_generated_layout_different_from_both_practice_maps(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            map_file = root / "independent_layout.json"
            map_file.write_text(json.dumps({
                "size": 8,
                "mp": [1, 1],
                "file": [4, 4],
                "mines": [[1, 8], [2, 8], [8, 8], [8, 7]],
                "actions": 100,
            }), encoding="utf-8")
            sim = Sim(map_file, root, root)
            old_trace_path = agent.TRACE_PATH
            agent.TRACE_PATH = root / "trace.log"
            try:
                agent.run(sim)
            finally:
                agent.TRACE_PATH = old_trace_path

            self.assertTrue(sim.summary()["file_extracted"])
            self.assertTrue(sim.summary()["agent_alive"])

    def test_agent_stops_after_a_refused_move_instead_of_repeating_it(self):
        class BlockedSim:
            def __init__(self):
                self.calls = 0

            def reset(self):
                return {
                    "pos": (1, 1), "tremor": False, "signal": "NONE",
                    "last_result": "START", "agent_alive": True, "has_file": False,
                    "actions_left": 100, "mission_over": False,
                }

            def step(self, action):
                self.calls += 1
                mission_over = self.calls >= 2
                return {
                    "pos": (1, 1), "tremor": False, "signal": "NONE",
                    "last_result": "BLOCKED", "agent_alive": True, "has_file": False,
                    "actions_left": 100 - self.calls, "mission_over": mission_over,
                }

        with tempfile.TemporaryDirectory() as directory:
            sim = BlockedSim()
            old_trace_path = agent.TRACE_PATH
            agent.TRACE_PATH = Path(directory) / "trace.log"
            try:
                agent.run(sim)
            finally:
                agent.TRACE_PATH = old_trace_path

        self.assertEqual(sim.calls, 1)

    def test_return_trace_proves_the_next_cell_not_only_mp(self):
        with tempfile.TemporaryDirectory() as directory:
            trace_file = Path(directory) / "trace.log"
            old_trace_path = agent.TRACE_PATH
            agent.TRACE_PATH = trace_file
            try:
                agent.run(Sim.practice("map_A"))
            finally:
                agent.TRACE_PATH = old_trace_path

            entries = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
            first_return = next(
                entry for entry in entries
                if entry.get("decision", {}).get("reason", "").startswith("Return to MP")
            )

            self.assertEqual(first_return["decision"]["proof_cell"], [1, 7])
            self.assertTrue(first_return["decision"]["proof"])
            self.assertIn(
                first_return["level2"]["safe_query"]["rule"],
                {"safe_from_no_tremor", "safe_from_level1_proof"},
            )


if __name__ == "__main__":
    unittest.main()
