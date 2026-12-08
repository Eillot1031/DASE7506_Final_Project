"""Offline smoke checks of behavior at the harness boundary."""
import json
import unittest
from copy import deepcopy

from src.agent import Episode, select
from src.tasks import ROOT, check, demo_task, load

CONFIG = json.loads((ROOT / "config/experiment.json").read_text())


class HarnessSmoke(unittest.TestCase):
    def test_two_step_and_protected_state(self):
        task = demo_task()
        episode = Episode(task, 8, "full", CONFIG)
        episode.advance('{"tool":"find_item","arguments":{"name":"blue sample holder"}}', 100, 20)
        item_id = episode.steps[-1]["feedback"]["result"]["item_id"]
        self.assertNotIn(item_id, episode.messages[0]["content"])
        self.assertNotIn(item_id, episode.messages[1]["content"])
        episode.advance(json.dumps({"tool": "move_item", "arguments": {"item_id": item_id, "tray_id": "B"}}), 150, 23)
        episode.advance('{"final":"Done."}', 200, 7)
        row = episode.log({})
        self.assertEqual(row["input_tokens"], 450)
        self.assertEqual(row["executed_tools"], 2)
        self.assertTrue(row["assessment"]["success"])
        corrupted = deepcopy(row["final_state"])
        corrupted["trays"]["B"]["location"] = "cart"
        self.assertFalse(check(task, corrupted)["success"])
        self.assertNotEqual(task["initial_state"], episode.state)

    def test_budget_and_validation(self):
        episode = Episode(demo_task(), 8, "bm25", CONFIG)
        episode.advance('{"tool":"swap_items","arguments":{}}', 100, 20)
        self.assertEqual(episode.steps[-1]["feedback"]["error"], "unavailable_tool")
        episode.advance('{"tool":"move_item","arguments":{"item_id":42}}', 100, 20)
        self.assertEqual(episode.steps[-1]["feedback"]["error"], "tool_error")
        for _ in range(CONFIG["max_steps"] - 2):
            episode.advance("bad JSON", 100, 5)
        self.assertEqual(episode.termination, "budget")
        self.assertEqual(episode.state, episode.task["initial_state"])

    def test_pairing_contract(self):
        dev, test = load("dev"), load("test")
        self.assertEqual((len(dev), len(test)), (12, 60))
        self.assertFalse({t["seed"] for t in dev} & {t["seed"] for t in test})
        for task in dev + test:
            goal = task["goal"]
            self.assertNotEqual(task["initial_state"]["items"][goal["item_id"]][goal["field"]], goal["value"])
            self.assertNotIn(goal["item_id"], task["instruction"])
            for size in CONFIG["sizes"]:
                full = select(task["instruction"], size, "full", CONFIG)
                gold = set(task["required_tools"])
                bm = select(task["instruction"], size, "bm25", CONFIG)
                oracle = select(task["instruction"], size, "oracle", CONFIG, gold)
                self.assertEqual(len(full), size)
                self.assertEqual(len(bm), len(oracle))
                self.assertEqual(len(oracle), 4)
                self.assertLessEqual(gold, {tool.name for tool in oracle})
                self.assertEqual(tuple(t for t in full if t in oracle), oracle)
                if gold <= {tool.name for tool in bm}:
                    self.assertEqual(bm, oracle)


if __name__ == "__main__":
    unittest.main()
