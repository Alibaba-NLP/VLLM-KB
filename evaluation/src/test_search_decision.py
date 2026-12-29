import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from score_with_search_decision_all import _count_rag_ratio, get_search_decision, combin_metric


class SearchDecisionTest(unittest.TestCase):
    def test_bad_score_does_not_shift_later_examples(self):
        args = SimpleNamespace(rag_threshold=4.0)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "decisions.jsonl"
            values = [True, 0.0, 4.0, 6.0, "false", "true"]
            path.write_text("".join(json.dumps({"search_decision": v}) + "\n" for v in values))
            decisions = get_search_decision(path, args)
            self.assertEqual(decisions, [1, 0, 1, 0, 0, 1])
            self.assertEqual(_count_rag_ratio(path, args), 0.5)
            rag = {"acc": [1, 0, 1, 0, 0, 1]}
            plain = {"acc": [0, 1, 0, 1, 1, 0]}
            self.assertEqual(combin_metric(rag, plain, decisions, args)["acc"], 1.0)
