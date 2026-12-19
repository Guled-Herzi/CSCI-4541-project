import unittest
from unittest.mock import Mock as Spy
import numpy as np
from test_stream import Mock
from evaluate import select_fixed, compare
from oracle import decisions, rollout
from policies import features, learned
from train import classification, tune
from translator import stream, greedy


class EvaluationTests(unittest.TestCase):
    def test_labels_match_rollout(self):
        mt = Mock()
        row = {"id": "x", "source": "a b c d"}
        labels = list(decisions(mt, row, greedy(mt, row["source"])))
        trace = rollout(mt, row["source"])["trace"]
        actual = [dict(id="x", **{k: v for k, v in s.items() if k != "forced"})
                  for s in trace if s["forced"] is None]
        self.assertEqual(labels, actual)
        self.assertTrue(all("reference" not in r for r in labels))

    def test_no_duplicate_forward_on_write(self):
        mt = Mock()
        mt.predict = Spy(wraps=mt.predict)
        result = stream(mt, "one two three", learned(lambda rows: [1], .5, True))
        self.assertEqual(mt.predict.call_count, len(result["trace"]) - 1)

    def test_features(self):
        row = dict(source="From the bank,", target="Desde el", read=3, written=2)
        x = features(row)
        self.assertEqual(features(row, True), {"read": 3, "written": 2})
        for key in ("source:the bank", "target:desde el", "source_punct", "last=bank,"):
            self.assertEqual(x[key], 1)

    def test_metrics(self):
        y = np.array([0, 0, 1, 1])
        m = classification(y, [0, 1, 1, 1])
        self.assertEqual(m["confusion"], [[1, 1], [0, 2]])
        self.assertAlmostEqual(m["write_precision"], 2/3)
        self.assertEqual(tune(y, np.array([.1, .2, .7, .8]))["threshold"], .5)

    def test_objective_requires_both_metrics(self):
        scores = {"wait-1": dict(bleu=15, al=1), "wait-3": dict(bleu=19, al=5),
                  "wait-5": dict(bleu=20, al=6)}
        self.assertEqual(select_fixed(scores), "wait-3")
        for name, bleu, al in [("length", 17, 2), ("logistic", 20, 5),
                               ("context", 18, 4), ("hybrid", 20, 3)]:
            scores[name] = dict(bleu=bleu, al=al)
        results = compare({k: dict(**v, latency_n=3, n=3) for k, v in scores.items()},
                          "wait-3")["comparisons"]
        self.assertEqual([m["meets_target"] for m in results.values()], [False, False, True, True])
