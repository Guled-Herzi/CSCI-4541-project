import math
import unittest
import torch
from data import sample, SPLITS
from evaluate import lagging
from oracle import rollout
from policies import wait_all, wait_k
from translator import Prediction, distribution, greedy, stream


class Mock:
    eos = 0

    def predict(self, source, ids):
        n = len(source.split())
        token = 0 if len(ids) >= n else (9 if n == 1 else len(ids) + 1)
        return Prediction(token, .8, .6, .7)

    def decode(self, ids):
        return " ".join(map(str, ids))


class TestStream(unittest.TestCase):
    def setUp(self):
        self.mt = Mock()
        self.source = "a b c d e f g h i"

    def test_prefix_only(self):
        seen = []
        def spy(s, predict):
            seen.append((s, predict))
            return False
        stream(self.mt, "same two words", spy)
        stream(self.mt, "same two totally different words", spy)
        for left, right in zip(seen[:2], seen[2:4]):
            self.assertEqual(left[0], right[0])
            self.assertEqual(left[1](), right[1]())
            self.assertEqual(set(vars(left[0])), {"source", "ids", "read", "written",
                                                  "finished", "target"})
        self.assertEqual(seen[0][1]().token, 9)

    def test_irreversible(self):
        result = stream(self.mt, self.source, wait_k(1))
        self.assertEqual(result["tokens"][0], 9)
        for state in result["trace"]:
            self.assertEqual(state["ids"], result["tokens"][:state["written"]])

    def test_early_eos_and_limits(self):
        result = stream(self.mt, "one two", lambda *_: True)
        self.assertEqual(result["trace"][2]["forced"], "early_eos")
        self.assertEqual(result["tokens"], (9, 2))
        self.assertEqual(result["status"], "complete")
        self.assertEqual(stream(self.mt, "", wait_all)["status"], "empty")
        self.assertEqual(stream(self.mt, self.source, wait_all, 2)["status"], "truncated")

    def test_oracle(self):
        result = rollout(self.mt, self.source)
        self.assertEqual(result["tokens"], greedy(self.mt, self.source))
        self.assertEqual(result["delays"][:3], [2, 2, 3])

    def test_schedules(self):
        for k in [1, 3, 5, 7, 10]:
            result = stream(self.mt, self.source, wait_k(k))
            self.assertEqual(result["delays"], [min(k+i, 9) for i in range(9)])

    def test_wait_all(self):
        result = stream(self.mt, self.source, wait_all)
        self.assertEqual(result["tokens"], greedy(self.mt, self.source))
        self.assertEqual(result["delays"], [9]*9)

    def test_split_independence(self):
        corpus = {s: [{"translation": {"en": x, "es": "ref"}}
                      for x in ("Same  text" if s == "test" else "same text", s)]
                  for s in SPLITS}
        rows, audit = sample(corpus, dict(train=1, validation=1, test=2), 42)
        self.assertEqual(len({r["source"].casefold() for v in rows.values() for r in v}), 4)
        self.assertEqual(audit["train"]["overlap_test"], 1)

    def test_pilot_exclusion(self):
        corpus = {s: [{"translation": {"en": f"{s} {i}", "es": "ref"}} for i in range(6)]
                  for s in SPLITS}
        sizes = dict.fromkeys(SPLITS, 3)
        pilot, _ = sample(corpus, sizes, 42)
        main, _ = sample(corpus, sizes, 42, skip_test=3)
        self.assertFalse(any(r in pilot["test"] for r in main["test"]))

    def test_word_latency(self):
        self.assertEqual(lagging(4, [4]*3), 4)
        self.assertEqual(lagging(4, [2, 3, 4, 4]), 2)
        self.assertEqual(lagging(4, [1, 4]), 1.5)
        self.assertIsNone(lagging(4, []))
        self.mt.decode = lambda ids: "".join(map(str, ids))
        self.assertEqual(stream(self.mt, "one two", wait_k(1))["delays"], [2])

    def test_full_entropy(self):
        p = distribution(torch.zeros(50))
        self.assertAlmostEqual(p.entropy, math.log(50), places=5)
        self.assertEqual(p.margin, 0)
