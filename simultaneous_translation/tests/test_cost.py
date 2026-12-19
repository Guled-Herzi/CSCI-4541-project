import unittest
import torch
from unittest.mock import patch
from tempfile import TemporaryDirectory
import sys
import data
from cost import choose, matched_threshold
from train import weighted_loss


class CostTests(unittest.TestCase):
    def test_matched_boundary(self):
        self.assertAlmostEqual(matched_threshold(1.5,.8),8/11)
        self.assertAlmostEqual(matched_threshold(1,.8),.8)
        self.assertAlmostEqual(matched_threshold(3,.5),.25)

    def test_missed_write_cost(self):
        logits = torch.tensor([[3., -1.], [3., -1.]])
        labels = torch.tensor([1, 0])
        base = weighted_loss(logits, labels, reduction="none")
        raised = weighted_loss(logits, labels, 3., reduction="none")
        self.assertAlmostEqual(float(raised[0]), float(base[0] * 3))
        self.assertEqual(float(base[1]), float(raised[1]))
        self.assertEqual(weighted_loss(logits, labels),
                         torch.nn.functional.cross_entropy(logits, labels))

    def test_cli_forwards_skip_test(self):
        with TemporaryDirectory() as directory:
            with patch.object(sys, 'argv', ['data.py', '--out', directory, '--skip-test', '100']), \
                 patch('datasets.load_dataset', return_value={}), \
                 patch('huggingface_hub.hf_hub_download', return_value='file'), \
                 patch.object(data, 'sample', return_value=({}, {})) as sample:
                data.main()
                self.assertEqual(sample.call_args.args[-1], 100)

    def test_validation_quality_constraint(self):
        points = [dict(bleu=20, al=4, complete=1, latency_n=5, n=5),
                  dict(bleu=18, al=1, complete=1, latency_n=5, n=5),
                  dict(bleu=21, al=2, complete=.8, latency_n=5, n=5)]
        self.assertEqual(choose(points, 19), points[0])
        self.assertIsNone(choose(points, 22))
