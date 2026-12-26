import unittest
import torch
from model import SMSModel
from spam import metrics


class Tests(unittest.TestCase):
    def test_padding(self):
        net = SMSModel(16, 2, 2, 32)
        lengths = torch.tensor([2])
        first = net(torch.tensor([[1, 7]]), lengths)
        padded = net(torch.tensor([[1, 7, 15, 16]]), lengths)
        torch.testing.assert_close(first, padded)
        first.sum().backward()
        self.assertIsNone(net.blocks[0].qkv.weight.grad)
        self.assertIsNotNone(net.blocks[-1].qkv.weight.grad)
        self.assertIsNotNone(net.classifier.weight.grad)

    def test_counts(self):
        result = metrics([7, 1, 2, 3])
        self.assertAlmostEqual(result["precision"], .75)
        self.assertAlmostEqual(result["recall"], .6)
        self.assertAlmostEqual(result["f1"], 2/3)


if __name__ == "__main__":
    unittest.main()
