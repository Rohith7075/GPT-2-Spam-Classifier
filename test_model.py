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


    def test_adapters(self):
        from model import enable_lora
        model = SMSModel(16, 2, 2, 32)
        args = (torch.tensor([[2, 4, 8]]), torch.tensor([3]))
        initial = model(*args).detach()
        enable_lora(model, rank=4, alpha=8)
        torch.testing.assert_close(model(*args), initial)
        before = model.blocks[0].qkv.base.weight.detach().clone()
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad])
        for _ in range(2):
            optimizer.zero_grad()
            torch.nn.functional.cross_entropy(model(*args), torch.tensor([1])).backward()
            optimizer.step()
        torch.testing.assert_close(model.blocks[0].qkv.base.weight, before)
        for name, p in model.named_parameters():
            trainable = name.startswith("classifier.") or ".down." in name or ".up." in name
            self.assertEqual(p.requires_grad, trainable)
            if trainable:
                self.assertGreater(p.grad.abs().sum().item(), 0)

    def test_full_counts(self):
        from spam import build
        with torch.device("meta"):
            for name, count in [("baseline", 7090946), ("lora", 1992194)]:
                net = build(name)
                self.assertEqual(sum(p.numel() for p in net.parameters() if p.requires_grad), count)


if __name__ == "__main__":
    unittest.main()
