"""GPT-2 small with a two-class readout. Input batches are right-padded."""
import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.out = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.expand = nn.Linear(width, width * 4)
        self.reduce = nn.Linear(width * 4, width)

    def forward(self, x):
        b, t, d = x.shape
        mixed = self.qkv(self.norm1(x)).reshape(b, t, 3, self.heads, d // self.heads)
        q, k, v = mixed.permute(2, 0, 3, 1, 4).unbind(0)
        context = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(context.transpose(1, 2).reshape(b, t, d))
        return x + self.reduce(F.gelu(self.expand(self.norm2(x)), approximate="tanh"))


class SMSModel(nn.Module):
    def __init__(self, width=768, heads=12, depth=12, vocab=50257):
        super().__init__()
        self.tokens = nn.Embedding(vocab, width)
        self.positions = nn.Embedding(1024, width)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.final = nn.LayerNorm(width)
        self.classifier = nn.Linear(width, 2)
        self.requires_grad_(False)
        for layer in (self.blocks[-1], self.final, self.classifier):
            layer.requires_grad_(True)

    def forward(self, ids, lengths):
        pos = torch.arange(ids.size(1), device=ids.device)
        x = self.tokens(ids) + self.positions(pos)
        for block in self.blocks:
            x = block(x)
        # Causal attention keeps subsequent padding out of this representation.
        last = x[torch.arange(len(ids), device=ids.device), lengths - 1]
        return self.classifier(self.final(last))

    @torch.no_grad()
    def load_gpt2(self, path):
        from safetensors import safe_open
        with safe_open(str(path), framework="pt", device="cpu") as source:
            prefix = "" if "wte.weight" in source.keys() else "transformer."

            def read(key):
                return source.get_tensor(prefix + key)

            def copy_layer(layer, key):
                weight = read(key + ".weight")
                # GPT-2 stores its Conv1D projections in input-by-output order.
                layer.weight.copy_(weight.T if isinstance(layer, nn.Linear) else weight)
                layer.bias.copy_(read(key + ".bias"))

            self.tokens.weight.copy_(read("wte.weight"))
            self.positions.weight.copy_(read("wpe.weight"))
            copy_layer(self.final, "ln_f")
            for i, block in enumerate(self.blocks):
                for name, layer in [("ln_1", block.norm1), ("attn.c_attn", block.qkv),
                                    ("attn.c_proj", block.out), ("ln_2", block.norm2),
                                    ("mlp.c_fc", block.expand), ("mlp.c_proj", block.reduce)]:
                    copy_layer(layer, f"h.{i}.{name}")
