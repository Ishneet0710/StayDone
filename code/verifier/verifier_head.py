"""Task-conditioned pooling head shared by the StayDone verifier experiments."""

import torch
from torch import nn


class Head(nn.Module):
    def __init__(self, d=256, ntask=10, ntok=34):
        super().__init__()
        self.ln = nn.LayerNorm(768)
        self.proj = nn.Linear(768, d)
        self.pos = nn.Parameter(torch.zeros(ntok, d))
        self.task = nn.Embedding(ntask, d)
        self.attn = nn.MultiheadAttention(d, 4, batch_first=True, dropout=0.1)
        self.mlp = nn.Sequential(
            nn.LayerNorm(2 * d), nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(0.1), nn.Linear(d, 1)
        )
        self.tbias = nn.Embedding(ntask, 1)
        nn.init.zeros_(self.tbias.weight)

    def forward(self, x, b):
        h = self.proj(self.ln(x.float())) + self.pos
        q = self.task(b)[:, None]
        p, _ = self.attn(q, h, h)
        return self.mlp(torch.cat([p[:, 0], q[:, 0]], -1))[:, 0] + self.tbias(b)[:, 0]
