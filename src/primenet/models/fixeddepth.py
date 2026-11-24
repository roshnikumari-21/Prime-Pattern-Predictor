"""Fixed-depth models - the barrier track.

These are the architectures the literature uses, reimplemented so their claims
can be reproduced and measured against the trial-division baseline. The
prediction the experiments test:

    A fixed-depth, log-precision transformer or MLP lies in uniform TC^0
    (Merrill & Sabharwal, arXiv:2207.00729). PRIMES is not known to be in
    TC^0, nor even in NC. So no amount of width, data, or training makes one
    of these an exact decider at unbounded bit-length; what it can learn is a
    small-prime sieve, which is exponential in the bit-length and therefore
    not a polynomial-time route.

The falsifiable consequences, which ``track_a_classifiers/results/`` records:

1. accuracy tracks the trial-division baseline and does not exceed it by much;
2. accuracy collapses on ``hard_composites`` (no factor below 10^4);
3. accuracy degrades toward chance when extrapolating to unseen bit-lengths.

If any of those fail, the thesis is wrong and that is the more interesting
result - so they are measured, not assumed.
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["MLP", "ResNetClassifier", "FixedDepthTransformer", "build_model"]


class MLP(nn.Module):
    def __init__(
        self, in_dim: int, width: int = 512, depth: int = 4, dropout: float = 0.0
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        d = in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.ReLU()]
            if dropout:
                layers.append(nn.Dropout(dropout))
            d = width
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class _Block(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(torch.relu(self.fc1(self.norm(x))))


class ResNetClassifier(nn.Module):
    """Residual MLP - the 'ResNet feature extractor' half of arXiv:2402.03363."""

    def __init__(self, in_dim: int, width: int = 512, depth: int = 8) -> None:
        super().__init__()
        self.stem = nn.Linear(in_dim, width)
        self.blocks = nn.ModuleList(_Block(width) for _ in range(depth))
        self.head = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for b in self.blocks:
            h = b(h)
        return self.head(h).squeeze(-1)


class FixedDepthTransformer(nn.Module):
    """Encoder-only transformer over the encoded input treated as a sequence.

    Depth is a hyperparameter and does **not** grow with the input's
    bit-length. That is precisely the property the TC^0 result constrains, and
    the reason this model is expected to plateau where
    :class:`~primenet.models.loopnet.MillerRabinLoopNet` does not.
    """

    def __init__(
        self,
        in_dim: int,
        d_model: int = 128,
        depth: int = 6,
        heads: int = 4,
        ff: int = 512,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.embed = nn.Linear(1, d_model)
        self.pos = nn.Parameter(torch.randn(1, in_dim, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model, heads, ff, batch_first=True, norm_first=True
        )
        self.enc = nn.TransformerEncoder(layer, depth)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x.unsqueeze(-1)) + self.pos
        return self.head(self.enc(h).mean(dim=1)).squeeze(-1)


def build_model(name: str, in_dim: int, **kw) -> nn.Module:
    builders = {
        "mlp": MLP,
        "resnet": ResNetClassifier,
        "transformer": FixedDepthTransformer,
    }
    if name not in builders:
        raise KeyError(f"unknown model {name!r}; have {sorted(builders)}")
    return builders[name](in_dim, **kw)
