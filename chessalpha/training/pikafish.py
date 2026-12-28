"""CA-NNUE v3 building blocks. Keep flags and layout in sync with pika_features.hpp."""

import torch
from torch import nn
from torch.nn import functional as F

FLAGS = ("nnue_material", "nnue_threats", "nnue_pairwise", "nnue_dual",
         "nnue_skip", "nnue_psqt", "nnue_qat")


def layout(variant, config):
    xq = variant == "xiangqi"
    count = (846 * 6 if xq else 736 * 8) * (4 if config["nnue_material"] else 1)
    if config["nnue_threats"]:
        count += 66562 if xq else 86808
    flags = sum(1 << i for i, key in enumerate(FLAGS) if config[key])
    return count, {"flags": flags, "heads": config["nnue_heads"]}


def embedding(count, width):
    # The extra row masks unused slots. EmbeddingBag avoids allocating a
    # [batch, 2, 288, width] intermediate for a sparse set of relations.
    return nn.EmbeddingBag(count + 1, width, mode="sum", padding_idx=count)


def projection(layer, x, qat):
    if not qat:
        return layer(x)
    # Straight-through gradients. Match Dense8's per-output signed weights
    # and unsigned activation rounding, keeping biases and output in FP32.
    w = layer.weight
    with torch.no_grad():
        peak = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
        quant = w.sign() * (w.abs() / peak * 127 + 0.5).floor() * (peak / 127)
        x_delta = (x * 255 + 0.5).floor() / 255 - x
        w_delta = quant - w
    return F.linear(x + x_delta, w + w_delta, layer.bias)


class Head(nn.Module):
    def __init__(self, config):
        super().__init__()
        w, h, h2 = (config[k] for k in ("nnue_width", "nnue_hidden", "nnue_hidden2"))
        self.skip = config["nnue_skip"]
        self.dual = config["nnue_dual"]
        factor = 2 if self.dual else 1
        self.first = nn.Linear(w if config["nnue_pairwise"] else 2 * w, h)
        self.second = nn.Linear(factor * h, h2) if h2 else None
        self.output = nn.Linear(factor * (h + h2), 1)

    def activate(self, raw):
        x = raw.clamp(0, 1)
        return torch.cat((x, x.square()), dim=-1) if self.dual else x

    def forward(self, x, qat):
        raw = projection(self.first, x, qat)
        first = self.activate(raw)
        if self.second is not None:
            second = self.activate(projection(self.second, first, qat))
            first = torch.cat((first, second), dim=-1)
        result = self.output(first)
        if self.skip:
            result = result + (raw[:, -2] - raw[:, -1]).unsqueeze(1)
        return result

    def tensors(self, scale):
        yield self.first.weight
        yield self.first.bias
        if self.second is not None:
            yield self.second.weight
            yield self.second.bias
        yield self.output.weight * scale
        yield self.output.bias * scale
