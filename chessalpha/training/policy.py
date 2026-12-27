"""Trainable residual policy/value baseline and checked dynamic ONNX export."""

import argparse
import json
from pathlib import Path

import onnx
import torch
from torch import nn

from ..bindings import Runtime
from . import settings
from .data import atomic_output

SHAPES = {"chess": (60, 8, 8, 4184), "xiangqi": (66, 10, 9, 8100)}


def conv(inputs, outputs, kernel):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel, padding=kernel // 2, bias=False), nn.BatchNorm2d(outputs)
    )


class Residual(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.layers = nn.Sequential(conv(width, width, 3), nn.ReLU(), conv(width, width, 3))

    def forward(self, x):
        return torch.relu(x + self.layers(x))


class PolicyValue(nn.Module):
    def __init__(self, variant, **architecture):
        super().__init__()
        self.variant = variant
        if architecture.keys() - set(settings.MODEL_KEYS):
            raise ValueError("未知网络结构参数")
        self.architecture = settings.architecture(settings.normalize("policy", architecture))
        width = self.architecture["model_channels"]
        blocks = self.architecture["model_blocks"]
        pi = self.architecture["policy_channels"]
        v = self.architecture["value_channels"]
        hidden = self.architecture["value_hidden"]
        channels, h, w, actions = SHAPES[variant]
        self.body = nn.Sequential(
            conv(channels, width, 3), nn.ReLU(), *(Residual(width) for _ in range(blocks))
        )
        self.policy = nn.Sequential(
            conv(width, pi, 1), nn.ReLU(), nn.Flatten(), nn.Linear(pi * h * w, actions)
        )
        self.value = nn.Sequential(
            conv(width, v, 1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(v * h * w, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
            nn.Tanh(),
        )

    def forward(self, x):
        shared = self.body(x)
        return self.policy(shared), self.value(shared)


def load_weights(variant, path):
    """Recover the residual network from raw weights or a complete training checkpoint."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    try:
        weights = state.get("model", state)
        net = PolicyValue(
            variant,
            model_channels=weights["body.0.0.weight"].size(0),
            model_blocks=sum(
                k.startswith("body.") and k.endswith(".layers.0.0.weight") for k in weights
            ),
            policy_channels=weights["policy.0.0.weight"].size(0),
            value_channels=weights["value.0.0.weight"].size(0),
            value_hidden=weights["value.3.weight"].size(0),
        )
        net.load_state_dict(weights)
    except (KeyError, AttributeError, IndexError, RuntimeError) as exc:
        raise ValueError("策略权重与棋种或网络结构不匹配") from exc
    return net


def loss(outputs, mask, policy, value, value_valid, *, policy_weight=1.0, value_weight=1.0):
    logits, pred = outputs
    mask = mask.bool()
    if (
        not mask.any(dim=1).all()
        or (policy[~mask] != 0).any()
        or (policy < 0).any()
        or not torch.allclose(policy.sum(1), torch.ones_like(policy[:, 0]))
    ):
        raise ValueError("invalid policy targets")
    log_prob = logits.masked_fill(~mask, -torch.inf).log_softmax(dim=1).masked_fill(~mask, 0)
    valid = value_valid.bool().flatten()
    error = (pred.flatten()[valid] - value.flatten()[valid]).square()
    return -policy_weight * (policy * log_prob).sum(1).mean() + value_weight * error.sum() / max(
        1, error.numel()
    )


@torch.no_grad()
def export(model, path):
    variant = model.variant
    shape = SHAPES[variant][:3]
    model = model.cpu().eval()
    with atomic_output(path) as tmp:
        torch.onnx.export(
            model,
            torch.zeros(1, *shape),
            str(tmp),
            input_names=["planes"],
            output_names=["logits", "value"],
            dynamic_axes={n: {0: "batch"} for n in ("planes", "logits", "value")},
            opset_version=17,
            dynamo=False,
        )
        graph = onnx.load(str(tmp))
        onnx.helper.set_model_props(graph, {"chessalpha": "ca-pv-v1-" + variant})
        onnx.checker.check_model(graph)
        onnx.save(graph, str(tmp))
        error = 0.0
        with Runtime(policies={variant: tmp}) as runtime, runtime.game(variant) as game:
            for _ in range(6):
                data = game.policy()
                x = torch.tensor(data["planes"]).view(1, *shape)
                logits, v = model(x)
                if not torch.isfinite(logits).all() or not torch.isfinite(v).all():
                    raise ValueError("non-finite policy/value output")
                prob = (
                    logits[0]
                    .masked_fill(~torch.tensor(data["mask"], dtype=torch.bool), -torch.inf)
                    .softmax(0)
                )
                error = max(
                    error,
                    abs(v.item() - data["value"]),
                    *(abs(prob[i].item() - data["priors"][m]) for m, i in data["actions"].items()),
                )
                game.play(next(iter(data["actions"])))
        if error > 1e-4:
            raise ValueError(f"deployment error {error}")
        return {"policy_id": data["policy_id"], "max_error": error}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=SHAPES)
    parser.add_argument("output", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", type=Path)
    group.add_argument("--init-seed", type=int, help="explicit random baseline for tests only")
    for key in settings.MODEL_KEYS:
        parser.add_argument(
            "--" + key.replace("_", "-"), type=int, help=settings.FIELDS[key]["label"]
        )
    args = parser.parse_args()
    torch.set_num_threads(2)
    shape = {k: vars(args)[k] for k in settings.MODEL_KEYS if vars(args)[k] is not None}
    if args.init_seed is not None:
        torch.manual_seed(args.init_seed)
        model = PolicyValue(args.variant, **shape)
    else:
        if shape:
            parser.error("checkpoint architecture is inferred from the weights")
        if args.checkpoint.resolve() == args.output.resolve():
            parser.error("output would overwrite checkpoint")
        model = load_weights(args.variant, args.checkpoint)
    print(json.dumps(export(model, args.output)))


if __name__ == "__main__":
    main()
