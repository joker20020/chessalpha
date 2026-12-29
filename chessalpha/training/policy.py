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
PLY_SCALE = 128.0


def conv(inputs, outputs, kernel):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel, padding=kernel // 2, bias=False), nn.BatchNorm2d(outputs)
    )


class MoveAttention(nn.Module):
    """One query per source square and one key per destination square."""

    def __init__(self, width, channels, squares, chess):
        super().__init__()
        self.qk = nn.Conv2d(width, 2 * channels, 1)
        self.scale = channels ** -0.5
        self.promotions = nn.Linear(channels * squares, 88) if chess else None

    def forward(self, x):
        q, k = self.qk(x).flatten(2).chunk(2, dim=1)
        logits = (q.transpose(1, 2) @ k * self.scale).flatten(1)
        if self.promotions is not None:
            logits = torch.cat((logits, self.promotions(q.flatten(1))), dim=1)
        return logits


class Residual(nn.Module):
    def __init__(self, width=64, se_ratio=0):
        super().__init__()
        self.layers = nn.Sequential(conv(width, width, 3), nn.ReLU(), conv(width, width, 3))

        self.se = None
        if se_ratio:
            mid = max(1, width // se_ratio)
            self.se = nn.Sequential(
                nn.AdaptiveAvgPool2d(1), nn.Conv2d(width, mid, 1),
                nn.ReLU(), nn.Conv2d(mid, width, 1), nn.Sigmoid(),
            )

    def forward(self, x):
        y = self.layers(x)
        if self.se is not None:
            y = y * self.se(y)
        return torch.relu(x + y)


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
        ratio = self.architecture.get("se_ratio", 0)
        if ratio:
            self.register_buffer("se_ratio", torch.tensor(ratio))
        self.wdl = bool(self.architecture.get("wdl"))
        self.body = nn.Sequential(
            conv(channels, width, 3), nn.ReLU(), *(Residual(width, ratio) for _ in range(blocks))
        )
        if self.architecture.get("compact_policy"):
            self.policy = MoveAttention(width, pi, h * w, variant == "chess")
        else:
            self.policy = nn.Sequential(
                conv(width, pi, 1), nn.ReLU(), nn.Flatten(), nn.Linear(pi * h * w, actions)
            )
        self.value = nn.Sequential(
            conv(width, v, 1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(v * h * w, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 3 if self.wdl else 1),
            nn.Identity() if self.wdl else nn.Tanh(),
        )
        self.remaining = None
        if self.architecture.get("moves_left"):
            self.remaining = nn.Sequential(
                nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(width, 1), nn.Softplus()
            )

    def forward(self, x):
        shared = self.body(x)
        outputs = self.policy(shared), self.value(shared)
        return outputs if self.remaining is None else (*outputs, self.remaining(shared))


class Deployment(nn.Module):
    """Keep the scalar value contract and expose optional draw and remaining plies."""

    def __init__(self, model, *, include_moves_left=True):
        super().__init__()
        self.model = model
        self.wdl = getattr(model, "wdl", False)
        self.moves_left = include_moves_left and getattr(model, "remaining", None) is not None

    def forward(self, x):
        outputs = self.model(x)
        logits, value = outputs[:2]
        result = (logits, value)
        if self.wdl:
            w, d, l = value.softmax(1).split(1, dim=1)
            result = (logits, w - l, d)
        if self.moves_left:
            result += (outputs[2] * PLY_SCALE,)
        return result


def load_weights(variant, path):
    """Recover the residual network from raw weights or a complete training checkpoint."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    try:
        weights = state.get("ema") or state.get("model", state)
        net = PolicyValue(
            variant,
            model_channels=weights["body.0.0.weight"].size(0),
            model_blocks=sum(
                k.startswith("body.") and k.endswith(".layers.0.0.weight") for k in weights
            ),
            policy_channels=(
                weights["policy.qk.weight"].size(0) // 2
                if "policy.qk.weight" in weights else weights["policy.0.0.weight"].size(0)
            ),
            compact_policy="policy.qk.weight" in weights,
            wdl=weights["value.5.weight"].size(0) == 3,
            moves_left="remaining.2.weight" in weights,
            se_ratio=int(weights.get("se_ratio", 0)),
            value_channels=weights["value.0.0.weight"].size(0),
            value_hidden=weights["value.3.weight"].size(0),
        )
        net.load_state_dict(weights)
    except (KeyError, AttributeError, IndexError, RuntimeError) as exc:
        raise ValueError("策略权重与棋种或网络结构不匹配") from exc
    return net


def loss(
    outputs, mask, policy, value, value_valid, *,
    policy_weight=1.0, value_weight=1.0, extra=None, q_ratio=0.0, moves_weight=0.0, tree_weight=0.25,
):
    logits, pred = outputs[:2]
    mask = mask.bool()
    internal = extra[:, 2] < 0 if extra is not None else torch.zeros_like(policy[:, 0], dtype=torch.bool)
    if (
        not mask.any(dim=1).all()
        or (policy[~mask] != 0).any()
        or (policy < 0).any()
        or not torch.allclose(policy.sum(1), (~internal).to(policy.dtype))
    ):
        raise ValueError("invalid policy targets")
    log_prob = logits.masked_fill(~mask, -torch.inf).log_softmax(dim=1).masked_fill(~mask, 0)
    valid = value_valid.bool().flatten()
    z = value.flatten().masked_fill(~valid, 0)
    if extra is None:
        q, draw, remaining = torch.full_like(z, 2), torch.full_like(z, -1), torch.zeros_like(z)
    else:
        q, draw, remaining = extra.unbind(1)
    # Old replays have no Q. Truncated self-play may still supply a search target.
    has_q = (q.abs() <= 1) & (internal | (q_ratio > 0))
    alpha = torch.where(has_q, torch.where(valid, float(q_ratio), 1.0), 0.0)
    q = q.clamp(-1, 1)
    if pred.ndim == 2 and pred.size(-1) == 3:
        log_wdl = pred.log_softmax(1)
        outcome = -log_wdl.gather(1, (1 - z).long()[:, None]).flatten()
        wdl = torch.stack(((1 - draw + q) / 2, draw, (1 - draw - q) / 2), 1).clamp_min(0)
        search = -(wdl * log_wdl).sum(1)
        # A scalar search cannot distinguish 50/50 wins and losses from a draw.
        w, _, l = log_wdl.exp().unbind(1)
        search = torch.where(draw >= 0, search, (w - l - q).square())
        error = (1 - alpha) * outcome + alpha * search
    else:
        error = (pred.flatten() - torch.lerp(z, q, alpha)).square()

    def masked_mean(values, mask):
        return (values * mask).sum() / mask.sum().clamp_min(1)

    total = -policy_weight * masked_mean((policy * log_prob).sum(1), ~internal)
    total = total + value_weight * (masked_mean(error, (valid | has_q) & ~internal)
                                    + tree_weight * masked_mean(error, internal & has_q))
    if len(outputs) == 3 and moves_weight:
        distance = nn.functional.smooth_l1_loss(outputs[2].flatten(), remaining / PLY_SCALE, reduction="none")
        total = total + moves_weight * masked_mean(distance, valid & (remaining > 0))
    return total


@torch.no_grad()
def export(model, path, *, include_moves_left=True):
    variant = model.variant
    shape = SHAPES[variant][:3]
    model = Deployment(model.cpu().eval(), include_moves_left=include_moves_left).eval()
    names = ["logits", "value"] + (["draw"] if model.wdl else [])
    if model.moves_left:
        names.append("moves_left")
    with atomic_output(path) as tmp:
        torch.onnx.export(
            model,
            torch.zeros(1, *shape),
            str(tmp),
            input_names=["planes"],
            output_names=names,
            dynamic_axes={n: {0: "batch"} for n in ("planes", *names)},
            opset_version=17,
            dynamo=False,
        )
        graph = onnx.load(str(tmp))
        metadata = {"chessalpha": "ca-pv-v1-" + variant}
        if model.wdl:
            metadata["chessalpha.value"] = "wdl"
        if model.moves_left:
            metadata["chessalpha.moves_left"] = "plies"
        onnx.helper.set_model_props(graph, metadata)
        onnx.checker.check_model(graph)
        onnx.save(graph, str(tmp))
        error = 0.0
        with Runtime(policies={variant: tmp}) as runtime, runtime.game(variant) as game:
            for _ in range(6):
                data = game.policy()
                x = torch.tensor(data["planes"]).view(1, *shape)
                logits, v, *extra = model(x)
                for name, pred in zip(names[2:], extra, strict=True):
                    if name not in data or not torch.isfinite(pred).all():
                        raise ValueError(f"missing or invalid {name} prediction, check the native library")
                    scale = PLY_SCALE if name == "moves_left" else 1
                    error = max(error, abs(pred.item() - data[name]) / scale)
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
        return {"policy_id": data["policy_id"], "max_error": error, "outputs": names}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=SHAPES)
    parser.add_argument("output", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", type=Path)
    group.add_argument("--init-seed", type=int, help="explicit random baseline for tests only")
    for key in settings.MODEL_KEYS:
        field = settings.FIELDS[key]
        spec = {"type": int} if "min" in field else {"action": argparse.BooleanOptionalAction}
        parser.add_argument("--" + key.replace("_", "-"), help=field["label"], **spec)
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
