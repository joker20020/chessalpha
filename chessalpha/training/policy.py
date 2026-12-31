"""Trainable residual policy/value baseline and checked dynamic ONNX export."""

import argparse
import json
import math
from pathlib import Path

import onnx
import torch
from torch import nn

from ..bindings import Runtime
from . import settings
from .data import atomic_output

SHAPES = {"chess": (60, 8, 8, 4184), "xiangqi": (66, 10, 9, 8100),
          "go": (6, 19, 19, 362), "gomoku": (6, 15, 15, 225)}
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


class PointHead(nn.Module):
    """One prediction per intersection; pass has a separate pooled prediction."""

    def __init__(self, width, channels, outputs, go):
        super().__init__()
        self.features = nn.Sequential(conv(width, channels, 1), nn.ReLU())
        self.points = nn.Conv2d(channels, outputs, 1)
        self.passing = nn.Linear(channels, outputs) if go else None
        self.outputs = outputs

    def forward(self, x):
        h = self.features(x)
        logits = self.points(h).flatten(2).transpose(1, 2)
        if self.passing is not None:
            logits = torch.cat((logits, self.passing(h.mean((2, 3)))[:, None, :]), dim=1)
        return logits.squeeze(-1) if self.outputs == 1 else logits


class MoveOutcomes(nn.Module):
    """Independent action logits for win, draw and loss from spatial features."""

    def __init__(self, width, channels, squares, chess):
        super().__init__()
        self.features = nn.Sequential(conv(width, width, 1), nn.ReLU())
        self.classes = nn.ModuleList(MoveAttention(width, channels, squares, chess) for _ in range(3))

    def forward(self, shared):
        h = self.features(shared)
        return torch.stack([head(h) for head in self.classes], dim=-1)


class ActionWDL(nn.Module):
    """Calibrate action outcomes using frozen state and policy logits.

    Loss is the reference class for the two action-dependent log odds.
    """
    def __init__(self):
        super().__init__()
        self.adjustment = nn.Parameter(torch.zeros(5))

    def forward(self, logits, state_logits=None):
        params = self.adjustment
        z = logits.detach()
        gap = (z - z.amax(1, keepdim=True)).unsqueeze(-1)
        odds = gap * params[1:3] + params[3:5]
        out = torch.cat((odds, torch.zeros_like(gap)), dim=2)
        if state_logits is not None:
            out = out + (1 + params[0]) * state_logits.detach().unsqueeze(1)
        return out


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


class RegretHeads(nn.Module):
    """Independent spatial heads for the regret magnitude and relative rank."""

    def __init__(self, width, squares, hidden):
        super().__init__()

        def head():
            return nn.Sequential(
                conv(width, 1, 1), nn.ReLU(), nn.Flatten(),
                nn.Linear(squares, hidden), nn.ReLU(), nn.Linear(hidden, 1),
            )

        self.value = head()
        self.rank = head()
        self.register_buffer("updates", torch.zeros((), dtype=torch.long))

    def forward(self, x):
        return torch.cat((4 * self.value(x).sigmoid(), self.rank(x)), dim=1)


def rgsc_loss(prediction, targets):
    """MSE and Eq. 7 with the authors' stratified, weighted ranking targets."""
    valid = targets >= 0
    g, rank = prediction[valid].float().unbind(1)
    if not g.numel():
        zero = g.sum() + rank.sum()
        return zero, zero
    regret = targets[valid].float()
    mse = (g - regret).square().mean()
    # Interleave sorted examples across at most 32 groups. Keep at least
    # two examples per group for small or partially truncated batches.
    groups = min(32, max(1, regret.numel() // 2))
    ordered, indices = regret.sort(descending=True)
    padding = (-ordered.numel()) % groups
    scores = nn.functional.pad(rank[indices], (0, padding), value=-torch.inf).view(-1, groups)
    grouped = nn.functional.pad(ordered, (0, padding), value=torch.inf).view(-1, groups)
    low = grouped.amin(0)
    grouped = torch.where(torch.isfinite(grouped), grouped, low)
    weight = ((grouped - low) / (grouped[0] - low + 1e-8)).square()
    ranking = -torch.logsumexp(scores.log_softmax(0) + weight * grouped, dim=0).mean()
    return mse, ranking


class PolicyValue(nn.Module):
    def __init__(self, variant, *, rcas_heads=False, action_wdl=False, full_heads=False,
                 rgsc_heads=False, **architecture):
        super().__init__()
        self.variant = variant
        if architecture.keys() - set(settings.MODEL_KEYS):
            raise ValueError("未知网络结构参数")
        if full_heads:
            architecture.update(wdl=True, moves_left=True)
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
        placement = variant in ("go", "gomoku")
        if placement:
            self.policy = PointHead(width, pi, 1, variant == "go")
            self.architecture["compact_policy"] = True
        elif self.architecture.get("compact_policy"):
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
        self.rcas = None
        self.remaining = None
        self.outcomes = None
        if full_heads:
            self.architecture["full_heads"] = True
            self.outcomes = (PointHead(width, pi, 3, variant == "go") if placement else
                             MoveOutcomes(width, pi, h * w, variant == "chess"))
            self.remaining = nn.Sequential(
                nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(width, max(hidden, 2)),
                nn.ReLU(), nn.Linear(max(hidden, 2), 1), nn.Softplus(),
            )
        elif self.architecture.get("moves_left"):
            self.remaining = nn.Sequential(
                nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(width, 1), nn.Softplus()
            )

        if rcas_heads:
            if variant != "xiangqi":
                raise ValueError("当前 RCAS 预测头只支持中国象棋")
            self.architecture["rcas_heads"] = True
            self.rcas = nn.Conv2d(width, 20, 1)
            with torch.no_grad():
                # A proposal sums its two endpoints. Start at 10% risk and
                # zero expected gain, even on a large pretrained backbone.
                self.rcas.weight[:4].zero_()
                self.rcas.bias[:2].fill_(-math.log(9) / 2)
                self.rcas.bias[2:].zero_()
                self.rcas.weight[4:].normal_(std=.02)
            # A model trained only on game records can order replies but has
            # never seen paired search targets for its risk and gain channels.
            self.register_buffer("rcas_updates", torch.zeros((), dtype=torch.long))
            self.register_buffer("rcas_reviewed", torch.zeros((), dtype=torch.long))
        self.action_wdl = ActionWDL() if action_wdl else None
        if action_wdl:
            self.architecture["action_wdl"] = True
        self.rgsc = RegretHeads(width, h * w, hidden) if rgsc_heads else None
        if rgsc_heads:
            self.architecture["rgsc_heads"] = True

    def enable_action_wdl(self):
        if self.action_wdl is None:
            self.architecture["action_wdl"] = True
            self.action_wdl = ActionWDL()
            self.action_wdl.to(next(self.parameters()))

    def forward(self, x):
        shared = self.body(x)
        outputs = self.policy(shared), self.value(shared)
        if self.remaining is not None:
            outputs += (self.remaining(shared),)
        if self.outcomes is not None or self.action_wdl is not None:
            # Old paired checkpoints may carry a five-parameter calibration prior.
            outcomes = self.outcomes(shared) if self.outcomes is not None else 0
            if self.action_wdl is not None:
                outcomes = outcomes + self.action_wdl(outputs[0], outputs[1] if self.wdl else None)
            outputs += (outcomes,)
        if self.rcas is not None:
            outputs += (self.rcas(shared).flatten(2),)
        if self.rgsc is not None:
            outputs += (self.rgsc(shared.detach()),)
        return outputs


class Deployment(nn.Module):
    """Keep the scalar value contract and expose optional draw and remaining plies."""

    def __init__(self, model, *, include_moves_left=True):
        super().__init__()
        self.model = model
        self.wdl = getattr(model, "wdl", False)
        self.rcas = getattr(model, "rcas", None) is not None
        self.rgsc = getattr(model, "rgsc", None) is not None
        self.moves_left = include_moves_left and getattr(model, "remaining", None) is not None
        self.action_wdl = getattr(model, "action_wdl", None) is not None or getattr(model, "outcomes", None) is not None

    def forward(self, x):
        outputs = self.model(x)
        if self.rgsc:
            outputs, regret = outputs[:-1], outputs[-1]
        logits, value = outputs[:2]
        result = (logits, value)
        if self.wdl:
            w, d, l = value.softmax(1).split(1, dim=1)
            result = (logits, w - l, d)
        if self.moves_left:
            result += (outputs[2] * PLY_SCALE,)
        if self.rcas:
            strength = torch.minimum(self.model.rcas_updates.float() / 100,
                                     self.model.rcas_reviewed.float() / 4096).clamp(0, 1)
            result += (torch.cat((outputs[-1].flatten(1), strength.expand_as(result[1])), 1),)
        if self.action_wdl:
            result += (outputs[-2 if self.rcas else -1].softmax(-1),)
        if self.rgsc:
            result += (regret,)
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
                if "policy.qk.weight" in weights else
                weights["policy.features.0.0.weight"].size(0) if "policy.points.weight" in weights else
                weights["policy.0.0.weight"].size(0)
            ),
            compact_policy="policy.qk.weight" in weights,
            wdl=weights["value.5.weight"].size(0) == 3,
            moves_left="remaining.2.weight" in weights,
            rcas_heads="rcas.weight" in weights,
            rgsc_heads="rgsc.updates" in weights,
            action_wdl="action_wdl.adjustment" in weights,
            full_heads="outcomes.features.0.0.weight" in weights,
            se_ratio=int(weights.get("se_ratio", 0)),
            value_channels=weights["value.0.0.weight"].size(0),
            value_hidden=weights["value.3.weight"].size(0),
        )
        net.load_state_dict(weights)
    except (KeyError, AttributeError, IndexError, RuntimeError) as exc:
        raise ValueError("策略权重与棋种或网络结构不匹配") from exc
    return net


def rcas_loss(encoded, logits, targets, replies):
    """Conditional reply CE, reviewed risk, signed gain, and pairwise ranking.

    All move IDs use the root player's orientation, including the reply.
    No observation of the deep action is different from observing zero gain.
    """
    a, b, reply, gain, probability, refuted = targets.unbind(1)
    proposal, preferred = a.long().clamp_min(0), b.long().clamp_min(0)
    factors = encoded.reshape(-1, 10, 2, 90)

    def at(endpoint, ids):
        return factors[:, :, endpoint].gather(2, ids[:, None, None].expand(-1, 10, 1)).squeeze(2)

    action = at(0, proposal // 90) + at(1, proposal % 90)
    # The four-dimensional proposal query scores both endpoints of a reply.
    query = action[:, 2:6, None, None]
    scores = (query * factors[:, 6:]).sum(1)
    logits_reply = (scores[:, 0, :, None] + scores[:, 1, None, :]).flatten(1) * .5
    valid = reply >= 0
    # Avoid an all -infinity softmax for rows without a legal response.
    logits_reply = logits_reply.masked_fill(~replies.bool() & valid[:, None], -torch.inf)
    response = nn.functional.cross_entropy(logits_reply, reply.long(), ignore_index=-1, reduction="none")
    response_weight = valid.float() * (1 + refuted)
    reply_loss = (response * response_weight).sum() / response_weight.sum().clamp_min(1)

    # Clip propensity weights only for training. The diagnostic estimator uses
    # the original probabilities and separately reports its effective sample size.
    w = (probability > 0).float() / probability.clamp_min(.05)
    risk = nn.functional.binary_cross_entropy_with_logits(action[:, 0], refuted, reduction="none")
    benefit = nn.functional.smooth_l1_loss(2 * action[:, 1].tanh(), gain, reduction="none", beta=.2)
    proposed = logits.gather(1, proposal[:, None]).flatten()
    chosen = logits.gather(1, preferred[:, None]).flatten()
    ranking = nn.functional.softplus(proposed - chosen) * refuted * (gain > 0)
    return reply_loss + ((risk + benefit + ranking) * w).sum() / w.sum().clamp_min(1)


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
    if moves_weight and len(outputs) >= 3 and outputs[2].shape in ((len(logits),), (len(logits), 1)):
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
    if model.rcas:
        names.append("rcas")
    if model.action_wdl:
        names.append("action_wdl")
    if model.rgsc:
        names.append("rgsc")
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
        if model.rcas:
            metadata["chessalpha.rcas"] = "v1"
        if model.action_wdl:
            metadata["chessalpha.action_wdl"] = "wdl-v1"
        if model.rgsc:
            metadata["chessalpha.rgsc"] = "v1" if int(model.model.rgsc.updates) else "cold-v1"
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
                    if name == "action_wdl":
                        if data[name].keys() != data["actions"].keys():
                            raise ValueError("action WDL legal move mismatch")
                        for move, idx in data["actions"].items():
                            expected = torch.tensor(data[name][move])
                            error = max(error, (pred[0, idx] - expected).abs().max().item())
                        continue
                    scale = PLY_SCALE if name == "moves_left" else 1
                    expected = torch.tensor(data[name]).flatten()
                    error = max(error, (pred.flatten() - expected).abs().max().item() / scale)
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
