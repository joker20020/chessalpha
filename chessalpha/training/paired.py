"""Paired continuation estimates and policy targets for two legal alternatives."""

import math
import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

Action = TypeVar("Action")


@dataclass(frozen=True)
class Comparison:
    differences: tuple[float, ...]
    cost: int
    intervals: tuple[tuple[float, float], ...] = ()

    @property
    def gap(self):
        return math.fsum(self.differences) / len(self.differences)

    @property
    def gain_factor(self):
        """Cross-fitted gain factor. With missing results it estimates a lower bound."""
        d = self.differences
        bounds = self.intervals or tuple((x, x) for x in d)
        return math.fsum(x * (lo if x >= 0 else hi)
                         for i, x in enumerate(d) for j, (lo, hi) in enumerate(bounds)
                         if i != j) / (len(d)*(len(d)-1))


def compare(a: Action, b: Action, play: Callable[[Action, bool, int], tuple[float | None, int]],
            *, repeats: int, seed: int, allow_unknown=False) -> Comparison:
    """play(action, swapped, seed) returns original mover's score in [0,1] and cost.

    The caller restores the full root history for every branch. Swap controllers,
    never the sign of the score. Couple the two actions within a role assignment.
    When explicitly enabled, missing scores represent the whole interval [0,1].
    """
    if a == b or repeats < 2:
        raise ValueError("need distinct actions and at least two independent repeats")
    rng = random.Random(seed)
    differences, intervals, cost = [], [], 0
    for _ in range(repeats):
        lo = hi = 0.
        for swapped in (False, True):
            key = rng.getrandbits(64)
            for action, sign in ((a, 1), (b, -1)):
                score, work = play(action, swapped, key)
                if not isinstance(work, int) or work < 0:
                    raise ValueError("invalid continuation cost")
                if score is None and allow_unknown:
                    lo += min(0, sign)/2
                    hi += max(0, sign)/2
                elif score is None or not 0 <= score <= 1:
                    raise ValueError("incomplete continuation or invalid score")
                else:
                    lo += sign * score / 2
                    hi += sign * score / 2
                cost += work
        intervals.append((lo, hi))
        differences.append(max(lo, min(0., hi)))
    return Comparison(tuple(differences), cost, tuple(intervals))


def challenger(legal, incumbent, searched, rng, exploration):
    """Sample without consulting the record move, including off-policy actions."""
    if not 0 < exploration <= 1 or incumbent not in legal or searched not in legal:
        raise ValueError("invalid exploration or illegal proposal")
    others = [a for a in legal if a != incumbent]
    if others and rng.random() < exploration:
        return rng.choice(others)
    return searched


def target(prior, pairs, gaps, *, step=1.):
    """Move step * min(p_a,p_b) * mean(score_a - score_b) from b to a, once per row.

    prior is a detached legal distribution [batch, actions]. Masked actions must
    have zero mass. Returns ordinary soft labels for the existing policy loss.
    """
    import torch

    p = prior.detach()
    ids = torch.as_tensor(pairs, device=p.device)
    gap = torch.as_tensor(gaps, device=p.device, dtype=p.dtype).detach()
    if (not 0 < step <= 1 or p.ndim != 2 or not p.is_floating_point() or ids.shape != (len(p), 2)
            or ids.dtype not in (torch.int32, torch.int64) or gap.shape != (len(p),)
            or not torch.all((p >= 0) & (p <= 1)) or not torch.all(gap.abs() <= 1)
            or not torch.allclose(p.sum(1), p.new_ones(len(p)), atol=1e-6)
            or not torch.all((ids >= 0) & (ids < p.shape[1])) or (ids[:, 0] == ids[:, 1]).any()):
        raise ValueError("invalid policy, action pair or score difference")
    ids = ids.long()
    mass = p.gather(1, ids).amin(1)
    if (mass <= 0).any():
        raise ValueError("both candidates need positive prior mass")
    flow = step * mass * gap
    return p.scatter_add(1, ids, torch.stack((flow, -flow), dim=1))


def trajectory_target(prior, played, outcome, *, step=1.):
    """Integrate out a second independent draw from the frozen behaviour policy.

    The played move is sampled from prior. Outcome is +1/0/-1 from its mover's
    perspective. Never pass the result of a truncated game as a draw.
    """
    import torch

    p = prior.detach()
    x = torch.as_tensor(played, device=p.device)
    z = torch.as_tensor(outcome, dtype=p.dtype, device=p.device).detach()
    if (not 0 < step <= 1 or p.ndim != 2 or not p.is_floating_point()
            or x.shape != (len(p),) or z.shape != x.shape or x.dtype not in (torch.int32, torch.int64)
            or not torch.all((x >= 0) & (x < p.shape[1]))
            or not torch.all((p >= 0) & (p <= 1)) or not torch.all(z.abs() <= 1)
            or not torch.allclose(p.sum(1), p.new_ones(len(p)), atol=1.e-6)):
        raise ValueError("invalid behaviour distribution, played move or outcome")
    x = x.long().unsqueeze(1)
    px = p.gather(1, x)
    if (px <= 0).any():
        raise ValueError("played action has zero probability")
    flow = step * z[:, None] * p * torch.minimum(px, p)
    flow.scatter_(1, x, 0.)
    return (p-flow).scatter_add(1, x, flow.sum(1, keepdim=True))


def fit_outcomes(head, selected, state, outcomes):
    """Fit detached outcome calibration, with the raw maximum appended to selected."""
    import torch
    optimizer = torch.optim.LBFGS(head.parameters(), max_iter=32, line_search_fn="strong_wolfe")

    def outcome_loss():
        wdl = head(selected, state)[:, :outcomes.size(1)]
        return -(wdl.log_softmax(2)*outcomes).sum() / outcomes.sum().clamp_min(1)

    def closure():
        optimizer.zero_grad()
        loss = outcome_loss() + .005 * head.adjustment.square().sum()
        loss.backward()
        return loss

    initial_ce = outcome_loss().item()
    if outcomes.sum().item():
        optimizer.step(closure)
    final_ce = outcome_loss().item()
    return initial_ce, final_ce
