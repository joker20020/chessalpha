"""Shared optimizer controls and bounded history for full training states."""

import math
import os
import re
import shutil
from pathlib import Path

import torch

from ..devices import gpu_ids
from .data import atomic_output


def placement(device, first, count):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        return torch.device("cpu"), []
    if device != "cuda" or not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    devices = gpu_ids(first, count, torch.cuda.device_count())
    return torch.device("cuda", devices[0]), devices


def parallel(model, devices):
    # Gather predictions before applying the global label masks. Only the
    # unwrapped master owns the optimizer, EMA, checkpoints and export.
    return torch.nn.DataParallel(model, device_ids=devices) if len(devices) > 1 else model


def options(warmup_steps, weight_decay, grad_clip, adam_beta1, adam_beta2, adam_eps):
    if not (
        warmup_steps >= 0
        and 0 <= weight_decay < math.inf
        and 0 <= grad_clip < math.inf
        and 0 <= adam_beta1 < 1
        and 0 <= adam_beta2 < 1
        and 0 < adam_eps < math.inf
    ):
        raise ValueError("invalid optimizer parameters")
    return {
        "warmup_steps": warmup_steps,
        "weight_decay": weight_decay,
        "grad_clip": grad_clip,
        "adam_beta1": adam_beta1,
        "adam_beta2": adam_beta2,
        "adam_eps": adam_eps,
    }


def adam(model, config):
    return torch.optim.AdamW(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"],
        betas=(config["adam_beta1"], config["adam_beta2"]),
        eps=config["adam_eps"],
    )


def learning_rate(optim, config, steps):
    group = optim.param_groups[0]
    warmup = config["warmup_steps"]
    if steps < warmup:
        group["lr"] = config["lr"] * (steps + 1) / warmup
    if not math.isfinite(group["lr"]):
        raise ValueError("invalid learning rate")
    return group["lr"]


def compatible(saved, current, defaults):
    # Old checkpoints predate configurable AdamW and FIFO windows.
    return {**defaults, **saved} == current


class Checkpoints:
    """The newest file remains directly loadable. Archive only distinct steps."""

    def __init__(self, path, keep, last_step=None, job=None):
        self.path = Path(path)
        if keep < 1:
            raise ValueError("keep_checkpoints must be positive")
        self.keep = keep
        self.step = last_step
        self.history = []
        folders = [self.path.parent]
        if job is not None:
            if self.path.parent.parent != job or not self.path.parent.name.isdecimal():
                raise ValueError("invalid checkpoint owner")
            folders = sorted(
                (
                    p
                    for p in job.iterdir()
                    if p.is_dir()
                    and not p.is_symlink()
                    and p.name.isdecimal()
                    and int(p.name) <= int(self.path.parent.name)
                ),
                key=lambda p: int(p.name),
            )
        for folder in folders:
            latest = folder / self.path.name
            pattern = re.escape(latest.name) + r"\.step-\d{12}"
            self.history.extend(
                sorted(p for p in folder.glob("*.step-*") if re.fullmatch(pattern, p.name))
            )
            if latest != self.path and latest.is_file():
                self.history.append(latest)

    def save(self, state):
        step = state["steps"]
        with atomic_output(self.path) as tmp:
            torch.save(state, tmp)
            if self.keep > 1 and self.step is not None and self.step != step and self.path.exists():
                archive = self.path.with_name(f"{self.path.name}.step-{self.step:012d}")
                if not archive.exists():
                    try:
                        os.link(self.path, archive)
                    except OSError:
                        with atomic_output(archive) as copy:
                            shutil.copyfile(self.path, copy)
                    self.history.append(archive)
        self.step = step
        while len(self.history) >= self.keep:
            self.history.pop(0).unlink(missing_ok=True)
