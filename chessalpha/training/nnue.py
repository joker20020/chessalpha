"""PyTorch NNUE with native sparse inputs and checked CA-NNUE v1/v2 export."""

import hashlib
import math
import random
import struct
import time
import zlib
from pathlib import Path

import torch
from torch import nn

from ..bindings import Runtime
from . import optimizer as controls
from . import settings
from .data import atomic_output, shard_info

FEATURES = {"chess": 12288, "xiangqi": 11340}
SCALE = {"chess": 400, "xiangqi": 600}
SPECIAL = {
    "chess": [
        ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", ["e1c1", "e8g8"]),
        ("1r5k/P7/8/8/8/8/8/4K3 w - - 0 1", ["a7b8q"]),
        ("startpos", ["e2e4", "a7a6", "e4e5", "d7d5", "e5d6"]),
    ],
    "xiangqi": [
        ("4k4/9/9/9/4p4/9/9/9/9/4K4 w - - 0 1", ["e0d0", "e9f9"]),
        ("startpos", ["b2b9"]),
    ],
}


class NNUE(nn.Module):
    def __init__(self, variant, **architecture):
        super().__init__()
        self.variant = variant
        if architecture.keys() - set(settings.NNUE_KEYS):
            raise ValueError("unknown NNUE architecture parameter")
        self.architecture = settings.nnue_architecture(settings.normalize("nnue", architecture))
        width = self.architecture["nnue_width"]
        hidden = self.architecture["nnue_hidden"]
        second = self.architecture["nnue_hidden2"]
        self.embedding = nn.Embedding(FEATURES[variant], width)
        nn.init.normal_(self.embedding.weight, std=0.02)
        self.bias = nn.Parameter(torch.full((width,), 0.15))
        self.hidden = nn.Linear(2 * width, hidden)
        self.hidden2 = nn.Linear(hidden, second) if second else None
        self.output = nn.Linear(second or hidden, 1)

    def forward(self, indices):
        active = (indices >= 0).unsqueeze(-1)
        sums = (self.embedding(indices.clamp_min(0)) * active).sum(dim=2) + self.bias
        x = self.hidden(sums.clamp(0, 1).flatten(1)).clamp(0, 1)
        if self.hidden2 is not None:
            x = self.hidden2(x).clamp(0, 1)
        return self.output(x).squeeze(1) * SCALE[self.variant]


@torch.no_grad()
def verify(model, path, plies=64):
    variant = model.variant
    rng = random.Random(42)
    positions = []
    with Runtime(models={variant: path}) as runtime:
        for start, line in [*SPECIAL[variant], ("startpos", None)]:
            with runtime.game(variant, start=start) as game:
                positions.append(game.evaluate())
                count = 0
                for i in range(plies if line is None else len(line)):
                    legal = game.snapshot()["legal_moves"]
                    if not legal:
                        break
                    game.play(rng.choice(legal) if line is None else line[i])
                    count += 1
                    positions.append(game.evaluate())
                for _ in range(count):
                    game.undo()
                    positions.append(game.evaluate())
    inputs = torch.tensor([p["indices"] for p in positions], device=model.bias.device)
    reference = model(inputs).cpu().tolist()
    if not all(math.isfinite(x) for x in reference):
        raise ValueError("non-finite PyTorch prediction")
    diff = max(abs(p[k] - x) for p, x in zip(positions, reference) for k in ("full", "score"))
    incremental = max(abs(p["score"] - p["full"]) for p in positions)
    accum = max(p["acc_error"] for p in positions)
    if max(diff, incremental) > 0.1 or accum > 0.001:
        raise ValueError(f"NNUE mismatch {diff=}, {incremental=}, {accum=}")
    return {
        "model_id": positions[0]["model_id"],
        "positions": len(positions),
        "max_error": diff,
        "incremental_error": incremental,
        "accumulator_error": accum,
    }


@torch.no_grad()
def export(model, path):
    variant = model.variant
    scale = SCALE[variant]
    tensors = (
        model.embedding.weight,
        model.bias,
        model.hidden.weight,
        model.hidden.bias,
        *((model.hidden2.weight, model.hidden2.bias) if model.hidden2 is not None else ()),
        model.output.weight * scale,
        model.output.bias * scale,
    )
    payload = b"".join(t.cpu().numpy().astype("<f4", copy=False).tobytes() for t in tensors)
    legacy = model.architecture == settings.nnue_architecture({})
    header = struct.pack(
        "<11I",
        1 if legacy else 2,
        0x01020304,
        1 if variant == "chess" else 2,
        1,
        FEATURES[variant],
        model.embedding.embedding_dim,
        model.hidden.out_features,
        1,
        1,
        100,
        len(payload),
    )
    if not legacy:
        header += struct.pack("<I", model.architecture["nnue_hidden2"])
    checksum = zlib.crc32(payload, zlib.crc32(header))
    with atomic_output(path) as tmp:
        tmp.write_bytes(b"CA-NNUE\0" + header + struct.pack("<I", checksum) + payload)
        return verify(model, tmp)


def read_checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["schema"] != 1 or state["encoding"] != 1:
        raise ValueError("incompatible checkpoint")
    state["config"].setdefault("architecture", settings.nnue_architecture({}))
    return state


def export_checkpoint(checkpoint, output):
    if Path(checkpoint).resolve() == Path(output).resolve():
        raise ValueError("weights would overwrite checkpoint")
    state = read_checkpoint(checkpoint)
    model = NNUE(state["config"]["variant"], **state["config"]["architecture"])
    model.load_state_dict(state["model"])
    return export(model, output)


def train(
    shard,
    variant,
    checkpoint,
    *,
    epochs=10,
    batch=256,
    device="auto",
    lr=0.003,
    seed=42,
    beta=0.7,
    resume=False,
    architecture=None,
    save_every=0,
    save_epochs=1,
    keep_checkpoints=1,
    history_root=None,
    warmup_steps=0,
    weight_decay=0.01,
    grad_clip=0.0,
    adam_beta1=0.9,
    adam_beta2=0.999,
    adam_eps=1e-8,
    threads=2,
    progress=None,
    batch_progress=None,
    stop=lambda: False,
):
    if (
        epochs < 1
        or batch < 1
        or not 0 <= seed <= 0xFFFFFFFF
        or save_every < 0
        or save_epochs < 0
        or threads < 1
        or not 0 <= beta <= 1
        or not math.isfinite(lr)
        or lr <= 0
        or Path(shard).resolve() == Path(checkpoint).resolve()
    ):
        raise ValueError("invalid training configuration")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"device unavailable: {device}")
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    with Path(shard).open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    config = {
        **controls.options(warmup_steps, weight_decay, grad_clip, adam_beta1, adam_beta2, adam_eps),
        "variant": variant,
        "sha256": digest,
        "batch": batch,
        "seed": seed,
        "beta": beta,
        "lr": lr,
    }
    if resume:
        state = read_checkpoint(checkpoint)
        saved = state["config"]["architecture"]
        if architecture is not None and any(saved.get(k) != v for k, v in architecture.items()):
            raise ValueError("NNUE architecture differs from checkpoint")
        architecture = saved
    model = NNUE(variant, **(architecture or {})).to(device)
    config["architecture"] = model.architecture
    optimizer = controls.adam(model, config)
    completed = steps = seen = 0
    total = 0.0
    cursor = None
    metrics = {}
    if resume:
        if not controls.compatible(
            state["config"], config, controls.options(0, 0.01, 0.0, 0.9, 0.999, 1e-8)
        ):
            raise ValueError("checkpoint dataset or training parameters changed")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        if device == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"])
        completed, steps, cursor = state["epoch"], state["steps"], state["cursor"]
        total, seen, metrics = state["total"], state["seen"], state["metrics"]
        del state
        if completed > epochs:
            raise ValueError("target epoch precedes checkpoint")

    writer = controls.Checkpoints(
        checkpoint, keep_checkpoints, steps if resume else None, history_root
    )

    def save(position):
        writer.save(
            {
                "schema": 1,
                "encoding": 1,
                "config": config,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": completed,
                "steps": steps,
                "cursor": position,
                "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None,
                "total": total,
                "seen": seen,
                "metrics": metrics,
            }
        )

    indices = torch.empty((batch, 2, 32), dtype=torch.int32, pin_memory=device == "cuda")
    targets = torch.empty(batch, dtype=torch.float32, pin_memory=device == "cuda")

    def loss(n):
        pred = model(indices[:n].to(device))
        return (torch.tanh(pred / SCALE[variant]) - targets[:n].to(device)).square().mean()

    # Keep the public epoch callback and checkpoint metrics independent of UI polling.
    last_report = 0.0

    def report(phase, *, force=False):
        nonlocal last_report
        if batch_progress is None:
            return
        now = time.monotonic()
        if not force and now - last_report < 0.5:
            return
        last_report = now
        batch_progress(
            **source_info,
            phase=phase, device=device, epoch=completed + 1, epochs=epochs,
            seen=seen, train_rows=rows["train"], valid_seen=valid, valid_rows=rows["valid"],
            steps=steps, update_target=epochs * ((rows["train"] + batch - 1) // batch),
            lr=optimizer.param_groups[0]["lr"], loss=total / seen if seen else metrics.get("train_loss"),
        )

    with Runtime() as runtime:
        with runtime.dataset(shard, variant) as initial:
            shard_id = initial.cursor()["id"]
        if batch_progress is not None:
            source_info, rows = shard_info(shard)
        while completed < epochs:
            valid = 0
            report("train", force=True)
            epoch_seed = (seed + completed) & 0xFFFFFFFF
            with runtime.dataset(shard, variant, beta=beta, seed=epoch_seed, cursor=cursor) as data:
                if data.cursor()["id"] != shard_id:
                    raise ValueError("training shard changed during training")
                model.train()
                while n := data.read_into(indices, targets):
                    controls.learning_rate(optimizer, config, steps)
                    optimizer.zero_grad(set_to_none=True)
                    error = loss(n)
                    value = error.item()
                    if not math.isfinite(value):
                        raise ValueError("non-finite loss")
                    error.backward()
                    if grad_clip:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()
                    steps += 1
                    seen += n
                    total += n * value
                    halt = stop()
                    if batch_progress is not None:
                        report("train", force=halt or steps == 1 or seen == rows["train"])
                    if halt:
                        save(data.cursor())
                        raise InterruptedError
                    if save_every and steps % save_every == 0:
                        save(data.cursor())
                train_cursor = data.cursor()
            if not seen:
                raise ValueError("empty training split")
            model.eval()
            valid_total = 0.0
            if batch_progress is not None and rows["valid"]:
                report("validate", force=True)
            with runtime.dataset(shard, variant, split="valid", beta=beta) as data, torch.no_grad():
                if data.cursor()["id"] != shard_id:
                    raise ValueError("validation shard changed during training")
                while n := data.read_into(indices, targets):
                    if stop():
                        report("validate", force=True)
                        save(train_cursor)
                        raise InterruptedError
                    valid_total += n * loss(n).item()
                    valid += n
                    if batch_progress is not None:
                        report("validate", force=valid == rows["valid"])
            if not math.isfinite(valid_total):
                raise ValueError("non-finite validation loss")
            completed += 1
            metrics = {
                "device": device,
                "epoch": completed,
                "steps": steps,
                "train_rows": seen,
                "lr": optimizer.param_groups[0]["lr"],
                "valid_rows": valid,
                "train_loss": total / seen,
                "valid_loss": valid_total / valid if valid else None,
            }
            cursor = None
            seen = 0
            total = 0.0
            if completed == epochs or (save_epochs and completed % save_epochs == 0):
                save(None)
            if progress:
                progress(metrics)
    return model, metrics
