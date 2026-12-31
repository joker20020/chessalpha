"""Evaluate the conditional WDL on fresh roots without updating either network."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from chessalpha.training import corpus, validation
from .paired_native import branch, setup
from .visit_blocks.report import mean_ci


def evaluate(args, batch, original, candidate):
    import torch
    from chessalpha.training import policy

    torch.set_num_threads(2)
    old = policy.load_weights(args.variant, original/"weights.pt").eval()
    new = policy.load_weights(args.variant, candidate/"paired.pt").eval()
    x = torch.tensor([data[0] for _, data in batch]).reshape(len(batch), *policy.SHAPES[args.variant][:3])
    ids = torch.tensor([row["ids"] for row, _ in batch])
    mask = torch.tensor([data[1] for _, data in batch], dtype=torch.bool)
    with torch.no_grad():
        h = torch.cat([new.body(chunk) for chunk in x.split(32)])
        before = old.policy(h).masked_fill(~mask, -torch.inf).softmax(1)
        after = new.policy(h).masked_fill(~mask, -torch.inf).softmax(1)
        state = new.value(h) if new.wdl else None
        estimates = new.action_wdl(new.policy(h), state)[torch.arange(len(batch))[:, None], ids].softmax(-1)
        reference = (state.softmax(1) if new.wdl else h.new_full((len(batch), 3), 1/3))
        if not torch.allclose(before.gather(1, ids), torch.tensor([r["prior"] for r, _ in batch]),
                              atol=1.e-4, rtol=1.e-4):
            raise ValueError("frozen reference does not match")
    total = torch.zeros(len(batch), 2, 3)
    for i, (r, _) in enumerate(batch):
        for j, outcome in enumerate(r["outcomes"]):
            if outcome != "*":
                cls = 1 if outcome == "1/2-1/2" else 0 if (outcome == "1-0") == (r["turn"] == "w") else 2
                total[i, j % 2, cls] += 1
    observed = int(total.sum())
    if not observed:
        raise ValueError("no completed continuations")
    valid = total.sum((1, 2)) > 0
    def ce(pred):
        return -(total * pred.clamp_min(1e-30).log()).sum((1, 2))[valid] / total.sum((1, 2))[valid]
    old_ce, new_ce = ce(reference[:, None]), ce(estimates)
    # Same fitted predictions, but with the action identity removed.
    pooled_ce = ce(estimates.mean(1, keepdim=True))
    return dict(pairs=len(batch), observed=observed, scored_roots=int(valid.sum()),
                changed=int((before.argmax(1) != after.argmax(1)).sum()),
                state_ce=float(old_ce.mean()), action_ce=float(new_ce.mean()),
                pooled_ce=float(pooled_ce.mean()),
                vs_pooled_ci=mean_ci((new_ce-pooled_ce).numpy()),
                difference_ci=mean_ci((new_ce-old_ce).numpy()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate", type=Path)
    p.add_argument("--count", type=int, default=512)
    p.add_argument("--seed", type=int, default=90716)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--exclude-sample", type=int, nargs=2, action="append", default=[],
                   metavar=("SEED", "COUNT"), help="exclude games used in an earlier validation")
    flags = p.parse_args()
    cfg = json.loads((flags.candidate/"summary.json").read_text())["config"]
    args = argparse.Namespace(**cfg)
    original = Path(args.model)
    folder = corpus.locate(Path("runs/league")/args.variant, args.shard)
    positions, meta = validation.sample(folder, args.variant, "valid", flags.count*12,
                                        flags.seed, lambda: False)
    seen = {r["game"] for r in map(json.loads, (flags.candidate/"audit.jsonl").read_text().splitlines())}
    def eligible(entries, excluded):
        unique = {}
        for pos in entries:
            if (pos.game_id not in excluded and pos.ply >= 24 and
                    4 <= len(pos.record["moves"]) - pos.ply <= 24):
                unique.setdefault(pos.game_id, pos)
        return unique
    excluded = set(seen)
    for seed, count in flags.exclude_sample:
        old, _ = validation.sample(folder, args.variant, "valid", count*12, seed, lambda: False)
        excluded.update(list(eligible(old, seen))[:count])
    unique = eligible(positions, excluded)
    if len(unique) < flags.count:
        raise ValueError("not enough holdout positions")
    jobs = [(args.variant, pos, flags.seed+i, args.plies, args.explore, args.free_plies,
             cfg.get("controller", "ab"), not cfg.get("no_cache", False))
            for i, pos in enumerate(list(unique.values())[:flags.count])]
    with ProcessPoolExecutor(flags.workers, initializer=setup,
                             initargs=(args.variant, original/"model.onnx")) as pool:
        batch = [(r, sample) for r, sample in pool.map(branch, jobs) if sample is not None]
    print(json.dumps(dict(sample_id=meta["sample_id"], count=flags.count, seed=flags.seed,
                          exclude_samples=flags.exclude_sample, excluded_games=len(excluded - seen),
                          **evaluate(args, batch, original, flags.candidate)), indent=2))


if __name__ == "__main__":
    main()
