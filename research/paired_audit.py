"""Check changed top actions against the source record corpus and new rollout seeds."""
import argparse
import json
import math
from pathlib import Path

from chessalpha.bindings import Runtime
from chessalpha.training import corpus, validation
from .paired_native import rollouts


def audit(output, records, repeats, offset):
    summary = json.loads((output/"summary.json").read_text())
    args = summary["config"]
    variant = args["variant"]
    folder = corpus.locate(Path("runs/league")/variant, args["shard"])
    positions, meta = validation.sample(folder, variant, "sample", 12*args["count"],
                                        args["seed"], lambda: False)
    if meta["sample_id"] != summary["sample_id"]:
        raise ValueError("sampling source changed")
    by_id = {p.game_id: p.record for p in positions}
    logs = {r["game"]: r for r in map(json.loads, (output/"audit.jsonl").read_text().splitlines())}
    updates = list(map(json.loads, (output/"updates.jsonl").read_text().splitlines()))
    # Check exact move histories, not equivalence under symmetry or transposition.
    changed = []
    for update in updates:
        row = logs[update["game"]]
        if update["chose_b"]:
            rec = by_id[row["game"]]
            prefix = rec["moves"][:row["ply"]] + row["extra"]
            changed.append(dict(row, prefix=prefix, matches=0, after=update["after"]))
    with records.open() as f:
        for line in f:
            rec = json.loads(line)
            for change in changed:
                seq = change["prefix"] + [change["moves"][1]]
                if (rec["start"] == by_id[change["game"]]["start"]
                        and rec["moves"][:len(seq)] == seq):
                    change["matches"] += 1
    report = []
    # Simultaneous Hoeffding bounds across all inspected reversals, with
    # independent repeats and a new seed family. Scores are from the root.
    radius = math.sqrt(2*math.log(2*max(1, len(changed))/.05)/repeats)
    with (Runtime(threads=1, batch_size=1, policies={variant: output/"model.onnx"}) as runtime,
          Runtime(threads=1, batch_size=1,
                  policies={variant: Path(args["model"])/"model.onnx"}) as frozen):
        for row in changed:
            rec = by_id[row["game"]]
            history = dict(start=rec["start"], moves=row["prefix"], rules=rec["rules"])
            with runtime.game(variant, **history) as game:
                pred = game.policy()
                if max(pred["priors"], key=pred["priors"].get) != row["moves"][1]:
                    raise ValueError("exported policy disagrees with in-memory choice")
            seed = row["seed"] + offset
            fresh = rollouts(frozen, variant, history, row["turn"], row, seed, args["plies"], repeats,
                             controller=args.get("controller", "ab"))
            # Positive here means that switching from the original a to b helped.
            low = -sum(hi for _, hi in fresh.intervals)/repeats
            high = -sum(lo for lo, _ in fresh.intervals)/repeats
            report.append(dict(game=row["game"], moves=row["moves"], ply=row["ply"], extra=row["extra"],
                               off_record=row["off_record"], prefix_matches=row["matches"],
                               before=row["prior"], after=row["after"], seed=seed, repeats=repeats,
                               censored=row["outcomes"].count("*"), gap_bounds=[low, high],
                               confidence=[max(-1., low-radius), min(1., high+radius)],
                               action_wdl=[pred["action_wdl"][a] for a in row["moves"]]))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("records", type=Path)
    p.add_argument("--repeats", type=int, default=64)
    p.add_argument("--offset", type=int, default=901001)
    args = p.parse_args()
    print(json.dumps(audit(args.output, args.records, args.repeats, args.offset), indent=2))
