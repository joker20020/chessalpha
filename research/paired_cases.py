"""Replay Xiangqi policy reversals and check the pretraining corpus by board."""
import argparse
import json
from functools import lru_cache
from pathlib import Path

from chessalpha.bindings import Runtime
from chessalpha.training import corpus, validation
from .paired_native import search


@lru_cache(maxsize=64)
def board(fen):
    pieces, turn, *_ = fen.split()
    lines = ["".join("."*int(c) if c.isdigit() else c for c in row)
             for row in reversed(pieces.split("/"))]
    if len(lines) != 10 or any(len(row) != 9 for row in lines):
        raise ValueError("expected Xiangqi FEN")
    return "".join(lines).encode("ascii"), turn == "b"


def seen_counts(records, fens):
    # Count exact and reflected piece layouts, including colour-swapped vertical
    # reflections. Ignoring repetition history makes absence a stronger check.
    targets = {False: {}, True: {}}
    by_case = [0] * len(fens)
    for i, fen in enumerate(fens):
        cells, turn = board(fen)
        lines = [cells[i:i+9] for i in range(0, 90, 9)]
        for rows in (lines, [row[::-1] for row in lines]):
            targets[turn].setdefault(b"".join(rows), set()).add(i)
            targets[not turn].setdefault(b"".join(reversed(rows)).swapcase(), set()).add(i)
    squares = {chr(97+x)+str(y): 9*y+x for y in range(10) for x in range(9)}
    games = positions = hits = 0
    with records.open() as f:
        for line in f:
            rec = json.loads(line)
            cells, turn = board(rec["start"])
            state = bytearray(cells)
            games += 1
            for move in [*rec["moves"], None]:
                positions += 1
                match = targets[turn].get(bytes(state))
                if match:
                    hits += 1
                    for case in match:
                        by_case[case] += 1
                if move is None:
                    break
                i, j = squares[move[:2]], squares[move[2:]]
                if state[i] == 46:
                    raise ValueError("empty source in record")
                state[j], state[i] = state[i], 46
                turn = not turn
    return dict(games=games, positions=positions, hits=hits, by_case=by_case)


def replay(directory, records):
    config = json.loads((directory/"summary.json").read_text())["config"]
    if config["variant"] != "xiangqi":
        raise ValueError("the board scan uses Xiangqi coordinate notation")
    folder = corpus.locate(Path("runs/league/xiangqi"), config["shard"])
    sample, _ = validation.sample(folder, "xiangqi", "sample", config["count"]*12,
                                  config["seed"], lambda: False)
    by_id = {p.game_id: p.record for p in sample}
    cases = json.loads((directory/"confirm.json").read_text())
    for key, path in (("old", Path(config["model"])), ("new", directory)):
        with Runtime(threads=1, batch_size=1, policies={"xiangqi": path/"model.onnx"}) as engine:
            for case in cases:
                rec = by_id[case["game"]]
                with engine.game("xiangqi", start=rec["start"], rules=rec["rules"],
                                 moves=rec["moves"][:case["ply"]]+case["extra"]) as game:
                    case["fen"] = game.snapshot()["fen"]
                    priors = game.policy()["priors"]
                    case[key] = [max(priors, key=priors.get)] + [
                        search(game, mode="puct", profile="eval", simulations=n)["bestmove"]
                        for n in (8, 32)]
                    guarded = search(game, mode="puct", profile="eval", simulations=32,
                                     fusion={"final": {"avoid_immediate_loss": True}})
                    case[key+"_guarded32"] = guarded["bestmove"]
                    case[key+"_immediate_losses"] = guarded.get("immediate_losses", [])
                    for move in case["moves"]:
                        game.play(move)
                        state = game.snapshot()
                        winning = "1-0" if state["turn"] == "w" else "0-1"
                        wins = []
                        for reply in state["legal_moves"] if state["result"] == "*" else []:
                            game.play(reply)
                            end = game.snapshot()
                            if end["result"] == winning:
                                wins.append([reply, end["reason"]])
                            game.undo()
                        case["wins_after_"+move] = wins
                        game.undo()
    return dict(scan=seen_counts(records, [r["fen"] for r in cases]), cases=cases)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("records", type=Path)
    args = p.parse_args()
    print(json.dumps(replay(args.directory, args.records), indent=2))
