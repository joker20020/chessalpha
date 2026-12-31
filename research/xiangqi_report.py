"""Replay and aggregate the Xiangqi matches, keeping the colour pair as the sample."""
import argparse
import json
from pathlib import Path
from statistics import mean

from chessalpha.bindings import Runtime
from .visit_blocks.report import mean_ci
from .xiangqi_arena import VARIANT


def summarize(rows, count):
    by_pair = {}
    for g in rows:
        key = (g["index"], g["red"])
        if key in by_pair or not 0 <= key[0] < count:
            raise ValueError("invalid or duplicate game")
        by_pair[key] = g["score"]
    if len(rows) != 2*count:
        raise ValueError("missing games")
    scores = list(by_pair.values())
    pairs = [[by_pair[i, red] for red in (True, False)] for i in range(count)]
    result = dict(pairs=count, wins=scores.count(1), losses=scores.count(0),
                  draws=scores.count(.5), truncated=scores.count(None))
    if None not in scores:
        margins = [sum(pair)-1 for pair in pairs]
        # Exact paired sign-flip test under within-opening exchangeability.
        pmf = {0: 1}
        for m in margins:
            nxt = {}
            for s, n in pmf.items():
                for k in (s+m, s-m):
                    nxt[k] = nxt.get(k, 0)+n
            pmf = nxt
        result.update(score_ci=mean_ci([mean(pair) for pair in pairs]),
                      red=mean(p[0] for p in pairs), black=mean(p[1] for p in pairs),
                      pair_wdl=[sum(m>0 for m in margins), margins.count(0), sum(m<0 for m in margins)],
                      p_two_sided=sum(n for s,n in pmf.items() if abs(s) >= abs(sum(margins)))/2**count)
    for candidate in (True, False):
        turns = [m for g in rows for m in g["moves"] if m["candidate"] == candidate]
        result["candidate" if candidate else "baseline"] = dict(
            moves=len(turns), ms=mean(t["ms"] for t in turns), depth=mean(t["depth"] for t in turns),
            visits=mean(t.get("visits", 0) for t in turns), requests=sum(t.get("requests", 0) for t in turns),
            overrides=sum(t["move"] != t.get("ab", t["move"]) for t in turns),
            max_gap=max(t.get("gap",0) for t in turns), max_ms=max(t["ms"] for t in turns),
            policy_ids=sorted(set(t["policy"] for t in turns if "policy" in t)))
    return result


def report(path):
    config = json.loads((path/"config.json").read_text())
    rows = list(map(json.loads, (path/"games.jsonl").read_text().splitlines()))
    with Runtime() as rt:
        for g in rows:
            if g["opening"] != config["openings"][g["index"]]["moves"]:
                raise ValueError("different openings")
            with rt.game(VARIANT, moves=g["opening"]) as board:
                for m in g["moves"]:
                    if (board.snapshot()["turn"] == "w") != (g["red"] == m["candidate"]):
                        raise ValueError("wrong side")
                    board.play(m["move"])
                end = board.snapshot()
                if g["result"] != end["result"] or end["fen"] != g["final"]:
                    raise ValueError("incorrect replay result")
                z = end["result"]
                expected = (None if z == "*" else .5 if z == "1/2-1/2" else float((z=="1-0")==g["red"]))
                if expected != g["score"]:
                    raise ValueError("incorrect score orientation")
    result = summarize(rows, config["args"]["pairs"])
    (path/"summary.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="+")
    for folder in parser.parse_args().path:
        print(folder, report(folder))
