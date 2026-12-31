"""One alternating-player tree for desktop inference and batched stone self-play."""

from contextlib import AbstractContextManager
from copy import copy
from math import ceil, exp, log, log2, sqrt, tanh
from threading import Event, Thread
from time import perf_counter


def softmax(scores):
    peak = max(scores)
    weights = [exp(q - peak) for q in scores]
    total = sum(weights)
    return [w / total for w in weights]


class Node:
    def __init__(self, priors, value):
        self.moves = list(priors)
        self.p = list(priors.values())
        self.value = value
        self.n = [0] * len(priors)
        self.w = [0.] * len(priors)
        self.children = {}
        self.terminal = {}

    def scores(self, scale):
        # Completed Q and sigma transform shared with native/search/gumbel.hpp.
        visited = [i for i, n in enumerate(self.n) if n]
        mass = sum(self.p[i] for i in visited)
        total = sum(self.n)
        weighted = sum(self.p[i] * self.w[i] / self.n[i] for i in visited)
        mixed = (self.value + total * weighted / mass) / (1 + total) if mass else self.value
        factor = scale * (50 + max(self.n))
        return [log(max(p, 1e-30)) + factor * (w / n if n else mixed)
                for p, n, w in zip(self.p, self.n, self.w)]

    def select(self, algorithm, cfg):
        total = sum(self.n)
        if algorithm == "gumbel":
            improved = softmax(self.scores(cfg.get("gumbel_scale", 1.)))
            return max(range(len(self.n)), key=lambda i: improved[i] - self.n[i] / (1 + total))
        explore = cfg.get("cpuct", 1.5) * sqrt(total + 1)
        return max(range(len(self.n)), key=lambda i:
                   (self.w[i] / self.n[i] if self.n[i] else self.value)
                   + explore * self.p[i] / (1 + self.n[i]))


def fork(game):
    result = copy(game)
    result.history = game.history.copy()
    result.seen = game.seen.copy()
    return result


def bootstrap(game):
    report = game.search().poll()
    scores = report["root_scores"]
    scale = 40 if game.go else 80
    weights = softmax([min(s / scale, 16) for s in scores.values()])
    if game.go:
        from .stones import KOMI
        margin = game.board.count("X") - game.board.count("x") - KOMI
        value = tanh(margin / 40) * (1 if game.turn == "w" else -1)
    else:
        # Keep the sign of immediate wins and forced defensive replies.
        best = report["score"]
        value = 1. if best == 30000 else -.6 if best >= 15000 else tanh((best-50)/250)
    return dict(priors=dict(zip(scores, weights)), value=value, policy_id="bootstrap")


def _root_choices(game):
    # A one-ply proof takes precedence over the network, including in cold starts.
    if game.go:
        if game.passes:
            (black, white), _ = game._score()
            if (black > white) == (game.turn == "w"):
                return ["pass"]
        return []
    wins, threats = [], []
    for i, p in enumerate(game.board):
        if p != ".":
            continue
        for line in game.lines[i]:
            text = "".join("?" if j == i else game.board[j] for j in line)
            if game.stone * 5 in text.replace("?", game.stone):
                wins.append(game.coords[i])
                break
            other = "x" if game.stone == "X" else "X"
            if other * 5 in text.replace("?", other):
                threats.append(game.coords[i])
    return wins or threats


def tree(game, cfg, *, rng=None, stop=lambda: False, observe=None):
    """Yield leaf boards, accepting legal priors and mover values via send()."""
    start = perf_counter()
    game = fork(game)
    route = cfg.get("algorithm", "puct")
    limit = cfg.get("simulations", 32)
    if route not in ("puct", "gumbel") or type(limit) is not int or limit < 1 or game.result != "*":
        raise ValueError("请选择合法搜索路线、正模拟次数及未终局局面")
    deadline = start + cfg["time_ms"]/1000 if cfg.get("time_ms") else float("inf")
    temp = cfg.get("temperature", 1.) if rng and len(game.history) < cfg.get("temperature_plies", 20) else 0.
    data = yield game
    if observe:
        observe(game, data)
    root = Node(data["priors"], data["value"])
    forced = set(_root_choices(game))
    candidates = [i for i, m in enumerate(root.moves) if not forced or m in forced]
    if forced:
        root.p = [float(m in forced)/len(forced) for m in root.moves]
    requests, completed, depth = 1, 0, 0
    halving = []
    if route == "gumbel":
        noise = [-temp * log(-log(max(1e-30, rng.random()))) if temp else 0. for _ in root.moves]
        scale = cfg.get("gumbel_scale", 1.)
        def rank(keep):
            scores = root.scores(scale)
            candidates.sort(key=lambda i: scores[i] + noise[i], reverse=True)
            del candidates[keep:]
            halving.append(len(candidates))
        rank(min(limit, cfg.get("gumbel_candidates", 16)))
    elif rng and not forced and cfg.get("noise", 0):
        eps = cfg["noise"]
        noise = [rng.gammavariate(cfg["alpha"], 1.) for _ in root.p]
        norm = sum(noise)
        root.p = [(1-eps)*p + eps*x/norm for p, x in zip(root.p, noise)]

    # Bound Python-side tree storage even for time-only desktop searches.
    while completed < limit and (not completed or perf_counter() < deadline) and requests < 4096:
        k, left = len(candidates), limit - completed
        rounds = max(1, ceil(log2(k)))
        quota = min(left, k * max(1, left // (k * rounds))) if route == "gumbel" and k > 1 else left
        for _ in range(quota):
            if stop():
                raise InterruptedError
            if completed and (perf_counter() >= deadline or requests >= 4096):
                break
            node, path = root, []
            while True:
                if node is root and (route == "gumbel" or forced):
                    i = min(candidates, key=node.n.__getitem__)
                else:
                    i = node.select(route, cfg)
                path.append((node, i))
                if i in node.terminal:
                    value = node.terminal[i]
                    break
                game.play(node.moves[i])
                if game.result != "*":
                    value = {"1-0": 1., "0-1": -1., "1/2-1/2": 0.}[game.result]
                    value *= 1 if game.turn == "w" else -1
                    node.terminal[i] = value
                    game.undo()
                    break
                if i not in node.children:
                    pred = yield game
                    requests += 1
                    if observe:
                        observe(game, pred)
                    value = pred["value"]
                    node.children[i] = Node(pred["priors"], value)
                    break
                node = node.children[i]
            for node, i in reversed(path):
                if i not in node.terminal:
                    game.undo()
                value = -value
                node.n[i] += 1
                node.w[i] += value
            completed += 1
            depth = max(depth, len(path))
        if route == "gumbel" and k > 1:
            rank(1 if completed == limit else (k+1)//2)

    visited = [i for i, n in enumerate(root.n) if n]
    winner = max(visited, key=lambda i: (root.n[i], root.w[i]))
    if route == "gumbel":
        if root.n[candidates[0]]:
            winner = candidates[0]
        target = softmax(root.scores(scale))
    else:
        target = [n/completed for n in root.n]
        if temp:
            winner = rng.choices(visited, softmax([log(root.n[i])/temp for i in visited]))[0]
    if forced:
        target = [n/completed for n in root.n]
    q = root.w[winner]/root.n[winner]
    pv, node, i = [], root, winner
    while node and node.n[i]:
        pv.append(node.moves[i])
        node = node.children.get(i)
        if node:
            i = max(range(len(node.n)), key=node.n.__getitem__)
    visits = [dict(move=m, prior=p, n=n, w=w, pi=pi)
              for m, p, n, w, pi in zip(root.moves, root.p, root.n, root.w, target)]
    report = dict(state="done", mode="puct", algorithm=route, bestmove=pv[0], pv=pv, visits=visits,
                  score=round(100*q), value=q, root_q=sum(root.w)/completed, depth=depth,
                  simulations=completed, requests=requests, nodes=requests, effective_batch=1,
                  model_id=data["policy_id"], policy_id=data["policy_id"], request_id=cfg.get("request_id", ""),
                  stop_reason="simulations" if completed == limit else "memory" if requests >= 4096 else "time",
                  elapsed_ms=(perf_counter()-start)*1000)
    if halving:
        report["halving"] = halving
    for key in ("wdl", "moves_left"):
        if key in data:
            report[key] = data[key]
    if data.get("rgsc_ready"):
        report["rgsc"] = data["rgsc"]
    if data.get("action_wdl"):
        report["action_wdl"] = data["action_wdl"][pv[0]]
    return report


class SearchJob(AbstractContextManager):
    """An isolated cancellable search. Only publish complete simulations."""
    def __init__(self, game, options):
        cfg = {**options, **options.get("fusion", {}).get("tree", {})}
        if "strategy" in cfg:
            cfg["algorithm"] = cfg["strategy"]
        self.cancelled = Event()
        self.report = dict(state="running", depth=0, score=0, elapsed_ms=0, nodes=0, pv=[],
                           request_id=cfg.get("request_id", ""))
        self.worker = Thread(target=self._run, args=(fork(game), cfg), daemon=True)
        self.worker.start()

    def _run(self, game, cfg):
        it = tree(game, cfg, stop=self.cancelled.is_set)
        try:
            board = next(it)
            while not self.cancelled.is_set():
                data = board.policy() if board.predict and not cfg.get("bootstrap") else bootstrap(board)
                board = it.send(data)
            raise InterruptedError
        except StopIteration as end:
            self.report = end.value
        except InterruptedError:
            self.report = dict(self.report, state="cancelled")
        except Exception as exc:
            self.report = dict(self.report, state="failed", error=str(exc))
        finally:
            it.close()

    def poll(self):
        return self.report.copy()

    def wait(self, timeout=None):
        self.worker.join(None if timeout is None else timeout/1000)
        return not self.worker.is_alive()

    def cancel(self):
        self.cancelled.set()

    def close(self):
        self.cancel()
        self.wait()

    def __exit__(self, *args):
        self.close()
