"""Independent, colour-reversed matches between two local engines."""

from contextlib import ExitStack
from copy import deepcopy
from threading import Condition, Thread

from ..training import arena, registry
from .library import labels


def catalog(home):
    tags = labels(home)
    options = []
    for model in registry.catalog(home)["versions"]:
        key = model["key"]
        tag = tags.get("model." + key, {})
        if not tag.get("trash"):
            name = tag.get("name") or model.get("name") or model["id"]
            options.append({"key": key, "kind": model["kind"], "name": name})
    return options


def number(data, key, low, high):
    value = data.get(key)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{key} 需要 {low}–{high} 之间的整数")
    return value


def player(data, available):
    if not isinstance(data, dict) or data.get("mode") not in ("ab", "puct", "hybrid"):
        raise ValueError("请选择搜索方式")
    mode = data["mode"]
    options = {"mode": mode}
    if mode != "puct":
        options["depth"] = number(data, "depth", 1, 32)
    if mode != "ab":
        options["simulations"] = number(data, "simulations", 1, 1000000)
    selection = {}
    names = {}
    for kind in ("nnue", "policy"):
        key = data.get(kind)
        if key is not None:
            if not isinstance(key, str) or key not in available or available[key]["kind"] != kind:
                raise ValueError("模型不可用，请重新选择")
            if kind == "policy" and mode == "ab":
                raise ValueError("Alpha-Beta 不使用策略模型")
            names[kind] = available[key]["name"]
        selection[kind] = key
    if mode == "puct" and selection["policy"] and selection["nnue"]:
        raise ValueError("纯 PUCT 使用策略网络的价值输出，不使用 NNUE")
    return {**options, **selection, "names": names}


class Match:
    def __init__(self, root, params):
        self.home = registry.namespace(root, params["variant"])
        start = params.get("start", "startpos")
        if not isinstance(start, str) or not 1 <= len(start) <= 256:
            raise ValueError("无效起始局面")
        games = number(params, "games", 1, 40)
        if games > 1 and games % 2:
            raise ValueError("多局测试需要偶数局，以便互换先后手")
        players = params.get("players")
        if not isinstance(players, list) or len(players) != 2:
            raise ValueError("请配置两位 AI")
        available = {m["key"]: m for m in catalog(self.home)}
        self.config = {
            "variant": self.home.name,
            "start": start,
            "games": games,
            "threads": number(params, "threads", 1, 8),
            "time_ms": number(params, "time_ms", 10, 60000),
            "plies": number(params, "plies", 1, 1024),
            "players": [player(p, available) for p in players],
        }
        self.condition = Condition()
        self.records = []
        self.worker = Thread(target=self._run, daemon=True)
        with ExitStack() as stack:
            self.engines = []
            for p in self.config["players"]:
                selection = {k: p[k] for k in ("nnue", "policy")}
                engine = arena.engine(self.home, selection, self.config["threads"])
                self.engines.append(stack.enter_context(engine))
            with self.engines[0].game(self.home.name, start=start) as game:
                board = game.snapshot()
                if board["result"] != "*":
                    raise ValueError("起始局面已终局")
            self.start_fen = board["fen"]
            self.openings = [[]] * max(1, games // 2)
            if start == "startpos" and games > 2:
                self.openings[1:] = arena.openings(self.engines[0], self.home.name, games // 2 - 1)
            self.data = {
                "state": "running",
                "config": self.config,
                "board": board,
                "first": 0,
                "game": 1,
                "results": [],
                "wins": [0, 0],
                "draws": 0,
                "truncated": 0,
                "stats": [dict(moves=0, elapsed_ms=0) for _ in players],
            }
            self.resources = stack.pop_all()

    def start(self):
        try:
            self.worker.start()
        except Exception:
            self.resources.close()
            raise

    def active(self):
        with self.condition:
            return self.data["state"] in ("running", "paused", "stopping")

    def close(self):
        if self.active():
            self.dispatch("stop", {})
        self.worker.join()

    def dispatch(self, action, params):
        with self.condition:
            state = self.data["state"]
            if action == "record":
                index = number(params, "index", 0, len(self.records) - 1)
                return self.records[index]
            if action == "stop":
                if self.active():
                    self.data["state"] = "stopping"
            elif action == "pause" and state == "running":
                self.data["state"] = "paused"
            elif action == "resume" and state == "paused":
                self.data["state"] = "running"
            elif action != "status":
                raise ValueError("对局状态已变化")
            if action != "status":
                self.condition.notify_all()
            return deepcopy(self.data)

    def _run(self):
        try:
            with self.resources:
                for index in range(self.config["games"]):
                    self._game(index, self.openings[index // 2])
            state = "done"
        except InterruptedError:
            state = "stopped"
        except Exception as exc:
            with self.condition:
                self.data.update(state="failed", error=str(exc))
            return
        with self.condition:
            self.data["state"] = state

    def _ready(self):
        self.condition.wait_for(lambda: self.data["state"] != "paused")
        if self.data["state"] == "stopping":
            raise InterruptedError

    def _game(self, index, opening):
        first = index % 2  # Index of the player assigned white/red, even for a black-to-move FEN.
        moves = list(opening)
        with ExitStack() as stack:
            games = [
                stack.enter_context(rt.game(self.home.name, start=self.start_fen, moves=opening))
                for rt in self.engines
            ]
            board = games[0].snapshot()
            with self.condition:
                self._ready()
                self.data.update(game=index + 1, first=first, board=board)
            for ply in range(1, self.config["plies"] + 1):
                side = first ^ int(board["turn"] == "b")
                report = self._choose(games[side], side)
                move = report["bestmove"]
                if report["state"] != "done" or move not in board["legal_moves"]:
                    raise RuntimeError(f"AI {'AB'[side]} 搜索失败，{report['stop_reason']}")
                for game in games:
                    game.play(move)
                moves.append(move)
                board = games[0].snapshot()
                with self.condition:
                    self._ready()
                    stats = self.data["stats"][side]
                    stats["moves"] += 1
                    stats["elapsed_ms"] += report["elapsed_ms"]
                    stats.update(model_id=report["model_id"], policy_id=report.get("policy_id"))
                    self.data["board"] = board
                    if board["result"] != "*" or ply == self.config["plies"]:
                        self._finish(first, board, moves)
                        return

    def _choose(self, game, side):
        p = self.config["players"][side]
        options = {k: p[k] for k in ("mode", "depth", "simulations") if k in p}
        if p["mode"] != "ab":
            options["bootstrap"] = p["policy"] is None
        while True:
            with self.condition:
                self._ready()
            with game.search(
                threads=self.config["threads"], time_ms=self.config["time_ms"], **options
            ) as job:
                while not job.wait(40):
                    with self.condition:
                        if self.data["state"] != "running":
                            break  # Closing the job cancels it. Resume restarts this turn.
                else:
                    return job.poll()

    def _finish(self, first, board, moves):
        result = board["result"]
        winner = None
        if result == "*":
            self.data["truncated"] += 1
        elif result == "1/2-1/2":
            self.data["draws"] += 1
        else:
            winner = first ^ int(result == "0-1")
            self.data["wins"][winner] += 1
        self.data["results"].append(
            {
                "first": first,
                "winner": winner,
                "result": result,
                "plies": len(moves),
                "reason": "truncated" if result == "*" else board["reason"],
            }
        )
        colour = "红" if self.home.name == "xiangqi" else "白"
        self.records.append(
            {
                "schema": 1,
                "variant": self.home.name,
                "rules": board["rules"],
                "title": f"AI 对局 第 {self.data['game']} 局 · {'AB'[first]} 执{colour}",
                "start": self.start_fen,
                "moves": list(enumerate(moves)),
                "cursor": len(moves),
            }
        )
