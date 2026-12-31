"""Intersection games with the same replay and snapshot contract as Game.

The studio uses w/1-0 for the first seat. On these boards that seat plays
black (X), and b/0-1 plays white (x). Coordinates count up from the bottom.
"""
from contextlib import AbstractContextManager
import ctypes as C
import json
from functools import lru_cache
import math
import re
from time import perf_counter

from . import _Resource, _check, load_library, VersionError

SIZES = {"go": 19, "gomoku": 15}
RULES = {"go": "go-19-area-7.5-psk-v1", "gomoku": "gomoku-15-freestyle-v1"}


@lru_cache(maxsize=1)
def _library():
    return load_library()


@lru_cache(maxsize=2)
def coordinates(n):
    return tuple(chr(97 + i % n) + str(n - i // n) for i in range(n*n))


def actions_from_planes(coords, planes, go):
    cells = len(coords)
    actions = {coords[i]: i for i, legal in enumerate(planes[2*cells:3*cells]) if legal}
    if go:
        actions["pass"] = cells
    return actions


class StoneGame(_Resource):
    def __init__(self, variant, start="startpos", moves=(), rules=None, predict=None,
                 predict_batch=None, leaf_batch=1, *, runtime=None):
        self.runtime = runtime
        self.predict = predict
        self.predict_batch = predict_batch
        self.leaf_batch = leaf_batch
        self.variant = variant
        self.go = variant == "go"
        self.n = n = SIZES[variant]
        self.coords = coordinates(n)
        self.rules = RULES[variant]
        if rules is not None and rules != self.rules:
            raise ValueError("棋谱规则不匹配")
        if start == "startpos":
            start = "/".join([str(n)] * n) + " w - - 0 1"
        fields = start.split() if isinstance(start, str) and len(start) <= 512 else []
        if (len(fields) != 6 or fields[1] not in ("w", "b") or fields[2:4] != ["-", "-"]
                or fields[4] not in (("0","1","2") if self.go else ("0",))
                or not re.fullmatch("[1-9][0-9]{0,8}", fields[5])):
            raise ValueError("无效的落子棋局面")
        rows = fields[0].split("/")
        if len(rows) != n:
            raise ValueError(f"棋盘需要 {n} 行")
        board = ""
        for row in rows:
            if (len(row) > n or not re.fullmatch("[Xx0-9]+", row)
                    or re.search(r"[0-9]{3}|(?:^|[Xx])0", row)):
                raise ValueError("棋盘只接受 X、x 和空位数")
            row = re.sub("[0-9]+", lambda m: "." * int(m[0]), row)
            if len(row) != n:
                raise ValueError(f"每行需要 {n} 个交叉点")
            board += row
        self.full = int(fields[5])
        self.history = []
        dll = runtime._dll if runtime else _library()
        if not hasattr(dll, "ca_stones_create"):
            raise VersionError("请重新构建引擎以启用围棋和五子棋原生搜索")
        config = dict(schema=1, go=self.go, board=board, turn=int(fields[1]=="b"), passes=int(fields[4]))
        handle = C.c_void_p()
        _check(dll, dll.ca_stones_create(json.dumps(config).encode(), C.byref(handle)))
        self._destroy = dll.ca_stones_destroy
        self._own(dll, handle, self._destroy)
        self._sync()
        for move in moves:
            self.play(move)

    def _sync(self):
        state = self._read(self._dll.ca_stones_read, 0, capacity=8192)
        self.board, self.turn, self.passes = state["board"], state["turn"], state["passes"]
        self.result, self.reason = state["result"], state["reason"]
        self.points, self.life = state.get("points"), state.get("life")
        self._observation = None

    @property
    def stone(self):
        return "X" if self.turn == "w" else "x"

    def play(self, move):
        if move == "pass" and self.go:
            action = len(self.board)
        elif isinstance(move, str) and move in self.coords:
            action = self.coords.index(move)
        else:
            raise ValueError("无效的着法")
        with self._lock:
            _check(self._dll, self._dll.ca_stones_move(self._open(), action))
            self.history.append((move, self.board, self.passes))
            self.full += self.turn == "b"
            self._sync()

    def undo(self):
        with self._lock:
            _check(self._dll, self._dll.ca_stones_move(self._open(), -1))
            self.history.pop()
            self.full -= self.turn == "w"
            self._sync()

    def snapshot(self):
        n = self.n
        layout = "/".join(re.sub(r"\.+", lambda m: str(len(m[0])), self.board[i:i+n])
                          for i in range(0, n*n, n))
        return dict(variant=self.variant, rules=self.rules, turn=self.turn, in_check=False,
                    fen=f"{layout} {self.turn} - - {self.passes} {self.full}",
                    last_move=self.history[-1][0] if self.history else "", ply=len(self.history),
                    legal_moves=list(self.observation()[1]), result=self.result,
                    reason=self.reason, points=self.points, life=self.life, model_id="stone-pattern-v1")

    def observation(self):
        with self._lock:
            if self._observation is None:
                data = (C.c_float * (6*self.n*self.n))()
                _check(self._dll, self._dll.ca_stones_encode(self._open(), data, len(data)))
                actions = actions_from_planes(self.coords, data, self.go and self.result == "*")
                self._observation = data[:], actions
            planes, actions = self._observation
            return planes.copy(), actions.copy()

    def encode_into(self, planes, *, check_wins=False):
        import torch
        if (planes.device.type != "cpu" or planes.dtype != torch.float32 or planes.requires_grad
                or not planes.is_contiguous() or tuple(planes.shape) != (6, self.n, self.n)):
            raise ValueError("expected a contiguous CPU float32 observation for this board")
        with self._lock:
            buffer = (C.c_float * planes.numel()).from_address(planes.data_ptr())
            _check(self._dll, self._dll.ca_stones_encode(self._open(), buffer, len(buffer)))
            actions = actions_from_planes(self.coords, buffer, self.go and self.result == "*")
            if not check_wins:
                return actions
            return actions, self._read(self._dll.ca_stones_read, 2)

    @staticmethod
    def priors(logits, actions):
        maximum = max((logits[i] for i in actions.values()), default=0.)
        weights = {m: math.exp(logits[i] - maximum) for m, i in actions.items()}
        total = sum(weights.values())
        return {m: w / total for m, w in weights.items()}

    def policy(self):
        planes, actions = self.observation()
        mask = [0] * (len(self.coords) + int(self.go))
        for idx in actions.values():
            mask[idx] = 1
        data = dict(planes=planes, actions=actions, mask=mask)
        if self.predict:
            data.update(self.predict(self.variant, planes))
            data["priors"] = self.priors(data["logits"], actions)
            if "action_wdl" in data:
                flat = data["action_wdl"]
                data["action_wdl"] = {m: flat[3*i:3*i+3] for m, i in actions.items()}
        return data

    def search(self, **options):
        if options.get("mode") == "puct" or options.get("algorithm") in ("puct", "gumbel"):
            from .stone_search import SearchJob
            return SearchJob(self, options)
        start = perf_counter()
        if self.predict:
            from ..training.arena import direct_policy
            report = direct_policy(self)
            report.update(pv=[report["bestmove"]], depth=1, nodes=1,
                          score=round(report["root_q"] * 100), stop_reason="complete",
                          request_id=options.get("request_id", ""))
            return PatternResult(report)
        scores = dict(self._read(self._dll.ca_stones_read, 1, capacity=16384))
        if not scores:
            raise ValueError("对局已结束")
        best = max(scores, key=scores.get)
        return PatternResult(dict(
            state="done", stop_reason="complete", bestmove=best, pv=[best],
            score=scores[best], root_scores=scores, depth=1, nodes=len(scores),
            model_id="stone-pattern-v1", request_id=options.get("request_id", ""),
            elapsed_ms=(perf_counter()-start)*1000,
        ))


class PatternResult(AbstractContextManager):
    """A synchronous, one-ply ranking, ready for Studio and Match polling."""
    def __init__(self, report):
        self.report = report

    def wait(self, timeout=None):
        return True

    def poll(self):
        return self.report.copy()

    def cancel(self):
        pass

    def close(self):
        pass

    def __exit__(self, *args):
        self.close()
