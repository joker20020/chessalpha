"""Intersection games with the same replay and snapshot contract as Game.

The studio uses w/1-0 for the first seat. On these boards that seat plays
black (X), and b/0-1 plays white (x). Coordinates count up from the bottom.
"""
from contextlib import AbstractContextManager
from functools import lru_cache
import math
import re
from time import perf_counter

SIZES = {"go": 19, "gomoku": 15}
RULES = {"go": "go-19-area-7.5-psk-v1", "gomoku": "gomoku-15-freestyle-v1"}
KOMI = 7.5
DIRECTIONS = ((1, 0), (0, 1), (1, 1), (1, -1))


@lru_cache(maxsize=2)
def geometry(n):
    coords = []
    neighbors = []
    lines = []
    for i in range(n * n):
        x, y = i % n, i // n
        coords.append(chr(97 + x) + str(n - y))
        neighbors.append(tuple(b*n+a for a, b in ((x-1,y),(x+1,y),(x,y-1),(x,y+1))
                               if 0 <= a < n and 0 <= b < n))
        lines.append(tuple(tuple((y+k*dy)*n+x+k*dx for k in range(-4, 5)
                                 if 0 <= x+k*dx < n and 0 <= y+k*dy < n)
                           for dx, dy in DIRECTIONS))
    return coords, neighbors, lines


def groups(board, neighbors):
    """Map each stone to its whole chain and liberties, shared across moves."""
    result = {}
    for start, color in enumerate(board):
        if color == "." or start in result:
            continue
        chain, liberties, stack = {start}, set(), [start]
        while stack:
            for j in neighbors[stack.pop()]:
                if board[j] == ".":
                    liberties.add(j)
                elif board[j] == color and j not in chain:
                    chain.add(j)
                    stack.append(j)
        result.update(dict.fromkeys(chain, (chain, liberties)))
    return result


def area(board, neighbors):
    scores = {"X": board.count("X"), "x": board.count("x") + KOMI}
    empty = {i for i, p in enumerate(board) if p == "."}
    while empty:
        stack, boundary, count = [empty.pop()], set(), 0
        while stack:
            count += 1
            for j in neighbors[stack.pop()]:
                if j in empty:
                    empty.remove(j)
                    stack.append(j)
                elif board[j] != ".":
                    boundary.add(board[j])
        if len(boundary) == 1:
            scores[boundary.pop()] += count
    return [scores["X"], scores["x"]]


class StoneGame(AbstractContextManager):
    def __init__(self, variant, start="startpos", moves=(), rules=None, predict=None, predict_batch=None, leaf_batch=1):
        self.predict = predict
        self.predict_batch = predict_batch
        self.leaf_batch = leaf_batch
        self.variant = variant
        self.go = variant == "go"
        self.n = n = SIZES[variant]
        self.coords, self.neighbors, self.lines = geometry(n)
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
        self.board, self.turn = board, fields[1]
        self.passes, self.full = map(int, fields[4:])
        if self.go and any(not libs for _, libs in groups(board, self.neighbors).values()):
            raise ValueError("棋盘上有无气的棋块，请先提掉死子")
        self.history = []
        self.seen = {board}
        self._options = None
        self.result, self.reason, self.points, self.life = "*", "ongoing", None, None
        self._finish()
        for move in moves:
            self.play(move)

    def close(self):
        pass

    def __exit__(self, *args):
        self.close()

    @property
    def stone(self):
        return "X" if self.turn == "w" else "x"

    def _score(self):
        from .life import adjudicate
        alive, dead = adjudicate(self.board, self.neighbors, groups(self.board, self.neighbors), self.seen)
        clean = "".join("." if i in dead else p for i, p in enumerate(self.board))
        status = {"alive": alive, "dead": dead,
                  "unsettled": {i for i, p in enumerate(self.board) if p != "."} - alive - dead}
        return area(clean, self.neighbors), {k: [self.coords[i] for i in sorted(v)] for k, v in status.items()}

    def _finish(self, last=None):
        if self.go:
            if self.passes == 2:
                self.points, self.life = self._score()
                self.result = "1-0" if self.points[0] > self.points[1] else "0-1"
                self.reason = "area"
            return
        wins = set()
        for i in ([last] if last is not None else range(len(self.board))):
            p = self.board[i]
            if p != "." and any(p*5 in "".join(self.board[j] for j in line) for line in self.lines[i]):
                wins.add(p)
        if len(wins) > 1:
            raise ValueError("双方不能同时连五")
        if wins:
            self.result, self.reason = ("1-0" if "X" in wins else "0-1"), "five"
        elif "." not in self.board:
            self.result, self.reason = "1/2-1/2", "full"

    def _go_move(self, i, chains):
        mine, captured, liberties, saved = {i}, set(), set(), set()
        for j in self.neighbors[i]:
            if self.board[j] == ".":
                liberties.add(j)
                continue
            chain, libs = chains[j]
            if self.board[j] == self.stone:
                mine.update(chain)
                liberties.update(libs)
                if len(libs) == 1:
                    saved.update(chain)
            elif len(libs) == 1:
                captured.update(chain)
        liberties.discard(i)
        if not liberties and not captured:
            return None
        board = list(self.board)
        board[i] = self.stone
        for j in captured:
            board[j] = "."
        new = "".join(board)
        if new in self.seen:
            return None
        # Prioritize captures and escapes. Avoid self-atari and filling eyes.
        x, y = i % self.n, i // self.n
        edge = min(x, y, self.n-1-x, self.n-1-y)
        eye = all(self.board[j] == self.stone for j in self.neighbors[i])
        score = 85*len(captured) + 45*len(saved) + 4*min(edge, 3) + min(len(liberties), 6)
        score += sum(6 for j in self.neighbors[i] if self.board[j] not in (".", self.stone))
        if not captured and len(liberties) < 2:
            score -= 55*len(mine)
        if eye:
            score -= 150
        return new, score

    def _options_for_turn(self):
        if self._options is not None:
            return self._options
        choices = {}
        if self.result == "*":
            chains = groups(self.board, self.neighbors) if self.go else None
            for i, p in enumerate(self.board):
                if p != ".":
                    continue
                option = self._go_move(i, chains) if self.go else (None, 0)
                if option is not None:
                    choices[self.coords[i]] = (i, *option)
            if self.go:
                choices["pass"] = (None, self.board, 0)
        self._options = choices
        return choices

    def play(self, move):
        if self.result != "*" or not isinstance(move, str):
            raise ValueError("无效的着法")
        # During replay validate the recorded point alone, avoiding a full
        # legal-move generation at every ply of a long game.
        if move == "pass" and self.go:
            i, board = None, self.board
        elif move in self.coords and self.board[i := self.coords.index(move)] == ".":
            board = None
            if self.go:
                if self._options is not None:
                    board = self._options.get(move, (None, None))[1]
                else:
                    choice = self._go_move(i, groups(self.board, self.neighbors))
                    board = choice and choice[0]
                if not board:
                    raise ValueError("禁止自杀或重复局面")
        else:
            raise ValueError("此处不可落子")
        self.history.append((move, self.board, self.passes))
        self.board = board or self.board[:i] + self.stone + self.board[i+1:]
        self.seen.add(self.board)
        self.passes = self.passes + 1 if move == "pass" else 0
        self.full += self.turn == "b"
        self.turn = "b" if self.turn == "w" else "w"
        self._options = None
        self._finish(i)

    def undo(self):
        if not self.history:
            raise ValueError("已是初始局面")
        move, previous, self.passes = self.history.pop()
        if move != "pass":
            self.seen.remove(self.board)
        self.board = previous
        self.full -= self.turn == "w"
        self.turn = "b" if self.turn == "w" else "w"
        self.result, self.reason, self.points, self.life = "*", "ongoing", None, None
        self._options = None

    def snapshot(self):
        n = self.n
        layout = "/".join(re.sub(r"\.+", lambda m: str(len(m[0])), self.board[i:i+n])
                          for i in range(0, n*n, n))
        return dict(variant=self.variant, rules=self.rules, turn=self.turn, in_check=False,
                    fen=f"{layout} {self.turn} - - {self.passes} {self.full}",
                    last_move=self.history[-1][0] if self.history else "", ply=len(self.history),
                    legal_moves=list(self._options_for_turn()), result=self.result,
                    reason=self.reason, points=self.points, life=self.life, model_id="stone-pattern-v1")

    def _pattern(self, i):
        # Every length-five window on these short lines contains i.
        weight = (0, 1, 7, 64, 10000)
        score = 14 - abs(i % 15 - 7) - abs(i // 15 - 7)
        for line in self.lines[i]:
            stones = "".join(self.board[j] for j in line)
            for k in range(len(line) - 4):
                window = stones[k:k+5]
                mine = window.count(self.stone)
                other = 5 - mine - window.count(".")
                if mine == 4:
                    return 30000
                if other == 4:
                    score = max(score, 15000)
                elif not other:
                    score += weight[mine]
                elif not mine:
                    score += weight[other] * .85
        return min(score, 20000)

    def observation(self):
        choices = self._options_for_turn()
        cells = len(self.board)
        actions = {m: (i if i is not None else cells) for m, (i, _, _) in choices.items()}
        last = self.history[-1][0] if self.history else ""
        # Relative stones, legal intersections (including superko), last point,
        # absolute colour for komi, and the prior pass flag.
        planes = ([float(p == self.stone) for p in self.board] +
                  [float(p not in (".", self.stone)) for p in self.board] +
                  [float(m in choices) for m in self.coords] +
                  [float(m == last) for m in self.coords] +
                  [float(self.turn == "w")] * cells + [float(bool(self.passes))] * cells)
        return planes, actions

    def encode_into(self, planes, *, check_wins=False):
        import torch
        if (planes.device.type != "cpu" or planes.dtype != torch.float32 or planes.requires_grad
                or not planes.is_contiguous() or tuple(planes.shape) != (6, self.n, self.n)):
            raise ValueError("expected a contiguous CPU float32 observation for this board")
        data, actions = self.observation()
        planes.copy_(torch.tensor(data, dtype=torch.float32).view(6, self.n, self.n))
        if not check_wins:
            return actions
        wins = []
        if not self.go:
            for m, i in actions.items():
                if any(self.stone * 5 in "".join(self.stone if j == i else self.board[j] for j in line)
                       for line in self.lines[i]):
                    wins.append(m)
        elif self.passes == 1 and actions:
            (black, white), _ = self._score()
            if (black > white) == (self.turn == "w"):
                wins.append("pass")
        return actions, wins

    @staticmethod
    def priors(logits, actions):
        maximum = max((logits[i] for i in actions.values()), default=0.)
        weights = {m: math.exp(logits[i] - maximum) for m, i in actions.items()}
        total = sum(weights.values())
        return {m: w / total for m, w in weights.items()}

    def policy(self):
        planes, actions = self.observation()
        mask = [0] * (len(self.board) + int(self.go))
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
        scores = {move: score if self.go else self._pattern(i)
                  for move, (i, _, score) in self._options_for_turn().items()}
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
