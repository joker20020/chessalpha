"""One serialized game session. Native jobs own their snapshot until drained."""

import os
from threading import RLock, Thread, current_thread
from uuid import uuid4

from ..bindings import Runtime
from ..training import registry
from . import matches
from .records import Records
from .training import Trainer


def path(tree, cursor):
    indices = []
    while cursor:
        indices.append(cursor)
        cursor = tree[cursor]["parent"]
    return indices[::-1]


class Studio:
    def __init__(self, db, emit=lambda data: None):
        self.lock = RLock()
        self.trainer = Trainer(db)
        self.match = None
        self.default_models = {
            v: file
            for v in ("chess", "xiangqi")
            if (file := os.getenv(f"CHESSALPHA_{v.upper()}_NNUE"))
        }
        self.default_policies = {
            v: file
            for v in ("chess", "xiangqi")
            if (file := os.getenv(f"CHESSALPHA_{v.upper()}_POLICY"))
        }
        self.versions = {}
        self.runtime = None
        self.records = Records(db)
        self.emit = emit
        self.version = self.seq = 0
        self.game = self.active = None
        self.watchers = set()
        self.closed = False
        self.config = {"depth": 6, "time_ms": 1500, "threads": 4, "lmr": True}
        self._new("xiangqi")

    def _invalidate(self):
        self.version += 1
        if self.active:
            self.active.cancel()
            self.active = None
        self.progress = None

    def _new(self, variant, start="startpos"):
        # Runtime lifetime extends through any watcher still draining an old search.
        home = registry.namespace(self.trainer.root, variant)
        selected = registry.current(home)["selected"]
        versions = {**self.versions, variant: selected}
        runtime = self.runtime
        if not runtime or self.versions.get(variant, registry.EMPTY) != selected:
            models = self.default_models.copy()
            policies = self.default_policies.copy()
            for v, s in versions.items():
                files = registry.models(registry.namespace(self.trainer.root, v), s)
                if "nnue" in files:
                    models[v] = files["nnue"]
                if "policy" in files:
                    policies[v] = files["policy"]
            runtime = Runtime(threads=8, models=models, policies=policies, batch_size=4, batch_us=0)
        game = runtime.game(variant, start=start)
        if runtime is not self.runtime:
            self.runtime, self.policies = runtime, policies
        self.versions = versions
        self._invalidate()
        if self.game:
            self.game.close()
        self.game = game
        if self.config.get("mode") in (None, "auto"):
            self.config.update(mode="auto", simulations=256, bootstrap=False)
        self.start = game.snapshot()["fen"]
        self.tree = [{"parent": None, "move": "", "analysis": None}]
        self.cursor = 0
        self.record_id = None
        self.title = ""

    def _play(self, move):
        self.game.play(move)
        self._invalidate()
        for i, node in enumerate(self.tree):
            if node["parent"] == self.cursor and node["move"] == move:
                self.cursor = i
                return
        self.tree.append({"parent": self.cursor, "move": move, "analysis": None})
        self.cursor = len(self.tree) - 1

    def _restore(self, data, cursor):
        tree = data["tree"]
        if type(cursor) is not int or not 0 <= cursor < len(tree):
            raise ValueError("无效的棋谱位置")
        game = self.runtime.game(
            data["variant"],
            start=data["start"],
            rules=data["rules"],
            moves=[tree[i]["move"] for i in path(tree, cursor)],
        )
        self._invalidate()
        self.game.close()
        self.game, self.cursor, self.tree = game, cursor, tree
        self.start, self.record_id, self.title = data["start"], data["id"], data["title"]
        self.config = data["config"]

    def _data(self):
        snap = self.game.snapshot()
        return {
            "id": self.record_id,
            "title": self.title,
            "variant": snap["variant"],
            "rules": snap["rules"],
            "start": self.start,
            "cursor": self.cursor,
            "result": snap["result"],
            "reason": snap["reason"],
            "config": self.config,
            "tree": self.tree,
        }

    def _import_tree(self, record):
        # Immutable ancestry by index. Replay every branch on a temporary game
        # before touching the current board, including branches off the cursor.
        if (
            not isinstance(record, dict)
            or record["schema"] != 1
            or not isinstance(record["moves"], list)
        ):
            raise ValueError("棋谱格式不兼容")
        if len(record["moves"]) > 2000:
            raise ValueError("棋谱超过 2000 手")
        tree = [{"parent": None, "move": "", "analysis": None}]
        with self.runtime.game(
            record["variant"], start=record["start"], rules=record["rules"]
        ) as tmp:
            start = tmp.snapshot()["fen"]
            current = 0
            for parent, move in record["moves"]:
                if type(parent) is not int or not 0 <= parent < len(tree):
                    raise ValueError("无效的棋谱分支")
                if current != parent:
                    while current:
                        tmp.undo()
                        current = tree[current]["parent"]
                    for idx in path(tree, parent):
                        tmp.play(tree[idx]["move"])
                tmp.play(move)
                current = len(tree)
                tree.append({"parent": parent, "move": move, "analysis": None})
        title = record.get("title", "")
        if not isinstance(title, str) or len(title) > 80:
            raise ValueError("无效的棋谱名称")
        self._restore(
            {
                "tree": tree,
                "start": start,
                "variant": record["variant"],
                "rules": record["rules"],
                "title": title,
                "id": None,
                "config": self.config,
            },
            record["cursor"],
        )

    def _snapshot(self):
        self.seq += 1
        return dict(
            **self.game.snapshot(),
            policy_variants=list(self.policies),
            versions=self.versions,
            version=self.version,
            seq=self.seq,
            record_id=self.record_id,
            title=self.title,
            cursor=self.cursor,
            start=self.start,
            line=path(self.tree, self.cursor),
            config=self.config,
            tree=[[n["parent"], n["move"]] for n in self.tree],
            analysis=self.progress or self.tree[self.cursor]["analysis"],
            running=self.active is not None,
        )

    def _configure(self, config):
        if (
            not isinstance(config, dict)
            or not {"depth", "threads", "time_ms", "lmr"} <= config.keys()
            or config.keys()
            - {"depth", "threads", "time_ms", "lmr", "mode", "simulations", "bootstrap"}
            or config.get("mode", "auto") not in ("auto", "ab", "hybrid", "puct")
            or type(config.get("bootstrap", False)) is not bool
            or type(config.get("simulations", 256)) is not int
            or not 1 <= config.get("simulations", 256) <= 1000000
            or type(config["lmr"]) is not bool
        ):
            raise ValueError("搜索参数无效")
        for key, low, high in (("depth", 1, 32), ("time_ms", 1, 60000), ("threads", 1, 8)):
            if type(config[key]) is not int or not low <= config[key] <= high:
                raise ValueError("搜索参数超出范围")
        self.config = dict(config)

    def _search(self, apply, config):
        if self.game.snapshot()["result"] != "*":
            raise ValueError("对局已结束")
        self._configure(config)
        self._invalidate()
        options = dict(config)
        variant = self.game.snapshot()["variant"]
        if options.get("mode", "auto") == "auto":
            options["bootstrap"] = False
            options["mode"] = "hybrid" if variant in self.policies else "ab"
        if options["mode"] == "ab":
            options.pop("bootstrap", None)
            options.pop("simulations", None)
        elif not options.get("bootstrap") and variant not in self.policies:
            raise ValueError("当前棋种没有策略模型，请加载模型或显式启用无权重引导")
        job = self.game.search(request_id=uuid4().hex, **options)
        self.active = job
        self.progress = {**job.poll(), "config": self.config}
        worker = Thread(target=self._watch, args=(job, self.version, apply), daemon=True)
        self.watchers.add(worker)
        worker.start()

    def _watch(self, job, version, apply):
        try:
            while True:
                done = job.wait(90)
                result = job.poll()
                with self.lock:
                    if self.closed or self.active is not job or self.version != version:
                        return
                    self.progress = {**result, "config": self.config}
                    if done:
                        self.active = None
                        if result["state"] == "done":
                            self.tree[self.cursor]["analysis"] = self.progress
                            if apply and result["bestmove"] in self.game.snapshot()["legal_moves"]:
                                self._play(result["bestmove"])
                    snapshot = self._snapshot()
                self.emit(snapshot)
                if done:
                    return
        finally:
            job.close()
            with self.lock:
                self.watchers.discard(current_thread())

    def dispatch(self, action, params):
        with self.lock:
            if self.closed:
                raise RuntimeError("session closed")
            if action == "match.models":
                return matches.catalog(registry.namespace(self.trainer.root, params["variant"]))
            if action == "match.start":
                if self.match and self.match.active():
                    raise ValueError("请先结束正在进行的 AI 对局")
                match = matches.Match(self.trainer.root, params)
                match.start()
                self.match = match
                return match.dispatch("status", {})
            if action.startswith("match."):
                if not self.match:
                    if action == "match.status":
                        return {"state": "idle"}
                    raise ValueError("尚未开始 AI 对局")
                return self.match.dispatch(action.removeprefix("match."), params)
            if action.startswith("training."):
                return self.trainer.dispatch(action.removeprefix("training."), params)
            if action == "endgame.check":
                with self.runtime.game(params["variant"], start=params["start"]) as preview:
                    snap = preview.snapshot()
                    if snap["result"] != "*":
                        raise ValueError("局面已终局")
                    return snap
            if action == "snapshot":
                return self._snapshot()
            if action == "list":
                return self.records.list(trash=params.get("trash") is True)
            if params.get("version") != self.version:
                raise ValueError("局面已变化，请重新操作")
            if action == "records.manage":
                ids, op = params["ids"], params["op"]
                self.records.manage(
                    ids,
                    op,
                    title=params.get("title", ""),
                    note=params.get("note", ""),
                    confirm=params.get("confirm"),
                )
                if self.record_id in ids:
                    if op == "trash":
                        self.record_id = None
                    elif op == "edit":
                        self.title = params["title"].strip()
            elif action == "import":
                self._import_tree(params["record"])
            elif action == "configure":
                if self.active:
                    raise ValueError("请先停止搜索")
                self._configure(params["config"])
            elif action == "new":
                self._new(params["variant"], params.get("start", "startpos"))
            elif action == "play":
                self._play(params["move"])
            elif action == "goto":
                self._restore(self._data(), params["cursor"])
            elif action == "undo":
                parent = self.tree[self.cursor]["parent"]
                if parent is None:
                    raise ValueError("已经是初始局面")
                self._restore(self._data(), parent)
            elif action == "search":
                self._search(params.get("apply") is True, params["config"])
            elif action == "cancel":
                self._invalidate()
            elif action == "save":
                name = params["title"].strip()
                if not 1 <= len(name) <= 80:
                    raise ValueError("棋谱名称需为 1–80 个字符")
                self.record_id = self.records.save(
                    None if params.get("copy") is True else self.record_id,
                    {**self._data(), "title": name},
                )
                self.title = name
            elif action == "load":
                data = self.records.load(params["id"])
                self._restore(data, data["cursor"])
            else:
                raise ValueError("未知操作")
            return self._snapshot()

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self._invalidate()
            workers = list(self.watchers)
        for worker in workers:
            worker.join()
        if self.match:
            self.match.close()
        self.game.close()
        self.runtime.close()
        self.records.close()
        self.trainer.close()
