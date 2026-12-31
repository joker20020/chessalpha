"""One serialized game session. Native jobs own their snapshot until drained."""

import os
from threading import RLock, Thread, current_thread
from uuid import uuid4

from ..bindings import Runtime
from ..training import registry
from . import checkpoints, gpu, matches, search, validation
from .records import Records
from .review import Review
from .training import Trainer


def path(tree, cursor):
    indices = []
    while cursor:
        indices.append(cursor)
        cursor = tree[cursor]["parent"]
    return indices[::-1]


class Studio:
    def __init__(self, db, emit=lambda data: None, *, project_runs=False):
        self.lock = RLock()
        self.trainer = Trainer(db, project_runs=project_runs)
        self.match = None
        self.validations = {}
        self.default_models = {
            v: file
            for v in ("chess", "xiangqi")
            if (file := os.getenv(f"CHESSALPHA_{v.upper()}_NNUE"))
        }
        self.review = Review(self.lock, self.trainer.root, self.default_models)
        self.default_policies = {
            v: file
            for v in ("chess", "xiangqi")
            if (file := os.getenv(f"CHESSALPHA_{v.upper()}_POLICY"))
        }
        self.versions = {}
        self.classical_override = None
        self.runtime = None
        self.gpu = None
        self.retired = []
        self.records = Records(db)
        self.emit = emit
        self.version = self.seq = 0
        self.game = self.active = None
        self.watchers = set()
        self.closed = False
        self.config = {"depth": 6, "time_ms": 1500, "threads": 4, "lmr": True}
        # Keep the two engine families independent when changing boards.
        self.play_configs = {False: self.config, True: dict(self.config, mode="auto", simulations=32, threads=1)}
        self._new("xiangqi")

    def _invalidate(self):
        self.version += 1
        self.nnue_details = None
        if self.active:
            self.active.cancel()
            self.active = None
        self.progress = None

    def _runtime_for(self, versions, classical=None):
        # The old runtime stays alive while a cancelled search drains.
        if self.runtime and classical == self.classical_override and all(
            self.versions.get(v, registry.EMPTY) == s for v, s in versions.items()
        ):
            return self.runtime, self.policies
        models = self.default_models.copy()
        policies = self.default_policies.copy()
        for v, selection in versions.items():
            files = registry.models(registry.namespace(self.trainer.root, v), selection)
            if "nnue" in files:
                models[v] = files["nnue"]
            if "policy" in files:
                policies[v] = files["policy"]
        if classical:
            models.pop(classical, None)
        runtime = Runtime(threads=8, models=models, policies=policies, batch_size=4, batch_us=0)
        return runtime, policies

    def _switch_models(self, nnue, policy):
        snap = self.game.snapshot()
        variant = snap["variant"]
        selection = self.versions.get(variant, registry.EMPTY).copy()
        classical = self.classical_override
        available = matches.catalog(registry.namespace(self.trainer.root, variant))
        for kind, key in (("nnue", nnue), ("policy", policy)):
            if key is None:
                continue
            defaults = self.default_models if kind == "nnue" else self.default_policies
            if kind == "policy" and variant in ("go", "gomoku") and key == "pattern":
                selection[kind] = None
            elif (key == "external" and variant in defaults) or (kind == "nnue" and key == "classical"):
                selection[kind] = None
            elif any(m["kind"] == kind and m["key"] == key for m in available):
                selection[kind] = key
            else:
                raise ValueError("此模型不可用，请重新选择")
            if kind == "nnue":
                classical = variant if key == "classical" and variant in defaults else None
        versions = {**self.versions, variant: selection}
        runtime, policies = self._runtime_for(versions, classical)
        if runtime is self.runtime:
            return
        # Replay the current branch before switching. A FEN alone loses repetition history.
        game = runtime.game(
            variant, start=self.start, rules=snap["rules"],
            moves=[self.tree[i]["move"] for i in path(self.tree, self.cursor)],
        )
        self._invalidate()
        self.game.close()
        self.game, self.runtime, self.policies = game, runtime, policies
        self.versions, self.classical_override = versions, classical
        self.tree[self.cursor]["analysis"] = None

    def _new(self, variant, start="startpos"):
        # A model for either game may have been removed since this runtime was built.
        versions = {
            v: registry.current(registry.namespace(self.trainer.root, v))["selected"]
            for v in self.versions.keys() | {variant}
        }
        runtime, policies = self._runtime_for(versions)
        game = runtime.game(variant, start=start)
        self.runtime, self.policies = runtime, policies
        self.classical_override = None
        self.versions = versions
        self._invalidate()
        if self.game:
            self.game.close()
        self.game = game
        self.config = self.play_configs[variant in ("go", "gomoku")]
        if self.config.get("mode") in (None, "auto"):
            self.config.update(mode="auto", bootstrap=False)
            self.config.setdefault("simulations", 256)
        self.start = game.snapshot()["fen"]
        self.tree = [{"parent": None, "move": "", "analysis": None}]
        self._reset_review()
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
        replaced = tree is not self.tree
        self.game, self.cursor, self.tree = game, cursor, tree
        self.start, self.record_id, self.title = data["start"], data["id"], data["title"]
        self.config = data["config"]
        if replaced:
            self._reset_review()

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
                "config": self.play_configs[record["variant"] in ("go", "gomoku")],
            },
            record["cursor"],
        )

    def _snapshot(self):
        self.seq += 1
        snapshot = self.game.snapshot()
        if "-v3-" in snapshot["model_id"]:
            # Reuse static evaluation while the search worker reports progress.
            if self.nnue_details is None:
                raw = self.game.evaluate()
                self.nnue_details = {k: raw[k] for k in
                    ("architecture", "breakdown", "score", "int8_score", "int8_backend") if k in raw}
            snapshot["nnue"] = self.nnue_details
        return dict(
            **snapshot,
            policy_variants=list(self.policies),
            external_policy_variants=list(self.default_policies),
            external_nnue_variants=list(self.default_models),
            versions=self.versions,
            version=self.version,
            seq=self.seq,
            review_id=self.review.id,
            review_config=self.review.config,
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

    def _release_gpu(self):
        if self.gpu:
            self.retired.append(self.gpu)
            self.gpu = None
        if not self.watchers:
            while self.retired:
                self.retired.pop().close()

    def _reset_review(self):
        self._release_gpu()
        snap = self.game.snapshot()
        self.play_configs[snap["variant"] in ("go", "gomoku")] = self.config
        self.review.reset(snap, self.config, self.runtime, snap["variant"] in self.policies)

    def _configure(self, config, *, nnue=None, policy=None):
        search.validate(config)
        if nnue is not None or policy is not None:
            self._switch_models(nnue, policy)
        if config != self.config or self.runtime is not self.review.live:
            self.config = dict(config)
            self._reset_review()

    def _search(self, apply, config):
        if self.game.snapshot()["result"] != "*":
            raise ValueError("对局已结束")
        self._configure(config)
        self._invalidate()
        variant = self.game.snapshot()["variant"]
        options = search.options(config, variant in self.policies, variant)
        if options and options["threads"] + self.review.threads > 8:
            self.review.cancel()
        device = config.get("inference_gpu", -1)
        if device >= 0 and variant in self.policies and options.get("mode") != "ab" and not options.get("bootstrap"):
            threads = options.get("threads", 1)
            route = options.get("fusion", {}).get("tree", {}).get("strategy", "puct") if options else "direct"
            batch = gpu.batch_limit(variant, route, threads, config.get("inference_batch", 0))
            if self.gpu is None:
                home = registry.namespace(self.trainer.root, variant)
                paths = registry.models(home, self.versions[variant])
                paths["policy"] = self.policies[variant]
                if variant in self.default_models and self.classical_override != variant:
                    paths.setdefault("nnue", self.default_models[variant])
                self.gpu = gpu.Engine(self.trainer.interpreter(), home, paths, threads, device, batch)
            # Rebuild the complete branch, including repetition and ko history.
            moves = [self.tree[i]["move"] for i in path(self.tree, self.cursor)]
            with self.gpu.game(variant, start=self.start, rules=self.game.snapshot()["rules"], moves=moves) as game:
                job = game.search(request_id=uuid4().hex, **options)
        else:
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
                            if result.get("visits"):
                                self.review.reports[self.cursor] = result
                            if apply and result["bestmove"] in self.game.snapshot()["legal_moves"]:
                                self._play(result["bestmove"])
                    snapshot = self._snapshot()
                self.emit(snapshot)
                if done:
                    return
        except RuntimeError as exc:
            with self.lock:
                if self.active is job:
                    self.active = None
                    self.progress = dict(state="failed", error=str(exc), config=self.config)
                    self._release_gpu()
                    self.emit(self._snapshot())
        finally:
            try:
                job.close()
            finally:
                with self.lock:
                    self.watchers.discard(current_thread())
                    if not self.watchers:
                        while self.retired:
                            self.retired.pop().close()

    def dispatch(self, action, params):
        with self.lock:
            if self.closed:
                raise RuntimeError("session closed")
            if action == "search.parameters":
                return search.FIELDS
            if action.startswith("validation."):
                if params["variant"] in ("go", "gomoku"):
                    raise ValueError("请使用 AI 对局验证落子棋模型")
                home = registry.namespace(self.trainer.root, params["variant"])
                job = self.validations.get(home)
                if action == "validation.history":
                    return validation.history(home)
                if action in ("validation.delete", "validation.clear"):
                    if job and job.worker.is_alive():
                        raise ValueError("该棋种正在验证，请先停止或等待完成")
                    remaining = validation.remove_history(home, action, params)
                    if job and job.status["state"] == "done" and not any(
                        r["id"] == job.status["id"] for r in remaining
                    ):
                        del self.validations[home]
                    return remaining
                if action == "validation.start":
                    if job and job.worker.is_alive():
                        raise ValueError("该棋种正在验证，请先停止或等待完成")
                    job = validation.Validation(home, params, self.trainer.interpreter)
                    job.worker.start()
                    self.validations[home] = job
                elif action == "validation.stop" and job:
                    job.stop()
                elif action != "validation.status":
                    raise ValueError("没有可操作的验证任务")
                return job.snapshot() if job else {"state": "idle"}
            if action == "match.models":
                home = registry.namespace(self.trainer.root, params["variant"])
                rows = matches.catalog(home)
                if params.get("checkpoints") is True and self.trainer.component != "missing":
                    rows.extend(model for _, model in checkpoints.catalog(home).values())
                return rows
            if action == "match.start":
                if self.match and self.match.active():
                    raise ValueError("请先结束正在进行的 AI 对局")
                match = matches.Match(self.trainer.root, params, self.trainer.interpreter)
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
            if action in ("endgame.check", "position.check"):
                if not isinstance(params.get("start"), str) or not 1 <= len(params["start"]) <= 512:
                    raise ValueError("请填写完整的起始局面")
                with self.runtime.game(params["variant"], start=params["start"]) as preview:
                    snap = preview.snapshot()
                    if action == "endgame.check" and snap["result"] != "*":
                        raise ValueError("局面已终局")
                    return snap
            if action == "snapshot":
                return self._snapshot()
            if action == "review":
                leaf = params["leaf"]
                if (
                    params["review_id"] != self.review.id
                    or type(leaf) is not int
                    or not 0 <= leaf < len(self.tree)
                ):
                    raise ValueError("棋谱分支已变化")
                if self.active and self.config["threads"] + self.review.threads > 8:
                    return []
                return self.review.request(
                    leaf, path(self.tree, leaf), self.game, self.start, self.tree, params.get("offset", 0)
                )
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
            elif action == "review.configure":
                self.review.configure(params.get("depth"), params.get("nnue"), params.get("nnue_int8", True))
            elif action == "configure":
                if self.active:
                    raise ValueError("请先停止搜索")
                self._configure(params["config"], nnue=params.get("nnue"), policy=params.get("policy"))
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
            self.review.cancel()
            self._invalidate()
            workers = list(self.watchers)
        for validation_job in self.validations.values():
            validation_job.close()
        self.review.close()
        for worker in workers:
            worker.join()
        if self.match:
            self.match.close()
        self.game.close()
        self._release_gpu()
        self.runtime.close()
        self.records.close()
        self.trainer.close()
