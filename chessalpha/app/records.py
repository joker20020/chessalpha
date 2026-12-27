"""SQLite game trees. Node zero is the starting FEN, including for imported games."""

import json
import sqlite3
from pathlib import Path


class Records:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            PRAGMA foreign_keys=ON;
            CREATE TABLE IF NOT EXISTS games(
                id INTEGER PRIMARY KEY, title TEXT NOT NULL, variant TEXT NOT NULL,
                rules TEXT NOT NULL, start TEXT NOT NULL, cursor INTEGER NOT NULL,
                result TEXT NOT NULL, reason TEXT NOT NULL, config TEXT NOT NULL,
                updated TEXT DEFAULT CURRENT_TIMESTAMP);
            CREATE TABLE IF NOT EXISTS game_labels(
                game INTEGER PRIMARY KEY REFERENCES games ON DELETE CASCADE,
                favorite INTEGER DEFAULT 0, note TEXT DEFAULT '', trashed INTEGER DEFAULT 0);
            CREATE TABLE IF NOT EXISTS moves(
                game INTEGER REFERENCES games ON DELETE CASCADE,
                idx INTEGER, parent INTEGER, move TEXT, PRIMARY KEY(game,idx));
            CREATE TABLE IF NOT EXISTS analyses(
                game INTEGER, idx INTEGER, payload TEXT NOT NULL,
                PRIMARY KEY(game,idx), FOREIGN KEY(game,idx) REFERENCES moves ON DELETE CASCADE);
        """)

    def save(self, record_id, data):
        values = tuple(
            data[k] for k in ("title", "variant", "rules", "start", "cursor", "result", "reason")
        ) + (json.dumps(data["config"]),)
        with self.db:
            if record_id is None:
                record_id = self.db.execute(
                    """
                    INSERT INTO games(title,variant,rules,start,cursor,result,reason,config)
                    VALUES (?,?,?,?,?,?,?,?)""",
                    values,
                ).lastrowid
            else:
                self.db.execute(
                    """UPDATE games SET title=?,variant=?,rules=?,start=?,cursor=?,
                    result=?,reason=?,config=?,updated=CURRENT_TIMESTAMP WHERE id=?""",
                    (*values, record_id),
                )
                self.db.execute("DELETE FROM moves WHERE game=?", (record_id,))
            self.db.executemany(
                "INSERT INTO moves VALUES(?,?,?,?)",
                (
                    (record_id, i, node["parent"], node["move"])
                    for i, node in enumerate(data["tree"])
                ),
            )
            self.db.executemany(
                "INSERT INTO analyses VALUES(?,?,?)",
                (
                    (record_id, i, json.dumps(node["analysis"]))
                    for i, node in enumerate(data["tree"])
                    if node.get("analysis")
                ),
            )
        return record_id

    def list(self, *, trash=False):
        return [
            dict(r)
            for r in self.db.execute(
                """
            SELECT id,title,variant,result,datetime(updated,'localtime') AS updated,
                   COALESCE(favorite,0) AS favorite, COALESCE(note,'') AS note,
                   (SELECT COUNT(*)-1 FROM moves WHERE game=id) AS nodes
            FROM games LEFT JOIN game_labels ON game=id
            WHERE COALESCE(trashed,0)=? ORDER BY games.updated DESC,id DESC""",
                (int(trash),),
            )
        ]

    def manage(self, ids, op, *, title="", note="", confirm=False):
        if (
            not isinstance(ids, list)
            or not 1 <= len(ids) <= 500
            or not all(type(i) is int and 0 < i < 2**63 for i in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("请选择 1–500 份棋谱")
        if op == "edit" and (
            len(ids) != 1
            or not isinstance(title, str)
            or not 1 <= len(title.strip()) <= 80
            or not isinstance(note, str)
            or len(note) > 500
        ):
            raise ValueError("名称需为 1–80 个字符，备注最多 500 字")
        with self.db:
            for key in ids:
                row = self.db.execute(
                    """SELECT COALESCE(trashed,0) FROM games
                    LEFT JOIN game_labels ON game=id WHERE id=?""",
                    (key,),
                ).fetchone()
                if not row or bool(row[0]) != (op in ("restore", "purge")):
                    raise ValueError("棋谱状态已变化，请刷新后重试")
                if op == "purge" and confirm is True:
                    self.db.execute("DELETE FROM games WHERE id=?", (key,))
                    continue
                self.db.execute("INSERT OR IGNORE INTO game_labels(game) VALUES(?)", (key,))
                if op == "edit":
                    self.db.execute(
                        "UPDATE games SET title=?,updated=CURRENT_TIMESTAMP WHERE id=?",
                        (title.strip(), key),
                    )
                    self.db.execute(
                        "UPDATE game_labels SET note=? WHERE game=?", (note.strip(), key)
                    )
                elif op in ("star", "unstar"):
                    self.db.execute(
                        "UPDATE game_labels SET favorite=? WHERE game=?", (op == "star", key)
                    )
                elif op in ("trash", "restore"):
                    self.db.execute(
                        "UPDATE game_labels SET trashed=? WHERE game=?", (op == "trash", key)
                    )
                else:
                    raise ValueError("请确认棋谱操作")

    def load(self, record_id):
        row = self.db.execute(
            "SELECT * FROM games WHERE id=? AND NOT EXISTS (SELECT 1 FROM game_labels WHERE game=id AND trashed=1)",
            (record_id,),
        ).fetchone()
        if not row:
            raise ValueError("棋谱不存在")
        data = dict(row)
        data["config"] = json.loads(row["config"])
        data["tree"] = [
            {
                "parent": r["parent"],
                "move": r["move"],
                "analysis": json.loads(r["payload"]) if r["payload"] else None,
            }
            for r in self.db.execute(
                """
                SELECT parent,move,payload FROM moves LEFT JOIN analyses USING(game,idx)
                WHERE game=? ORDER BY idx""",
                (record_id,),
            )
        ]
        return data

    def close(self):
        self.db.close()
