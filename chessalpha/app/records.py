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

    def list(self):
        return [
            dict(r)
            for r in self.db.execute("""
            SELECT id,title,variant,result,datetime(updated,'localtime') AS updated
            FROM games ORDER BY updated DESC,id DESC""")
        ]

    def load(self, record_id):
        row = self.db.execute("SELECT * FROM games WHERE id=?", (record_id,)).fetchone()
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
