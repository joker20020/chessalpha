import ctypes as C
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from chessalpha.bindings import Game, Runtime, StateError, VersionError, load_library
from chessalpha.build import library_path


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.runtime = self.enterContext(Runtime())
        self.dll = self.runtime._dll

    def test_buffer_protocol(self):
        with self.runtime.game("xiangqi") as g:
            size = C.c_uint64()
            snapshot = self.dll.ca_game_snapshot
            self.assertEqual(snapshot(g._handle, None, 0, C.byref(size)), 1)
            self.assertGreater(size.value, 1)
            small = C.create_string_buffer(b"abcd")
            self.assertEqual(snapshot(g._handle, small, 5, C.byref(size)), 1)
            self.assertEqual(small.value, b"abcd")
            exact = C.create_string_buffer(size.value)
            self.assertEqual(snapshot(g._handle, exact, size, C.byref(size)), 0)
            self.assertEqual(len(exact.value)+1, size.value)
            self.assertEqual(json.loads(exact.value), g.snapshot())
            self.assertEqual(g._read(snapshot, capacity=1), g.snapshot())
            self.assertEqual(snapshot(None, None, 0, None), -1)
            self.assertEqual(snapshot(g._handle, None, 1, C.byref(size)), -1)

    def test_invalid_abi_and_schema(self):
        with self.assertRaises(VersionError):
            load_library(expected=999)
        with self.assertRaises(VersionError):
            Game(self.runtime, {"schema": 2, "variant": "chess"})
        out = C.c_void_p(123)
        self.assertEqual(self.dll.ca_runtime_create(b'{"schema":0}', C.byref(out)), -2)
        self.assertIsNone(out.value)
        for raw in (None, b'{', b'{"schema":1,"variant":"\xff"}', b'{"schema":1}'):
            out = C.c_void_p(123)
            self.assertEqual(self.dll.ca_game_create(self.runtime._handle, raw, C.byref(out)), -1)
            self.assertIsNone(out.value)
            self.assertTrue(self.dll.ca_last_error())

    def test_bad_positions(self):
        for config in (
            {"variant": "unknown"}, {"rules": "xiangqi-casual-v1"},
            {"moves": ["e2e4", "e2e4"]}, {"moves": [42]},
            {"start": "8/8/8/8/8/8/8/8 w - - 0 1"},
            {"start": "8/8/8/8/8/8/4k3/4K3 w - - 0 1"},
            {"start": "k7/8/8/8/8/8/8/4K3 w K - 0 1"},
            {"start": "k7/8/8/8/8/8/8/4K3 w - a6 0 1"},
            {"start": "k7/8/8/8/8/8/8/4K3 w - - -1 1"},
            {"start": "k7/8/8/8/8/8/8/4K3 w - - 0 0"},
            {"start": "k7/8/8/8/8/8/8/4K3 w - - 0 1 trailing"},
            {"variant": "xiangqi", "start": "4k4/9/9/9/9/9/9/9/9/4K4 w - - 0 1"},
            {"variant": "xiangqi", "start": "k8/9/9/9/9/9/9/9/9/4K4 w - - 0 1"},
        ):
            with self.subTest(config=config), self.assertRaises(ValueError):
                self.runtime.game(**config)

    def test_rejected_operations_preserve_state(self):
        with self.runtime.game() as g:
            before = g.snapshot()
            for move in ("", "e2e5", "e2e4\0x", "e7e5", "升变", "a1a0"):
                with self.assertRaises(ValueError):
                    g.play(move)
            for depth in (-1, 7, 2**32, 1.5):
                with self.assertRaises(ValueError):
                    g.perft(depth)
            with self.assertRaises(StateError):
                g.undo()
            self.assertEqual(g.snapshot(), before)

    def test_ownership(self):
        g = self.runtime.game()
        with self.assertRaises(StateError):
            self.runtime.close()
        g.play("e2e4")
        g.close()
        g.close()
        with self.assertRaises(StateError):
            g.snapshot()
        self.runtime.close()
        self.runtime.close()
        with self.assertRaises(StateError):
            self.runtime.game()

    def test_repeated_create_destroy(self):
        for _ in range(200):
            with Runtime() as runtime, runtime.game() as g, runtime.game("xiangqi") as x:
                g.play("d2d4")
                self.assertEqual(x.snapshot()["ply"], 0)

    def test_parallel_independent_games(self):
        def run(variant):
            with self.runtime.game(variant) as g:
                return g.perft(3)["nodes"]

        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(list(pool.map(run, ["chess", "xiangqi"]*8)), [8902, 79666]*8)

    def test_unicode_paths_and_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "棋谱 测试"
            folder.mkdir()
            with self.runtime.game() as g:
                fen = g.snapshot()["fen"]
            path = folder / "开局.fen"
            path.write_text(fen, encoding="utf-8-sig")
            proc = subprocess.run([sys.executable, "-m", "chessalpha", "chess",
                                   "--fen-file", str(path), "--moves", "e2e4", "a7a5",
                                   "--undo", "1", "--perft", "1", "--divide"],
                                  check=True, capture_output=True)
            obj = json.loads(proc.stdout)
            self.assertEqual(obj["last_move"], "e2e4")
            self.assertEqual(obj["perft"]["nodes"], 20)
            # Run in a child so Windows unloads the DLL before temporary cleanup.
            lib = library_path(debug=os.environ.get("CHESSALPHA_DEBUG") == "1")
            copy = shutil.copy2(lib, folder / ("原生引擎" + lib.suffix))
            subprocess.run([sys.executable, "-c",
                            "from chessalpha.bindings import Runtime; import sys; "
                            "Runtime(sys.argv[1]).close()", str(copy)], check=True)
