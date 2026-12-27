"""Run packaged WebView2 tests without a development interpreter on PATH."""

import argparse
import json
import os
import py_compile
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("device", choices=["missing", "cpu", "cuda"])
    parser.add_argument("--models", type=Path, default=ROOT / "runs/m6/models")
    args = parser.parse_args()
    root = args.bundle.resolve()
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.upper().startswith(("PYTHON", "UV_", "CHESSALPHA_", "VIRTUAL_ENV", "CUDA_"))
    }
    win = Path(os.environ["SystemRoot"])
    env["PATH"] = os.pathsep.join(map(str, (win / "System32", win)))
    env["CHESSALPHA_TEST_DEVICE"] = args.device
    if args.device != "missing":
        env["CHESSALPHA_TEST_TRAINING"] = "1"
        assert (root / "trainer/flavor.txt").read_text() == args.device
    else:
        assert not (root / "trainer").exists()
    for variant in ("chess", "xiangqi"):
        for kind, extension in (("NNUE", ".nnue"), ("POLICY", ".onnx")):
            env[f"CHESSALPHA_{variant.upper()}_{kind}"] = str(
                (args.models / (variant + extension)).resolve(strict=True)
            )
    with tempfile.TemporaryDirectory(dir=root.parent, prefix="verify-") as tmp:
        for name in (
            "TMP",
            "TEMP",
            "APPDATA",
            "LOCALAPPDATA",
            "CUDA_CACHE_PATH",
            "CHESSALPHA_DATA",
        ):
            env[name] = tmp
        report = Path(tmp) / "startup.json"
        subprocess.run(
            [root / "ChessAlpha.exe", "--verify", report],
            env=env,
            cwd=root,
            check=True,
            timeout=60,
        )
        assert json.loads(report.read_text())["status"] == "passed"
        script = Path(tmp) / "check.pyc"
        py_compile.compile(
            str(ROOT / "desktop/test_desktop.py"), cfile=str(script), doraise=True
        )
        subprocess.run(
            [root / "runtime/python.exe", "-I", "-B", "-X", "utf8", script],
            env=env,
            cwd=root,
            check=True,
            timeout=400,
        )


if __name__ == "__main__":
    main()
