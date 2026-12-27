"""Build the x64 per-user installer and offline components from locked uv environments."""

import argparse
import hashlib
import json
import os
import py_compile
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESKTOP = ROOT / "desktop/src-serpens"
BUILD = ROOT / "build/m6"
BASE = Path(sys.base_prefix)
CSC = (
    Path(os.environ.get("WINDIR", "C:/Windows"))
    / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
)
EXCLUDE = {
    "__pycache__",
    ".git",
    "node_modules",
    "site-packages",
    "test",
    "tests",
    "tkinter",
    "idlelib",
    "ensurepip",
    "turtledemo",
    "venv",
    "nlohmann_json",
    "_virtualenv.py",
    "direct_url.json",
    "REQUESTED",
}


def tree(z, path, prefix, packages=False):
    for parent, dirs, files in os.walk(path):
        dirs[:] = sorted(
            d
            for d in dirs
            if d not in EXCLUDE and not d.startswith(("chessalpha-", "nlohmann_json-"))
        )
        for name in sorted(files):
            p = Path(parent) / name
            if name in EXCLUDE or p.suffix.lower() in {
                ".pyc",
                ".pth",
                ".lib",
                ".pdb",
                ".exp",
                ".a",
                ".cat",
            }:
                continue
            if (
                name.startswith(("_test", "_ctypes_test", "_tkinter", "tcl86", "tk86"))
                and not packages
            ):
                continue
            z.write(p, prefix + "/" + p.relative_to(path).as_posix())


def runtime(z, env, prefix):
    for file in (
        "python.exe",
        "pythonw.exe",
        "python311.dll",
        "python3.dll",
        "vcruntime140.dll",
        "vcruntime140_1.dll",
        "LICENSE.txt",
    ):
        z.write(BASE / file, prefix + "/" + file)
    tree(z, BASE / "Lib", prefix + "/Lib")
    tree(z, BASE / "DLLs", prefix + "/DLLs")
    tree(z, env / "Lib/site-packages", prefix + "/packages", True)
    # ._pth disables registry, user site, working directory and PYTHONPATH discovery.
    z.writestr(prefix + "/python311._pth", ".\nDLLs\nLib\npackages\n..\n")


def bytecode(z, path, name):
    with tempfile.TemporaryDirectory(dir=BUILD) as folder:
        out = Path(folder) / "code.pyc"
        py_compile.compile(
            str(path),
            cfile=str(out),
            dfile=name,
            doraise=True,
            invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH,
        )
        z.write(out, name + "c")


def desktop(z):
    runtime(z, DESKTOP / ".venv", "runtime")
    for path in sorted((ROOT / "chessalpha").rglob("*.py")):
        bytecode(z, path, path.relative_to(ROOT).as_posix())
    for name in ("chessalpha.dll", "onnxruntime.dll"):
        z.write(ROOT / "build/release" / name, "build/release/" + name)
    for name in ("chess", "xiangqi"):
        z.write(ROOT / "examples" / (name + ".jsonl"), "examples/" + name + ".jsonl")
    bytecode(z, DESKTOP / "app.py", "app/app.py")
    bytecode(z, ROOT / "release/launch.py", "launch.py")
    for name in ("serpens.toml", "capabilities.toml"):
        z.write(DESKTOP / name, "app/" + name)
    for name in ("brownfield", "sdk"):
        tree(z, DESKTOP / name, "app/" + name)
    z.write(
        DESKTOP / ".venv/Lib/site-packages/serpens/host/webview2_sdk/WebView2Loader.dll",
        "tools/WebView2Loader.dll",
    )
    z.write(BUILD / "ChessAlpha.exe", "ChessAlpha.exe")
    z.writestr(
        "manifest.json",
        json.dumps(
            {
                "package_id": "chessalpha",
                "mode": "brownfield",
                "installation": {"format": "windows"},
                "chessalpha": 1,
            }
        ),
    )
    for name in ("LICENSE", "ThirdPartyNotices.txt"):
        z.write(
            ROOT / ".venv/Lib/site-packages/onnxruntime" / name,
            "notices/onnxruntime/" + name,
        )
    for package in ("vue", "lucide-vue-next", "@serpens-app/api"):
        for file in (ROOT / "desktop/node_modules" / package).glob("LICENSE*"):
            z.write(file, "notices/" + package + "/" + file.name)
    z.write(ROOT / "docs/windows.md", "使用说明.md")


def compile_cs(name, out, extra=()):
    subprocess.run(
        [
            str(CSC),
            "/nologo",
            "/target:winexe",
            "/platform:x64",
            "/optimize+",
            "/utf8output",
            "/codepage:65001",
            "/out:" + str(out),
            "/r:System.Windows.Forms.dll",
            "/r:System.IO.Compression.dll",
            "/r:System.IO.Compression.FileSystem.dll",
            *extra,
            str(ROOT / "release" / (name + ".cs")),
        ],
        check=True,
    )


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--parts",
        nargs="+",
        choices=["cpu", "cuda", "desktop"],
        default=["cpu", "cuda", "desktop"],
    )
    args = cli.parse_args()
    assert sys.platform == "win32" and sys.version_info[:2] == (3, 11) and sys.maxsize > 2**32
    BUILD.mkdir(parents=True, exist_ok=True)
    out = ROOT / "dist"
    out.mkdir(exist_ok=True, parents=True)
    for flavor in ("cpu", "cuda"):
        if flavor not in args.parts:
            continue
        env = ROOT / ("build/m6-cpu" if flavor == "cpu" else ".venv")
        site = env / "Lib/site-packages"
        assert (site / "torch/lib/torch_cpu.dll").is_file() and (
            site / "torch/lib/torch_cuda.dll"
        ).exists() == (flavor == "cuda")
        assert (site / "onnx").is_dir() and (site / "zstandard").is_dir()
        path = out / f"ChessAlpha-Train-{flavor}.zip"
        print("packing", path, flush=True)
        with zipfile.ZipFile(
            path.with_suffix(".tmp"),
            "w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=1,
        ) as z:
            runtime(z, env, "trainer")
            z.writestr("trainer/flavor.txt", flavor)
        path.with_suffix(".tmp").replace(path)
        print(path.stat().st_size, flush=True)
    if "desktop" not in args.parts:
        return
    compile_cs("Launcher", BUILD / "ChessAlpha.exe")
    archive = BUILD / "desktop.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        desktop(z)
    hashes = {
        p.name: sha(p)
        for p in sorted(out.glob("ChessAlpha-Train-*.zip"))
        if p.stem in ("ChessAlpha-Train-cpu", "ChessAlpha-Train-cuda")
    }
    generated = BUILD / "Checks.cs"
    generated.write_text(
        'static class Checks {public const string CPU="'
        + hashes.get("ChessAlpha-Train-cpu.zip", "")
        + '", CUDA="'
        + hashes.get("ChessAlpha-Train-cuda.zip", "")
        + '";}',
        encoding="ascii",
    )
    installer = out / "ChessAlpha-Setup.exe"
    compile_cs(
        "Setup",
        installer,
        ["/resource:" + str(archive) + ",desktop.zip", str(generated)],
    )
    hashes[installer.name] = sha(installer)
    (out / "SHA256SUMS.txt").write_text(
        "".join(f"{v}  {k}\n" for k, v in hashes.items()), encoding="ascii"
    )
    print(hashes)


if __name__ == "__main__":
    main()
