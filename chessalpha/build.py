"""Build the C++20 library and run optional native regression tests."""

import argparse
import os
import shutil
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUFFIX = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")


def library_path(debug=False):
    return ROOT / "build" / ("debug" if debug else "release") / ("chessalpha" + SUFFIX)


def build(debug=False, test=False):
    import nlohmann_json

    lib = library_path(debug)
    lib.parent.mkdir(parents=True, exist_ok=True)
    compiler = shutil.which(os.environ.get("CXX", "g++"))
    if not compiler:
        raise SystemExit("C++20 compiler missing. Install g++ or set CXX.")
    args = [
        compiler,
        "-std=c++20",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-Inative",
        "-isystem",
        str(nlohmann_json.get_include()),
    ]
    args += ["-O0", "-g", "-D_GLIBCXX_ASSERTIONS"] if debug else ["-O3", "-DNDEBUG"]
    env = os.environ.copy()
    if sys.platform == "win32":
        args += ["-static"]
        env["PATH"] = str(Path(compiler).parent) + os.pathsep + env["PATH"]
        env["TEMP"] = env["TMP"] = str(lib.parent)
    else:
        args += ["-fPIC", "-pthread"]

    def compile_target(source, target, *flags):
        tmp = target.with_name(target.stem + ".tmp" + target.suffix)
        subprocess.run([*args, *flags, source, "-o", str(tmp)], cwd=ROOT, env=env, check=True)
        tmp.replace(target)
        print(target, flush=True)

    compile_target("native/api.cpp", lib, "-shared")
    # Stage the optional C runtime for the independent Serpens environment.
    ort = find_spec("onnxruntime")
    if ort and ort.origin:
        directory = Path(ort.origin).parent / "capi"
        for pattern in ("onnxruntime.dll", "libonnxruntime.so*", "libonnxruntime*.dylib"):
            for binary in directory.glob(pattern):
                shutil.copy2(binary, lib.parent / binary.name)
    if test:
        for target in ("rules", "mcts"):
            exe = lib.parent / (target + (".exe" if sys.platform == "win32" else ""))
            compile_target(f"tests/native/{target}.cpp", exe)
            subprocess.run([str(exe)], check=True, env=env, timeout=180)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument(
        "--test", action="store_true", help="compile and run the native test target"
    )
    build(**vars(parser.parse_args()))
