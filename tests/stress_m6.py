"""Windows stress probe. Run with two sets of NNUE and policy weights."""

import argparse
import ctypes as c
import gc
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tests.benchmark_m6 import VARIANTS, runtime

kernel = c.WinDLL("kernel32", use_last_error=True)
psapi = c.WinDLL("psapi", use_last_error=True)
kernel.CreateToolhelp32Snapshot.restype = c.c_void_p
kernel.GetProcessHeap.restype = c.c_void_p
process = c.c_void_p(-1)


class Counters(c.Structure):
    _fields_ = [("cb", c.c_ulong), ("faults", c.c_ulong)] + [
        (k, c.c_size_t)
        for k in [
            "peak_ws",
            "ws",
            "p1",
            "p2",
            "p3",
            "p4",
            "pagefile",
            "peak_commit",
            "private",
        ]
    ]


def check(value):
    if not value:
        raise c.WinError(c.get_last_error())


def sample():
    gc.collect()
    time.sleep(0.1)
    check(kernel.HeapValidate(c.c_void_p(kernel.GetProcessHeap()), 0, None))
    snap = c.c_void_p(kernel.CreateToolhelp32Snapshot(4, 0))
    check(snap.value != process.value)
    count = 0
    try:
        item = (c.c_ulong * 7)(28)
        check(kernel.Thread32First(snap, item))
        while True:
            count += item[3] == kernel.GetCurrentProcessId()
            item[0] = 28
            if not kernel.Thread32Next(snap, item):
                if c.get_last_error() != 18:
                    raise c.WinError(c.get_last_error())
                break
    finally:
        check(kernel.CloseHandle(snap))
    handles = c.c_ulong()
    check(kernel.GetProcessHandleCount(process, c.byref(handles)))
    counters = Counters(c.sizeof(Counters))
    check(psapi.GetProcessMemoryInfo(process, c.byref(counters), counters.cb))
    return {
        "threads": count,
        "handles": handles.value,
        "private": counters.private,
        "working_set": counters.ws,
        "peak_commit": counters.peak_commit,
    }


def cycle(pool, folder, variant):
    with runtime(folder, variant, 4) as engine, engine.game(variant) as g:
        g.evaluate()
        g.policy()
        ids = []
        for _ in range(3):
            with (
                g.search(mode="hybrid", threads=2, simulations=100000) as long,
                g.search(mode="ab", threads=2, depth=3) as short,
            ):
                waiting = pool.submit(long.wait, 10000)
                time.sleep(0.005)
                long.cancel()
                if not waiting.result(timeout=15) or long.poll()["state"] != "cancelled":
                    raise RuntimeError(long.poll())
                if not short.wait(10000) or short.poll()["state"] != "done":
                    raise RuntimeError(short.poll())
                ids.append((short.poll()["model_id"], long.poll()["policy_id"]))
            with g.search(mode="puct", threads=4, simulations=10000):
                pass
        return ids[0]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("models", type=Path, nargs=2)
    cli.add_argument("--cycles", type=int, default=50)
    cli.add_argument("--warmup", type=int, default=50)
    args = cli.parse_args()
    if args.warmup < 1 or args.cycles < 1:
        cli.error("positive warmup and cycle counts required")
    check(kernel.HeapSetInformation(None, 1, None, 0))
    with ThreadPoolExecutor(max_workers=1) as pool:
        rows = []
        for i in range(-args.warmup, args.cycles):
            for variant in VARIANTS:
                ids = [cycle(pool, folder, variant) for folder in args.models]
                if any(a == b for a, b in zip(*ids)):
                    raise ValueError("supply two different weight pairs for each variant")
            rows.append(dict(cycle=i, **sample()))
            print(json.dumps(rows[-1]), flush=True)
        start, end = rows[args.warmup - 1], rows[-1]
        for field, tolerance in (("threads", 0), ("handles", 2), ("private", 64 << 20)):
            if end[field] > start[field] + tolerance:
                raise RuntimeError(field)


if __name__ == "__main__":
    main()
