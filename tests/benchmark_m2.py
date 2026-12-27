"""Repeatable M2 CPU comparison. Run with uv run python -m tests.benchmark_m2."""

from statistics import median

from chessalpha.bindings import Runtime


def run(game, depth, threads, lmr=False):
    with game.search(depth=depth, threads=threads, lmr=lmr) as job:
        if not job.wait(60000):
            raise TimeoutError("benchmark search")
        data = job.poll()
        assert data["state"] == "done" and data["depth"] == depth, data
        return data


def benchmark(runtime):
    for variant, depth in (("chess", 5), ("xiangqi", 4)):
        with runtime.game(variant) as g:
            run(g, 3, 8)
            for n in (1, 2, 4, 8):
                results = [run(g, depth, n) for _ in range(3)]
                nodes = median(r["nodes"] for r in results)
                ms = median(r["elapsed_ms"] for r in results)
                if n == 1:
                    reference = results[0]
                    serial_nodes, serial_ms = nodes, ms
                for r in results:
                    assert (r["score"], r["bestmove"]) == (
                        reference["score"],
                        reference["bestmove"],
                    )
                print(
                    variant,
                    depth,
                    n,
                    reference["bestmove"],
                    reference["score"],
                    nodes,
                    ms,
                    f"{nodes / serial_nodes:.2f}x",
                    f"{serial_ms / max(1, ms):.2f}x",
                    flush=True,
                )


def tactics(runtime):
    for variant, fen, target in (
        ("chess", "7k/8/5KQ1/8/8/8/8/8 w - - 0 1", "mate"),
        ("chess", "6k1/8/8/8/3q4/8/8/3R2K1 w - - 0 1", "d1d4"),
        ("xiangqi", "4k4/9/3R1R3/R8/9/9/9/9/9/3K5 w - - 0 1", "mate"),
        ("xiangqi", "5k3/9/r8/9/p8/9/9/C8/9/4K4 w - - 0 1", "a2a7"),
    ):
        with runtime.game(variant, start=fen) as g:
            for enabled in (False, True):
                r = run(g, 6 if variant == "chess" else 5, 1, enabled)
                print(
                    variant,
                    target,
                    enabled,
                    r["bestmove"],
                    r["score"],
                    r["nodes"],
                    r["reductions"],
                    flush=True,
                )
                assert r["score"] == 31999 if target == "mate" else r["bestmove"] == target


if __name__ == "__main__":
    with Runtime(threads=8) as engine:
        benchmark(engine)
        tactics(engine)
