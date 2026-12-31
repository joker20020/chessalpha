"""Exercise real Vue controls, Serpens permissions and WebView lifecycle."""

import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from serpens.testing import InvokeError, desktop


def exercise(t):
    def wait(expr):
        t.wait(lambda: t.js(expr), timeout=10, description=expr)

    def click(selector):
        node = "document.querySelector(" + json.dumps(selector) + ")"
        wait(f"!!{node} && !{node}.disabled")
        t.js(f"{node}.dispatchEvent(new MouseEvent('click',{{bubbles:true}}))")

    def fill(selector, text, event="input"):
        wait(f"!!document.querySelector({json.dumps(selector)})")
        t.js(f"""(() => {{
          const e = document.querySelector({json.dumps(selector)})
          e.value={json.dumps(text)}
          e.dispatchEvent(new Event('{event}',{{bubbles:true}}))
        }})()""")

    def state():
        return t.invoke(
            "studio.action", {"scope": "desktop", "action": "snapshot", "params": {}}
        )["data"]

    def move(m):
        click('[data-square="' + m[:2] + '"]')
        click('[data-square="' + m[2:] + '"]')

    def check_trace(m):
        for role, square in (("from", m[:2]), ("to", m[2:4])):
            wait(f"document.querySelector('.arena [data-last={role}]')?.dataset.square==='{square}'")
        assert t.js("document.querySelector('.arena .last-play').dataset.move") == m
        assert t.js("document.querySelectorAll('.arena .move-path').length") == 1

    def ready():
        try:
            wait("!!document.querySelector('main')")
        except TimeoutError:
            print(t.js("document.body.innerText"))
            raise

    ready()
    try:
        t.invoke("studio.action", {"scope": "wrong", "action": "snapshot", "params": {}})
        raise AssertionError("scope was not checked")
    except InvokeError as err:
        assert "PERMISSION_DENIED" in str(err)
    assert t.js("document.querySelectorAll('[data-square]').length") == 90
    assert not t.js("!!document.querySelector('.arena [data-last], .last-play')")
    if os.getenv("CHESSALPHA_XIANGQI_NNUE"):
        assert state()["model_id"].startswith("xiangqi-v1-")
        wait("document.querySelector('.analysis').textContent.includes('NNUE')")
    assert t.js(
        "document.documentElement.scrollWidth<=innerWidth && document.documentElement.scrollHeight<=innerHeight"
    )
    original = state()["fen"]
    click("#setup-position")
    click("#setup-clear")
    wait("document.querySelector('#setup-status').textContent.includes('补齐')")
    assert t.js("document.querySelector('#setup-apply').disabled")

    def drag_piece(selector, square):
        t.js(f"""(() => {{
          const tray = document.querySelector('#position-editor')
          const from = tray.querySelector('{selector}')
          const to = tray.querySelector('[data-square={square}]')
          function send(node, event) {{
            const r = node.getBoundingClientRect()
            node.dispatchEvent(new PointerEvent(event, {{
              isPrimary:true, pointerId:1, bubbles:true, clientX:r.x+r.width/2, clientY:r.y+r.height/2
            }}))
          }}
          send(from,'pointerdown')
          send(to,'pointermove')
          send(to,'pointerup')
        }})()""")

    def place_piece(piece, square):
        click("#setup-piece-" + piece)
        click("#position-editor [data-square=" + square + "]")

    drag_piece("#setup-piece-R", "a0")
    wait("document.querySelector('#setup-fen').value.includes('/R8 ')")
    drag_piece("[data-square=a0]", "b0")
    wait("document.querySelector('#setup-fen').value.includes('/1R7 ')")
    t.js("""document.querySelector('#position-editor [data-square=b0]')
        .dispatchEvent(new MouseEvent('contextmenu',{bubbles:true}))""")
    wait("document.querySelector('#setup-fen').value.startsWith('9/9/9/9/9/9/9/9/9/9 ')")
    place_piece("K", "e0")
    place_piece("k", "e9")
    wait("document.querySelector('#setup-status').textContent.includes('照面')")
    place_piece("P", "e5")
    place_piece("R", "a1")
    click("#setup-flip")
    click("#setup-move")
    click("#position-editor [data-square=a1]")
    click("#position-editor [data-square=b1]")
    click("#setup-erase")
    click("#position-editor [data-square=e5]")
    wait("document.querySelector('#setup-status').textContent.includes('照面')")
    click("#setup-undo")
    click("#setup-redo")
    click("#setup-undo")
    click("#setup-turn-b")
    custom = "4k4/9/9/9/4P4/9/9/9/1R7/4K4 b - - 0 1"
    wait("document.querySelector('#setup-fen').value===" + json.dumps(custom))
    assert state()["fen"] == original
    click("#setup-apply")
    wait("!document.querySelector('.modal') && document.querySelector('#mode').value==='manual'")
    assert state()["fen"] == custom
    move("e9d9")
    wait("document.querySelectorAll('.move').length===1")
    before_edit = state()
    click("#setup-position")
    click("#setup-clear")
    click("#setup-cancel")
    wait("!document.querySelector('.modal')")
    assert state()["fen"] == before_edit["fen"] and state()["tree"] == before_edit["tree"]
    click('[data-variant="chess"]')
    wait("document.querySelectorAll('[data-square]').length===64")
    click("#new")
    click("#edit-position")
    click("#setup-move")
    click("#position-editor [data-square=h1]")
    click("#position-editor [data-square=h3]")
    wait("document.querySelector('#setup-castle-K').disabled && !document.querySelector('#setup-castle-K').checked")
    click("#setup-undo")
    click("#setup-castle-Q")
    wait("document.querySelector('#setup-fen').value.includes(' w Kkq ')")
    click(".fen-box summary")
    fill("#setup-fen", "not a fen")
    click("#setup-read")
    wait("document.querySelector('#setup-status').textContent.includes('六个字段')")
    assert t.js("document.querySelector('#setup-apply').disabled")
    chess_fen = "7k/6Q1/5K2/8/8/8/8/8 b - - 0 1"
    fill("#setup-fen", chess_fen)
    click("#setup-read")
    wait("document.querySelector('#setup-status').textContent.includes('已终局')")
    click("#setup-apply")
    wait("!document.querySelector('.modal') && document.querySelector('main').dataset.result==='1-0'")
    assert state()["fen"] == chess_fen
    click('[data-variant="xiangqi"]')
    wait("document.querySelectorAll('[data-square]').length===90")
    assert state()["fen"] == original
    print("Board editor, both variants, draft isolation, castling, FEN and manual moves OK", flush=True)
    click("#matches")
    for i, route in enumerate(("athenan_plus", "gumbel")):
        fill(f"#match-mode-{i}", "puct", "change")
        fill(f"#match-route-{i}", route, "change")
    wait("document.querySelector('#match-sims-0').value === '24'")
    fill("#match-plies", "2")
    click("#match-start")
    wait("document.querySelector('#match-live')?.dataset.state==='done'")
    assert t.js("document.querySelector('.scoreboard').textContent.includes('Athénan+') && document.querySelector('.scoreboard').textContent.includes('Gumbel')")
    click("#match-configure")
    fill("#match-route-0", "puct", "change")
    fill("#match-budget", "time", "change")
    wait("!document.querySelector('#match-sims-0') && !!document.querySelector('#match-ms')")
    fill("#match-budget", "simulations", "change")
    wait("!document.querySelector('#match-ms') && !!document.querySelector('#match-count')")
    fill("#match-count", "12")
    click("#match-start")
    wait("document.querySelector('#match-live')?.dataset.state==='done'")
    assert t.js("document.querySelector('#match-live').innerText.includes('固定 12 次模拟')")
    click("#match-configure")
    fill("#match-budget", "both", "change")
    fill("#match-mode-1", "random", "change")
    fill("#match-seed-1", "42")
    assert not t.js("!!document.querySelector('#match-nnue-1, #match-policy-1, #match-sims-1, #match-depth-1, #match-route-1')")
    click("#match-start")
    wait("document.querySelector('#match-live')?.dataset.state==='done'")
    assert t.js("document.querySelector('.scoreboard .right').textContent.includes('随机走子') && document.querySelector('.scoreboard .right').textContent.includes('种子 42')")
    click("#match-configure")
    wait("document.querySelector('#match-seed-1')?.value==='42'")
    fill("#match-mode-0", "random", "change")
    wait("!document.querySelector('#match-ms') && !!document.querySelector('#match-plies')")
    click("#match-start")
    wait("document.querySelector('#match-live')?.dataset.state==='done'")
    assert t.js("document.querySelectorAll('.match-result').length===2")
    print("Random baseline, seed reuse and search controls OK", flush=True)
    click("#match-configure")
    fill("#match-mode-0", "fast_mcts", "change")
    wait("!!document.querySelector('#match-ms') && !!document.querySelector('#match-threads')")
    assert not t.js("!!document.querySelector('#match-nnue-0, #match-policy-0, #match-route-0, #match-depth-0, #match-sims-0, #match-seed-0')")
    wait("document.querySelector('#match-fast-0')?.value==='' && !document.querySelector('#match-fast-0').hasAttribute('max')")
    fill("#match-ms", "40")
    fill("#match-threads", "3")
    click("#match-start")
    wait("document.querySelector('#match-live')?.dataset.state==='done'")
    assert t.js("document.querySelector('.scoreboard').textContent.includes('快速 MCTS') && document.querySelector('#match-live').textContent.includes('40 ms / 步 · 3 线程')")
    click("#match-configure")
    wait("document.querySelector('#match-ms')?.value==='40' && document.querySelector('#match-threads')?.value==='3'")
    fill("#match-fast-0", "1024")
    fill("#match-mode-1", "fast_mcts", "change")
    fill("#match-fast-1", "9007199254740993")
    click("#match-start")
    wait("document.querySelector('#match-live')?.dataset.state==='done'")
    assert t.js("document.querySelector('.scoreboard').textContent.includes('1024 次模拟')")
    click("#match-configure")
    wait("document.querySelector('#match-fast-0')?.value==='1024' && document.querySelector('#match-fast-1')?.value==='9007199254740993'")
    fill("#match-fast-0", "")
    fill("#match-fast-1", "0")
    click("#match-start")
    wait("document.querySelector('#match-live')?.dataset.state==='done'")
    assert t.js("document.querySelector('.scoreboard').textContent.split('不限模拟次数').length===3")
    click("#match-configure")
    fill("#match-mode-1", "ab", "change")
    wait("!!document.querySelector('#match-ms') && !!document.querySelector('#match-depth-1')")
    print("MCTS optional budgets, large values, clearing and shared threads OK", flush=True)
    fill("#match-mode-0", "ab", "change")
    fill("#match-mode-1", "ab", "change")
    fill("#match-depth-0", "2")
    fill("#match-depth-1", "3")
    fill("#match-position", "custom", "change")
    wait("!!document.querySelector('#match-fen')")
    fill("#match-fen", "4k4/9/3R1R3/R8/9/9/9/9/9/3K5 w - - 0 1")
    click("#match-start")
    wait("document.querySelector('#match-live')?.dataset.state==='done'")
    assert t.js("document.querySelectorAll('.match-result').length") == 2
    assert t.js("document.querySelector('#match-score').innerText.includes('1 : 1')")
    assert state()["fen"] == original
    click(".match-result")
    click("#match-review")
    wait("!document.querySelector('.modal')")
    assert state()["result"] == "1-0"
    click("#new")
    click("#confirm-new")
    wait("!document.querySelector('.modal')")
    fill("#mode", "black", "change")
    print("AI match, colour reversal and replay OK", flush=True)
    click("#flip")
    click("#flip")
    click("#settings")
    fill("#engine", "ab", "change")
    click("#search-advanced")
    wait("!!document.querySelector('#search-tt_entries')")
    assert not t.js("!!document.querySelector('#search-cpuct')")
    click("#search-tt")
    wait("!document.querySelector('#search-tt_entries')")
    click("#search-reset")
    fill("#engine", "puct", "change")
    fill("#search-route", "rcas", "change")
    wait("document.querySelector('#search-rcas_gap')?.value==='100' && !document.querySelector('#search-rcas_audit')")
    fill("#search-route", "athenan_plus", "change")
    wait("!!document.querySelector('#search-policy_bonus') && !document.querySelector('#search-cpuct')")
    fill("#search-route", "puct", "change")
    fill("#engine", "hybrid", "change")
    wait("!!document.querySelector('#search-verify_top')")
    click("#search-root_verify")
    wait("!document.querySelector('#search-verify_top')")
    fill("#engine", "ab", "change")
    assert t.js("document.querySelector('#search-lmr').checked")
    fill("#search-nodes", "5000000")
    fill("#engine", "auto", "change")
    fill("#limit", "900")
    click("#apply-settings")
    wait("!document.querySelector('.modal')")
    assert state()["config"]["time_ms"] == 900
    if not os.getenv("CHESSALPHA_XIANGQI_POLICY"):
        assert state()["config"]["nodes"] == 5000000
    move("b2e2")
    wait(
        "document.querySelectorAll('.move').length===2 && document.querySelector('main').dataset.running==='false'"
    )
    assert state()["turn"] == "w"
    reply = state()["last_move"]
    check_trace(reply)
    assert t.js("!!document.querySelector('.arena .player:first-child .last-play')")
    origin = t.js("document.querySelector('[data-last=from]').getAttribute('transform')")
    click("#flip")
    check_trace(reply)
    wait("!!document.querySelector('.arena .player:last-child .last-play')")
    assert t.js("document.querySelector('[data-last=from]').getAttribute('transform')") != origin
    click("#flip")
    click("#undo")
    wait("document.querySelector('.move.current .notation')?.textContent==='b2e2'")
    wait("document.querySelectorAll('.move .grade').length===2")
    assert t.js("document.querySelector('.win-curve').innerText.includes('红方')")
    before = state()
    click("#review-settings")
    fill("#review-depth", "0")
    wait("document.querySelector('#apply-review').disabled")
    fill("#review-depth", "2")
    click("#apply-review")
    wait("!document.querySelector('.modal')")
    wait("document.querySelectorAll('.move .grade').length===2 && document.querySelector('.move').title.includes('深度 2')")
    assert state()["config"] == before["config"] and state()["fen"] == before["fen"]
    assert state()["review_id"] != before["review_id"]
    click("#review-settings")
    click("#review-reset")
    click("#apply-review")
    wait("!document.querySelector('.modal')")
    check_trace("b2e2")
    assert not t.js("!!document.querySelector('.arena .arrive')")
    click("#analyze")
    wait("!!document.querySelector('#stop')")
    click("#stop")
    wait("!!document.querySelector('#analyze')")
    assert state()["ply"] == 1
    print("Xiangqi interaction, engine reply, undo, stop, permissions OK", flush=True)

    fill("#mode", "manual", "change")
    click("#new")
    fill("#fen", "4k4/9/3R1R3/R8/9/9/9/9/9/3K5 w - - 0 1")
    click("#confirm-new")
    wait("!document.querySelector('.modal')")
    move("a6a8")
    wait("document.querySelector('main').dataset.result==='1-0'")
    for variant in ("xiangqi", "chess"):
        if variant == "chess":
            click('[data-variant="chess"]')
            wait("document.querySelectorAll('[data-square]').length===64")
            for i, m in enumerate(["f2f3", "e7e5", "g2g4", "d8h4"], 1):
                move(m)
                wait(f"document.querySelectorAll('.move').length==={i}")
            wait("document.querySelector('main').dataset.result==='0-1'")
        final = state()
        check_trace(final["last_move"])
        wait("!!document.querySelector('.move.current .grade.best')")
        if variant == "chess":
            assert t.js("document.querySelector('.move .grade.blunder').textContent") == "臭棋"
            assert t.js("document.querySelector('.win-curve strong').textContent") == "0.0%"
            t.js("""(() => {
              const plot = document.querySelector('.win-curve .plot')
              const rect = plot.getBoundingClientRect()
              plot.dispatchEvent(new MouseEvent('click', {clientX: rect.left + rect.width/2}))
            })()""")
            wait("document.querySelector('.move.current .notation')?.textContent==='e7e5'")
            click("#last")
            wait("document.querySelector('#last').disabled")
        else:
            assert t.js("document.querySelector('.win-curve strong').textContent") == "100.0%"
        click("#save")
        fill("#title", variant)
        click("#confirm-save")
        wait("!document.querySelector('.modal')")
        click("#first")
        wait("document.querySelector('#first').disabled")
        assert not t.js("!!document.querySelector('.arena [data-last], .last-play')")
        click("#last")
        wait("document.querySelector('#last').disabled")
        assert state()["fen"] == final["fen"]
        check_trace(final["last_move"])
        click("#library")
        if variant == "chess":
            wait("!!document.querySelector('#record-query')")
            fill("#record-query", "chess")
            click(".edit-record")
            fill("#record-note", "复盘测试")
            click("#record-edit-save")
            wait("document.querySelector('.record').textContent.includes('复盘测试')")
            click(".star-record")
            wait("document.querySelector('.star-record').getAttribute('aria-pressed')==='true'")
            click(".trash-record")
            wait("!document.querySelector('.record')")
            click("#library-trash")
            click(".restore-record")
            wait("!document.querySelector('.restore-record')")
            click(".books .bar button")
            wait("!!document.querySelector('.record:not(:disabled)')")
            fill("#record-query", "chess")
        click(".record")
        wait("!document.querySelector('.modal')")
        assert state()["fen"] == final["fen"]
        print(variant, "finished, replayed and restored", flush=True)
    click("#first")
    wait("document.querySelector('#first').disabled")
    move("e2e4")
    wait("document.querySelector('.move.current .notation')?.textContent==='e2e4'")
    click("#undo")
    wait("document.querySelectorAll('.branches button').length===2")
    wait("document.querySelectorAll('.move .grade').length===1")
    click("#last")
    wait("document.querySelector('.move.current .notation')?.textContent==='e2e4'")
    click("#first")
    wait("document.querySelector('#first').disabled")
    click("#library")
    click("#exchange")
    assert len(json.loads(t.js("document.querySelector('#json').value"))["moves"]) == 5
    click("#import")
    wait("!document.querySelector('.modal')")
    assert len(state()["tree"]) == 6
    click("#analyze")
    wait("/[a-h][1-8][a-h][1-8]/.test(document.querySelector('#pv').textContent)")
    wait("!!document.querySelector('#analyze')")
    if os.getenv("CHESSALPHA_CHESS_POLICY"):
        report = state()["analysis"]
        assert (
            report["mode"] == "hybrid"
            and report["simulations"] > 0
            and report["in_flight"] == 0
        )
        assert report["effective_batch"] > 0 and report["d_reason"]
        wait("document.querySelector('#tree-stats')?.textContent.includes('模拟')")
        print("Hybrid analysis", report["simulations"], report["d_reason"], flush=True)
    else:
        assert state()["analysis"]["depth"] > 0
    assert state()["analysis"]["model_id"] == state()["model_id"]
    if os.getenv("CHESSALPHA_CHESS_NNUE"):
        assert state()["model_id"].startswith("chess-v1-")
    click("#settings")
    fill("#engine", "puct", "change")
    click("#search-advanced")
    wait("!!document.querySelector('#search-virtual_loss') && !document.querySelector('#search-tt')")
    fill("#search-virtual_loss", "1.75")
    fill("#bootstrap", "true", "change")
    fill("#simulations", "32")
    click("#apply-settings")
    wait("!document.querySelector('.modal')")
    click("#analyze")
    wait("document.querySelector('#tree-stats')?.textContent.includes('模拟 32')")
    assert state()["analysis"]["mode"] == "puct"
    assert state()["analysis"]["policy_id"] == "bootstrap"
    assert state()["analysis"]["config"]["virtual_loss"] == 1.75
    wait("document.querySelector('.move')?.title.includes('PUCT')")
    assert t.js("document.querySelector('.move').title.includes('无权重引导')")
    original = state()
    click("#review-settings")
    wait("!!document.querySelector('#search-route')")
    fill("#search-route", "gumbel", "change")
    fill("#simulations", "16")
    click("#apply-settings")
    wait("document.querySelector('.move')?.title.includes('Gumbel')")
    assert state()["review_id"] != original["review_id"]
    assert state()["fen"] == original["fen"]
    assert t.js("document.querySelector('.win-curve .caption').title.includes('Gumbel')")
    print("PUCT and Gumbel review switch OK", flush=True)
    assert t.js(
        "document.querySelector('nav').getBoundingClientRect().right<=document.querySelector('header .tools').getBoundingClientRect().left"
    )
    # A long CLI run can also carry up to 1024 starting positions.
    from chessalpha.training import league, registry
    home = t.app.state["studio"].trainer.root / "xiangqi"
    uid = league.create(home, "rounds", rounds=1024, bootstrap=True,
                        starts=["rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1"] * 1024)
    folder = league.job_dir(home, uid)
    for n in range(1, 207):
        registry.write(folder / str(n) / "result.json", {
            "round": n, "rows": 512, "replay_sources": [str(i) for i in range(1, n + 1)],
        })
    click("#training-history")
    wait("!!document.querySelector('#manage-job.on')")
    wait("!document.querySelector('#history-variant').disabled")
    fill("#history-variant", "xiangqi", "change")
    wait(
        "document.querySelector('#history-variant').value==='xiangqi'&&!document.querySelector('#history-variant').disabled"
    )
    click(".manager .entry")
    wait("!!document.querySelector('#round-page') || !!document.querySelector('.manager .error')")
    assert not t.js("document.querySelector('.manager > .error')?.textContent || ''"), t.js("document.querySelector('.manager').innerText")
    first_round = "document.querySelector('.manager tbody td')?.textContent"
    wait(first_round + "==='206'")
    assert t.js("JSON.parse(document.querySelector('.manager pre').textContent).options.starts.length") == 1024
    click("#round-next")
    wait(first_round + "==='186'")
    click("#round-prev")
    wait(first_round + "==='206'")
    fill("#round-page", "11", "change")
    wait("document.querySelector('.manager tbody tr:last-child td')?.textContent==='1'")
    assert t.js("document.querySelector('#round-next').disabled")
    click("#manage-back")
    print("Long training history and page navigation OK", flush=True)
    for _ in range(51):
        key = league.create(home, "generate", bootstrap=True)
        registry.write(league.job_dir(home, key) / "status.json", {"kind": "generate", "state": "done", "uid": key})
    click("#manage-refresh")
    wait("document.querySelectorAll('.manager .entry').length===12")
    fill(".manager input[type=search]", "生成棋谱")
    click("#batch-page")
    wait("document.querySelector('#batch-count')?.textContent.includes('12')")
    click("#manage-next")
    click(".batch-check")
    wait("document.querySelector('#batch-count')?.textContent.includes('13')")
    fill(".manager input[type=search]", "")
    wait("!document.querySelector('#batch-trash')")
    fill(".manager input[type=search]", "生成棋谱")
    click("#batch-all")
    click("#batch-note")
    fill("#batch-text", "批量备注")
    click("#batch-confirm")
    wait("document.querySelector('#batch-result')?.textContent.includes('成功 51')")
    fill(".manager input[type=search]", "批量备注")
    click("#batch-all")
    click("#batch-trash")
    click("#batch-cancel")
    assert t.js("document.querySelectorAll('.manager .entry').length===12")
    click("#batch-trash")
    click("#batch-confirm")
    wait("!document.querySelector('.manager .entry')")
    click("#manage-trash")
    click(".batch-check")
    click("#batch-restore")
    wait("document.querySelector('#batch-result')?.textContent.includes('成功 1')")
    click("#batch-all")
    click("#batch-purge")
    wait("document.querySelector('#batch-prompt')?.textContent.includes('无法撤销')")
    click("#batch-confirm")
    wait("document.querySelector('#batch-result')?.textContent.includes('成功 50')")
    assert not t.js("!!document.querySelector('.manager .entry')")
    print("Batch paging, filtering, notes, trash, restore and purge OK", flush=True)
    fill("#history-variant", "chess", "change")
    wait(
        "document.querySelector('#history-variant').value==='chess'&&!document.querySelector('#history-variant').disabled"
    )
    click("#return-training")
    trainer = t.app.state["studio"].trainer
    original_dispatch = trainer.dispatch
    versions = [dict(key=f"{n:032x}-{n}", id=f"sample-{n}", name=f"模型 {n:02d}",
                     kind="policy" if n > 3 else "nnue", created=n, imported=n == 1,
                     algorithm="athenan_plus" if n == 7 else None)
                for n in range(16, 0, -1)]

    def with_models(action, params):
        response = original_dispatch(action, params)
        if action == "status":
            response["versions"] = versions.copy()
            response["selected"] = dict(policy=versions[9]["key"], nnue=versions[-1]["key"])
        return response

    with patch.object(trainer, "dispatch", with_models):
        wait("document.querySelector('.version')?.textContent.includes('模型 16')")
        assert t.js("document.querySelectorAll('.version').length===6")
        fill("#models-size", "12", "change")
        wait("document.querySelectorAll('.version').length===12")
        fill("#models-size", "6", "change")
        fill("#models-query", "sample-15")
        wait("document.querySelectorAll('.version').length===1 && document.querySelector('.version').textContent.includes('模型 15')")
        fill("#models-query", "")
        click("#models-policy")
        fill("#models-page", "3", "change")
        wait("document.querySelectorAll('.version').length===1 && document.querySelector('.version').textContent.includes('模型 04')")
        versions.pop(12)
        wait("document.querySelector('#models-page')?.value==='2' && document.querySelectorAll('.version').length===6")
        click("#models-prev")
        click("#models-next")
        fill("#models-query", "athenan_plus")
        wait("document.querySelectorAll('.version').length===1 && !!document.querySelector('.unselect-model')")
        fill("#models-query", "")
        click("#models-nnue")
        wait("document.querySelectorAll('.version[data-kind=nnue]').length===3")
        click("#models-selected")
        wait("document.querySelectorAll('.unselect-model').length===2")
        fill("#models-source", "imported", "change")
        wait("document.querySelectorAll('.version').length===1 && document.querySelector('.version').textContent.includes('模型 01')")
        fill("#models-query", "no match")
        click("#models-reset")
        wait("document.querySelectorAll('.version').length===6 && document.querySelector('#models-page').value==='1'")
        assert t.js("document.querySelector('.lab').scrollWidth <= document.querySelector('.lab').clientWidth + 2")
    wait("!document.querySelector('.version')")
    print("Model categories, search, active versions and page clamping OK", flush=True)
    device = os.getenv("CHESSALPHA_TEST_DEVICE")
    if device == "missing":
        wait("!!document.querySelector('#train-install:not(:disabled)')")
        assert not t.js("!!document.querySelector('#train-start')")
        wait("!!document.querySelector('#add-model:not(:disabled)')")
    else:
        wait("!!document.querySelector('#train-start:not(:disabled)')")
        assert t.js("!!document.querySelector('#model-file')")
        # A tiny real job can finish between polls. Hold each progress snapshot until rendered.
        trainer = t.app.state["studio"].trainer
        dispatch = trainer.dispatch
        snapshot = dict(
            kind="nnue", state="running", phase="train", round=1, epoch=1, epochs=2,
            seen=4, train_rows=8, valid_seen=0, valid_rows=2, steps=2, update_target=8,
        )

        def with_progress(action, params):
            response = dispatch(action, params)
            if action == "status":
                response["job"] = snapshot.copy()
                response["datasets"].append(dict(
                    id="test-shard", name="仅胜负", games=2400, rows=200000,
                    known=200000, shard=True, teacher_depth=0,
                ))
            return response

        with patch.object(trainer, "dispatch", with_progress):
            wait("document.querySelector('#train-job progress')?.position===0.2")
            assert "20.0%" in t.js("document.querySelector('#nnue-progress').textContent")
            snapshot.update(phase="validate", seen=8, valid_seen=1, steps=4)
            wait("document.querySelector('#train-job progress')?.position===0.45")
            assert "本遍验证" in t.js("document.querySelector('#nnue-progress').textContent")
            snapshot.update(phase="train", seen=0, valid_seen=0, epoch=2)
            wait("document.querySelector('#train-job progress')?.position===0.5")
            old_source = t.js("document.querySelector('#train-source').value")
            fill("#train-source", "test-shard", "change")
            wait("document.querySelector('.dataset')?.textContent.includes('无教师评分')")
            assert not t.js("!!document.querySelector('#param-beta')")
            click("#relabel")
            wait("document.querySelector('#label-depth')?.value==='4'")
            assert t.js("document.querySelector('#label-beta').value") == "0.85"
            fill("#label-games", "0")
            fill("#train-source", old_source, "change")
        wait("!document.querySelector('#nnue-progress')")
        source = t.js("document.querySelector('#train-source').value")
        assert not t.js("!!document.querySelector('#dataset-drop')")
        click("#add-dataset")
        wait("!!document.querySelector('#dataset-drop') && !document.querySelector('#train-source')")
        assert t.js("document.querySelector('#train-start').disabled")
        fill("#import-limit", "128", "change")
        click("#cancel-import")
        wait("document.querySelector('#train-source')?.value===" + json.dumps(source))
        click("#add-dataset")
        original_variant = t.js("document.querySelector('#train-variant').value")
        fill("#train-variant", "xiangqi", "change")
        click("#task-policy")
        click("#param-rcas_heads")
        wait("document.querySelector('#param-rcas_heads')?.checked")
        click("#task-rounds")
        click("#route-rcas")
        click("#route-preset")
        wait("document.querySelector('#param-rcas_heads')?.checked")
        fill("#train-variant", original_variant, "change")
        wait("!!document.querySelector('#resnet-basic:not(:disabled)')")
        assert t.js("document.querySelector('#resnet-basic')?.getAttribute('aria-pressed')==='true'")
        assert not t.js("!!document.querySelector('#param-se_ratio')")
        click("#resnet-se")
        wait("document.querySelector('#param-se_ratio')?.value==='8'")
        fill("#param-se_ratio", "0")
        wait("document.querySelector('.lab .error')?.textContent.includes('SE 压缩比')")
        fill("#param-se_ratio", "4")
        click("#resnet-basic")
        click("#resnet-se")
        wait("document.querySelector('#param-se_ratio')?.value==='4'")
        click("#px0-preset")
        wait("document.querySelector('#param-se_ratio')?.value==='8'")
        wait("document.querySelector('#param-wdl')?.checked && document.querySelector('#param-compact_policy')?.checked")
        fill("#selfplay-eval", "pure", "change")
        wait("!document.querySelector('#param-ab_nodes') && !!document.querySelector('#param-q_ratio')")
        fill("#selfplay-eval", "classical", "change")
        wait("!!document.querySelector('#param-ab_nodes')")
        assert not t.js("!!document.querySelector('#dataset-drop')")
        click("#advanced")
        wait("!!document.querySelector('#param-mirror')")
        if device != "cpu":
            click("#parallel-auto")
            wait("document.querySelector('#param-inference_gpus').value==='0' && document.querySelector('#param-train_gpus').value==='1'")
            assert t.js("document.querySelector('#param-actor_learner').checked")
            click("#parallel-single")
            wait("!document.querySelector('#param-actor_learner').checked && document.querySelector('#param-inference_gpus').value==='1'")
            fill("#train-device", "auto", "change")
            fill("#param-inference_gpu", "-1")
        assert t.js("document.querySelector('#param-adaptive_warmup').checked")
        click("#train-skip-eval")
        wait("!document.querySelector('#param-pairs') && !document.querySelector('#param-eval_verify')")
        assert t.js("!!document.querySelector('#param-inference_gpu')")
        click("#train-skip-eval")
        wait("!!document.querySelector('#param-pairs')")
        fill("#param-eval_budget", "time", "change")
        wait("!document.querySelector('#param-eval_simulations') && !!document.querySelector('#param-eval_ms')")
        fill("#param-eval_budget", "simulations", "change")
        wait("!!document.querySelector('#param-eval_simulations') && !document.querySelector('#param-eval_ms')")
        fill("#param-eval_budget", "both", "change")
        for key, large in (("batch", 2048), ("policy_channels", 64), ("se_ratio", 128),
                           ("model_blocks", 48), ("min_pairs", 4)):
            field = "#param-" + key
            original = t.js(f"document.querySelector('{field}').value")
            fill(field, str(large))
            assert t.js(f"document.querySelector('{field}').validity.valid"), key
            fill(field, original)
        fill("#param-model_channels", "16")
        fill("#param-model_blocks", "2")
        wait("document.querySelector('#network-summary')?.textContent.includes('16 通道 · 2 块')")
        for route, count in (("gumbel", 128), ("athenan", 16), ("rcas", 24), ("athenan_plus", 24)):
            click("#route-" + route)
            click("#route-preset")
            wait(f"document.querySelector('#train-sims').value==='{count}'")
            if route == "gumbel":
                wait("!!document.querySelector('#param-rgsc') && !document.querySelector('#param-rgsc_probability')")
                click("#param-rgsc")
                wait("document.querySelector('#param-rgsc_probability')?.value==='0.5' && document.querySelector('#param-rgsc_temperature')?.value==='0.1'")
            else:
                assert not t.js("!!document.querySelector('#param-rgsc')")
            if route == "rcas":
                wait("document.querySelector('#param-rcas_target')?.value==='0.25' && document.querySelector('#initial-policy').value===''")
            assert t.js("document.querySelector('#selfplay-eval').disabled")
            assert not t.js("!!document.querySelector('#param-cpuct')")
        assert t.js("document.querySelector('#param-dual_mode').value==='parallel'")
        fill("#param-dual_mode", "ubfm", "change")
        wait("!document.querySelector('#param-descent_ratio')")
        assert t.js("document.querySelector('#param-policy_bonus').parentElement.title.includes('优先级')")
        fill("#preset-list", "px0-1", "change")
        click("#load-preset")
        wait("document.querySelector('#initial-policy').value==='scratch' && document.querySelector('#selfplay-eval').value==='pure'")
        assert t.js("document.querySelector('#train-rounds').value==='32' && document.querySelector('#train-skip-eval').checked")
        if device == "cpu":
            assert t.js("document.querySelector('#train-device').value==='cpu' && document.querySelector('#param-inference_gpu').value==='-1'")
        else:
            assert t.js("document.querySelector('#param-actor_learner').checked && document.querySelector('#param-inference_gpus').value==='0'")
            assert t.js("document.querySelector('#param-train_gpus').value==='1' && document.querySelector('.presets').textContent.includes('全卡采样')")
            click("#parallel-single")
            wait("!document.querySelector('#param-actor_learner').checked")
        for key, expected in (("keep_checkpoints", "2"), ("keep_models", "2"), ("keep_model_every", "10")):
            assert t.js(f"document.querySelector('#param-{key}').value==='{expected}'")
        assert t.js("document.querySelector('#param-auto_prune_models').checked && document.querySelector('#param-keep_best_model').checked")
        click("#param-auto_prune_models")
        wait("document.querySelector('.lab').textContent.includes('自动清理已关闭')")
        click("#param-auto_prune_models")
        fill("#preset-list", "px0-2", "change")
        click("#load-preset")
        wait("document.querySelector('#train-start').disabled && document.querySelector('.lab .error')?.textContent.includes('上一阶段')")
        assert t.js("document.querySelector('#initial-policy').value==='' && document.querySelector('#train-sims').value==='192'")
        if device != "cpu":
            assert t.js("document.querySelector('#param-actor_learner').checked && document.querySelector('#param-inference_gpus').value==='0'")
        fill("#preset-list", "px0-1", "change")
        click("#load-preset")
        fill("#selfplay-eval", "classical", "change")
        fill("#param-se_ratio", "16")
        fill("#preset-name", "基础评估起步")
        click("#save-preset")
        wait("document.querySelector('#preset-list').selectedOptions[0]?.textContent==='基础评估起步'")
        fill("#selfplay-eval", "pure", "change")
        click("#resnet-basic")
        click("#load-preset")
        wait("document.querySelector('#selfplay-eval').value==='classical'")
        wait("document.querySelector('#param-se_ratio')?.value==='16'")
        stage_name = t.js("document.querySelector('#preset-list option[value=px0-1]').textContent")
        fill("#preset-name", stage_name)
        click("#save-preset")
        wait("document.querySelector('#preset-list').selectedOptions[0]?.textContent===" + json.dumps(stage_name))
        assert t.js("!!document.querySelector('#preset-list option[value=px0-1]')")
        if not device:
            with patch.object(type(trainer), "component", "cpu"):
                wait("document.querySelector('#preset-list optgroup')?.label==='Px0 · CPU'")
                fill("#preset-list", "px0-1", "change")
                click("#load-preset")
                wait("document.querySelector('#train-device').value==='cpu' && document.querySelector('#param-inference_gpu').value==='-1'")
                assert not t.js("document.querySelector('#param-actor_learner').checked")
            wait("!!document.querySelector('#parallel-auto')")
        click("#quick-preset")
        wait("!document.querySelector('#param-actor_learner').checked && document.querySelector('#param-inference_gpus').value==='1'")
        click("#advanced")
        click("#task-nnue")
        wait("!!document.querySelector('#train-source') && !document.querySelector('#dataset-drop')")
    if os.getenv("CHESSALPHA_TEST_TRAINING"):

        def finished():
            t.wait(
                lambda: t.js(
                    "['done','failed'].includes(document.querySelector('#train-job')?.dataset.state)"
                ),
                timeout=90,
                description="training worker",
            )
            if t.js("document.querySelector('#train-job').dataset.state") != "done":
                raise AssertionError(t.js("document.querySelector('.lab').innerText"))
            wait("!!document.querySelector('#train-start')")

        click("#task-generate")
        fill("#train-sims", "4")
        fill("#train-plies", "8")
        click("#train-bootstrap")
        click("#train-start")
        click("#train-stop")
        wait("!!document.querySelector('#train-resume')")
        click("#train-resume")
        finished()
        click("#task-policy")
        fill("#train-source", "replay", "change")
        click("#advanced")
        for parameter in ("wdl", "moves_left"):
            if not t.js(f"document.querySelector('#param-{parameter}').checked"):
                click("#param-" + parameter)
        fill("#eval-plies", "4")
        fill("#param-updates_per_round", "5")
        fill("#param-batch", "7")
        fill("#param-warmup_steps", "2")
        fill("#param-save_every", "2")
        fill("#param-keep_checkpoints", "2")
        fill("#param-inference_batch", "3")
        fill("#param-q_depth", "5")
        fill("#preset-name", "五次更新")
        click("#save-preset")
        wait("document.querySelector('#preset-list').value!==''")
        first = t.js("document.querySelector('#preset-list').value")
        fill("#param-updates_per_round", "8")
        fill("#preset-name", "八次更新")
        click("#save-preset")
        wait("document.querySelector('#preset-list').options.length===2")
        fill("#preset-name", "备用")
        click("#rename-preset")
        wait("document.querySelector('#preset-list').selectedOptions[0].textContent==='备用'")
        click("#delete-preset")
        click("#preset-confirm")
        wait("document.querySelector('#preset-list').value===" + json.dumps(first))
        click("#load-preset")
        assert t.js("document.querySelector('#param-updates_per_round').value") == "5"
        fill("#train-device", device or "cpu", "change")
        if device:
            fill("#param-updates_per_round", "100")
            fill("#param-save_every", "10")
        click("#train-start")
        wait("!!document.querySelector('#train-stop')")
        old = state()["version"]
        t.js("setTimeout(()=>location.reload(),50)")
        t.wait(
            lambda: t.app.state["studio"].version > old,
            description="reload with training",
        )
        ready()
        click("#training-history")
        wait("!!document.querySelector('.manager .entry')")
        click("#return-training")
        if device:
            t.wait(
                lambda: t.js("!!document.querySelector('#train-updates')"),
                timeout=50,
                description="first optimizer update",
            )
            click("#train-stop")
            wait("!!document.querySelector('#train-resume')")
            job = t.app.state["studio"].trainer.folder
            saved = json.loads((job / "status.json").read_text(encoding="utf8"))
            assert saved["state"] == "cancelled" and 0 < saved["steps"] < 100, saved
            assert saved["device"] == device, saved
            print(device, "interrupted at", saved["steps"], flush=True)
            click("#train-resume")
        finished()
        expected = "100 / 100" if device else "5 / 5"
        assert expected in t.js("document.querySelector('#train-updates').textContent")
        click("#test-checkpoint")
        wait("document.querySelector('#match-policy-0')?.value.startsWith('pt:')")
        fill("#inference-device", "gpu", "change")
        wait("document.querySelector('#inference-gpu')?.value==='0' && !!document.querySelector('#inference-batch')")
        fill("#inference-device", "cpu", "change")
        assert t.js("document.querySelector('#match-mode-0').value === 'puct'")
        click("#match-refresh")
        fill("#match-plies", "4")
        fill("#match-sims-0", "4")
        click("#match-start")
        t.wait(lambda: t.js("document.querySelector('#match-live')?.dataset.state==='done'"),
               timeout=45, description="checkpoint conversion and match")
        wait("document.querySelector('#match-live .network-prediction')?.textContent.includes('预计剩余')")
        assert not state()["versions"]["chess"]["policy"]
        click(".modal .icon")
        click("#training")
        click(".test-model")
        wait("!!document.querySelector('#match-policy-0')?.value")
        assert not t.js("document.querySelector('#match-policy-0').value.startsWith('pt:')")
        click(".modal .icon")
        click("#training")
        print("Checkpoint and candidate test without selection OK", flush=True)
        click("#data-manager")
        click(".manager .entry")
        wait("!!document.querySelector('.manager tbody tr')")
        click("#manage-edit")
        fill("#manage-name", "策略实验")
        click("#manage-save")
        wait("document.querySelector('.manager .entry')?.textContent.includes('策略实验')")
        click("#manage-model")
        click(".manager .entry")
        click("#manage-edit")
        wait("document.querySelector('#manage-name').value===''")
        fill("#manage-name", "测试策略")
        click("#manage-save")
        wait("document.querySelector('.manager .entry')?.textContent.includes('测试策略')")
        click(".manager .entry")
        click(".export-model")
        wait("document.querySelector('.export-path')?.textContent.includes('.onnx')")
        click("#manage-back")
        click("#return-training")
        click(".use-model")
        wait("!!document.querySelector('.version span')")
        assert not state()["versions"]["chess"]["policy"]
        click("#task-policy")
        wait("document.querySelector('#resnet-basic')?.disabled && document.querySelector('#resnet-se')?.disabled")
        click("#param-fresh_policy")
        click("#resnet-se")
        wait("document.querySelector('#param-se_ratio')?.value==='8'")
        click("#param-fresh_policy")
        wait("document.querySelector('#resnet-basic')?.disabled && !document.querySelector('#param-se_ratio')")
        click("#task-nnue")
        # Send a real File through the webview's file input and the chunked IPC bridge.
        wait("document.querySelector('#nnue-summary')?.textContent.includes('512 → 32 → 1')")
        click("#edit-nnue")
        wait("!!document.querySelector('details.advanced[open] #param-nnue_width')")
        click("#nnue-pika")
        wait("document.querySelector('#param-nnue_width').value==='512'")
        click("#pika-1024")
        click("#nnue-basic")
        wait("document.querySelector('#nnue-summary')?.textContent.includes('512 → 32 → 1')")
        click("#nnue-pika")
        wait("document.querySelector('#param-nnue_heads')?.value==='16'")
        fill("#param-nnue_width", "127")
        wait("document.querySelector('.lab .error')?.textContent.includes('偶数')")
        click("#pika-256")
        wait("document.querySelector('#param-nnue_heads')?.value==='4'")
        click("#param-nnue_qat")
        fill("#param-nnue_width", "128")
        fill("#param-nnue_hidden", "48")
        fill("#param-nnue_hidden2", "16")
        wait("document.querySelector('#nnue-summary')?.textContent.includes('128 → 48 → 16 → 1')")
        click("#advanced")
        click("#add-dataset")
        wait("document.querySelector('#import-limit')?.value==='0'")
        pgn = '[Result "0-1"]\n\n1. f3 e5 2. g4 Qh4# 0-1\n'
        archive = Path(__file__).resolve().parents[1] / "runs/real/lichess.pgn"
        if archive.exists():
            with archive.open(encoding="utf8") as f:
                pgn = "[Event".join(f.read(500000).split("[Event")[:280])
        t.js(
            """(()=>{const d=new DataTransfer()
            d.items.add(new File(["""
            + json.dumps(pgn)
            + """],"实战测试.pgn"))
            const f=document.querySelector('#dataset-file')
            f.files=d.files
            f.dispatchEvent(new Event("change",{bubbles:true}))})()"""
        )
        t.wait(
            lambda: t.js(
                "document.querySelector('#train-job')?.textContent.includes('棋谱导入')||!!document.querySelector('.lab .error')"
            ),
            timeout=40,
            description="import job",
        )
        if t.js("!!document.querySelector('.lab .error')"):
            raise AssertionError(t.js("document.querySelector('.lab .error').innerText"))
        finished()
        wait(
            "document.querySelector('#train-source')?.selectedOptions[0].textContent.includes('实战测试')"
        )
        assert not t.js("!!document.querySelector('#dataset-drop')")
        assert t.js(
            "document.querySelector('.lab').scrollWidth<=document.querySelector('.lab').clientWidth+2"
        )
        click("#train-start")
        wait("!!document.querySelector('#train-stop')")
        finished()
        assert t.js("document.querySelector('#train-updates').textContent.includes('已更新')")
        if device:
            job = t.app.state["studio"].trainer.folder
            assert (
                json.loads((job / "status.json").read_text(encoding="utf8"))["device"] == device
            )
        click(".use-model")
        wait("document.querySelectorAll('.version span').length===2")
        wait("document.querySelector('.version[data-kind=nnue]')?.textContent.includes('128 → 48 → 16 → 1')")
        assert "Pikafish" in t.js("document.querySelector('.version[data-kind=nnue]').innerText")
        click(".version[data-kind=nnue] .export-model")
        wait("document.querySelector('.export-path')?.textContent.includes('.nnue')")
        copies = Path(os.environ["CHESSALPHA_DATA"]) / "exports/chess"
        assert {p.suffix for p in copies.iterdir()} == {".nnue", ".onnx"}
        click(".modal .icon")
        click("#new")
        click("#confirm-new")
        wait("!document.querySelector('.modal')")
        selected = state()["versions"]["chess"]
        assert all(selected.values())
        catalog = t.invoke(
            "studio.action",
            {
                "scope": "desktop",
                "action": "training.status",
                "params": {"variant": "chess"},
            },
        )["data"]
        ids = {v["key"]: v["id"] for v in catalog["versions"]}
        click("#settings")
        fill("#engine", "auto", "change")
        wait("document.querySelector('#search-policy')?.selectedOptions[0]?.textContent.includes('剩余步数')")
        assert t.js("document.querySelector('#search-policy').selectedOptions[0].textContent.includes('测试策略')")
        wait("document.querySelector('#search-nnue optgroup')?.label.includes('NNUE')")
        wait("document.querySelector('#search-nnue')?.selectedOptions[0]?.textContent.includes('128→48→16')")
        assert t.js("document.querySelector('#search-nnue').selectedOptions[0].textContent.includes('已选用')")
        assert t.js("document.querySelector('#search-policy').closest('.model-select').innerText.includes('WDL')")
        click("#search-advanced")
        fill("#search-moves_left_bonus", "0.04")
        fill("#search-draw_bias", "-0.1")
        click("#apply-settings")
        wait("!document.querySelector('.modal')")
        click("#analyze")
        wait("!!document.querySelector('#analyze') && !!document.querySelector('#tree-stats')")
        report = state()["analysis"]
        assert (
            report["policy_id"] == ids[selected["policy"]]
            and report["model_id"] == ids[selected["nnue"]]
        )
        assert report["mode"] == "hybrid"
        assert report["nnue_backend"].startswith("int8-")
        wait("document.querySelector('.analysis .network-prediction')?.textContent.includes('预计剩余')")
        assert len(report["wdl"]) == 3 and report["moves_left"] > 0
        assert report["plan"]["fusion"]["tree"]["draw_bias"] == -.1
        assert report["plan"]["fusion"]["tree"]["moves_left_bonus"] == .04
        click(".analysis .searched summary")
        assert "预计剩余" in t.js("document.querySelector('.analysis .searched').innerText")
        wait("document.querySelector('#nnue-details summary')?.textContent.includes('INT8')")
        click("#nnue-details summary")
        assert "PSQT" in t.js("document.querySelector('#nnue-details').innerText")
        click("#settings")
        fill("#engine", "ab", "change")
        wait("!!document.querySelector('#search-nnue')")
        assert t.js("document.querySelector('#search-nnue').value") == selected["nnue"]
        fill("#search-nnue", "classical", "change")
        click("#apply-settings")
        wait("!document.querySelector('.modal')")
        assert state()["model_id"] == "classical-v1"
        click("#review-settings")
        wait("document.querySelector('#review-nnue').options.length>=2")
        assert t.js("document.querySelector('#review-nnue optgroup option').textContent.includes('Pikafish')")
        fill("#review-nnue", selected["nnue"], "change")
        click("#review-int8")
        fill("#review-depth", "1")
        click("#apply-review")
        wait("!document.querySelector('.modal')")
        assert state()["review_config"]["nnue"] == selected["nnue"]
        assert not state()["review_config"]["nnue_int8"]
        assert state()["model_id"] == "classical-v1"
        click("#settings")
        wait("document.querySelector('#search-nnue').options.length>=2")
        fill("#search-nnue", selected["nnue"], "change")
        click("#search-advanced")
        click("#search-nnue_int8")
        click("#apply-settings")
        wait("!document.querySelector('.modal')")
        assert state()["model_id"] == ids[selected["nnue"]]
        click("#analyze")
        wait("!!document.querySelector('#analyze') && !document.querySelector('#tree-stats')")
        assert state()["analysis"]["model_id"] == ids[selected["nnue"]]
        assert state()["analysis"]["nnue_backend"] == "fp32"
        wait("document.querySelector('#nnue-details summary')?.textContent.includes('FP32')")
        click("#training")
        assert not t.js("!!document.querySelector('#train-rollback')")
        click(".version[data-kind='nnue'] .unselect-model")
        wait("document.querySelectorAll('.version span').length===1")
        assert t.js("!!document.querySelector('.version[data-kind=policy] .unselect-model')")
        assert all(state()["versions"]["chess"].values())
        click(".version[data-kind='nnue'] .use-model")
        wait("document.querySelectorAll('.version span').length===2")
        click("#data-manager")
        click("#manage-model")
        click("#catalog-nnue")
        wait("document.querySelectorAll('.manager .entry').length===1")
        click("#batch-page")
        click("#catalog-policy")
        wait("!document.querySelector('#batch-count') && document.querySelector('.entry')?.textContent.includes('策略与价值')")
        click("#catalog-all")
        wait("document.querySelectorAll('.manager .entry').length===2")
        click(".delete-model")
        wait("document.querySelector('#model-trash-confirm')?.textContent.includes('取消选用')")
        click("#cancel-model-trash")
        click("#manage-trash-item")
        click("#confirm-model-trash")
        wait("document.querySelectorAll('.manager .entry').length===1")
        click("#manage-trash")
        click(".manager .entry")
        click(".restore-item")
        wait("!document.querySelector('.manager .entry') && !document.querySelector('.restore-item')")
        click("#manage-model")
        wait("document.querySelectorAll('.manager .entry').length===2")
        click("#batch-page")
        click("#batch-export")
        wait("document.querySelector('#batch-result')?.textContent.includes('成功 2')")
        click("#batch-page")
        click("#batch-trash")
        click("#batch-confirm")
        wait("document.querySelector('#batch-result')?.textContent.includes('成功 1 项 · 未处理 1 项')")
        assert t.js("document.querySelector('.batch-check').checked && document.querySelector('.entry').textContent.includes('已选用')")
        click("#manage-trash")
        click("#batch-page")
        click("#batch-restore")
        wait("document.querySelector('#batch-result')?.textContent.includes('成功 1')")
        click("#manage-model")
        click(".manager .entry")
        click("#manage-model-selection")
        wait("document.querySelectorAll('.version span').length===2")
        click("#data-manager")
        click("#manage-model")
        click(".manager .entry")
        wait("document.querySelector('#manage-model-selection')?.textContent.includes('取消选用')")
        click("#manage-model-selection")
        wait("document.querySelectorAll('.version span').length===1")
        assert t.js("!!document.querySelector('.version[data-kind=policy] .unselect-model')")
        print("Model trash confirmation, selection release and restore OK", flush=True)
        click("#task-nnue")
        click("#add-dataset")
        fill("#import-limit", "128", "change")
        t.js("""(() => {
            const d = new DataTransfer()
            d.items.add(new File(['[Result "1-0"]\\n\\n1. e4 e5 2. Nf3 Nc6 1-0\\n'], '拖入测试.pgn'))
            const event = new Event('drop', {bubbles:true, cancelable:true})
            Object.defineProperty(event, 'dataTransfer', {value:d})
            document.querySelector('#dataset-drop').dispatchEvent(event)
        })()""")
        t.wait(
            lambda: t.js("document.querySelector('#train-source')?.selectedOptions[0].textContent.includes('拖入测试')"),
            timeout=40,
            description="drop and select imported games",
        )
        assert t.js("document.querySelector('.dataset').textContent.includes('128')")
        print("Data selection, import range, file picker and drop OK", flush=True)
        click("#data-manager")
        click("#manage-dataset")
        click("#data-validation")
        wait("!!document.querySelector('#validation-limit')")
        fill("#validation-limit", "3")
        fill("#validation-model", "", "change")
        click("#validation-start")
        wait("document.querySelector('#validation-report')?.dataset.state==='done'")
        assert t.js("document.querySelectorAll('#validation-report tbody tr').length===5")
        assert t.js("document.querySelector('#validation-report').textContent.includes('3 / 3')")
        click("#manage-job")
        click("#manage-validation")
        wait("document.querySelector('#validation-history')?.options.length>=1")
        fill("#validation-limit", "2")
        fill("#validation-model", "", "change")
        click("#validate-direct")
        wait("document.querySelector('#validation-start').disabled")
        wait("document.querySelector('#validation-model')?.options.length > 1")
        fill("#validation-model", selected["policy"], "change")
        click("#validation-start")
        wait("document.querySelector('#validation-history')?.options.length===2")
        wait("document.querySelector('#validation-report tbody')?.textContent.includes('策略直出')")
        fill("#validation-history", "1", "change")
        click("#validation-delete")
        wait("document.querySelector('#validation-confirm')?.textContent.includes('确认删除')")
        click("#validation-cancel")
        assert t.js("document.querySelector('#validation-history').options.length===2")
        click("#validation-delete")
        click("#validation-confirm")
        wait("document.querySelector('#validation-history')?.options.length===1")
        wait("document.querySelector('#validation-report')?.textContent.includes('2 / 2')")
        click("#validation-clear")
        wait("document.querySelector('#validation-confirm')?.textContent.includes('确认清空')")
        click("#validation-confirm")
        wait("!document.querySelector('#validation-history, #validation-report')")
        click("#manage-job")
        click("#manage-validation")
        wait("!!document.querySelector('#validation-empty')")
        assert not t.js("!!document.querySelector('#validation-report')")
        print("Validation history cancel, delete, clear and reopen OK", flush=True)
        click("#manage-dataset")
        click("#data-play")
        wait("document.querySelector('#data-teacher').options.length===2")
        assert t.js("document.querySelector('#data-teacher optgroup option').textContent.includes('128→48→16')")
        fill("#data-teacher", selected["nnue"], "change")
        click("#data-int8")
        fill("#data-games", "4")
        fill("#data-plies", "6")
        fill("#data-depth", "1")
        fill("#data-threads", "2")
        click("#data-start")
        wait("document.querySelector('#data-job')?.dataset.state==='done'")
        wait("document.querySelector('.manager .entry')?.textContent.includes('NNUE 自博弈')")
        play_job = t.app.state["studio"].trainer.folder
        play_status = json.loads((play_job / "status.json").read_text(encoding="utf8"))
        assert play_status["teacher"] == ids[selected["nnue"]]
        assert json.loads((play_job / "config.json").read_text(encoding="utf8"))["nnue_int8"]
        click(".manager .entry")
        click("#detail-label")
        wait("document.querySelector('#label-source')?.value===" + json.dumps(play_status["uid"]))
        assert not t.js("!!document.querySelector('#data-valid')")
        fill("#data-teacher", selected["nnue"], "change")
        fill("#data-depth", "2")
        fill("#data-limit", "2")
        click("#data-start")
        wait("document.querySelector('#data-job')?.textContent.includes('生成教师评分') && document.querySelector('#data-job').dataset.state==='done'")
        job = t.app.state["studio"].trainer.folder
        labeled = json.loads((job / "status.json").read_text(encoding="utf8"))
        assert labeled["teacher"] == ids[selected["nnue"]]
        assert labeled["games"] == 2 and labeled["teacher_depth"] == 2
        click("#data-train")
        wait("document.querySelector('#train-source')?.value===" + json.dumps(labeled["uid"]))
        click("#relabel")
        fill("#train-teacher", selected["nnue"], "change")
        wait("!!document.querySelector('#param-nnue_int8')")
        assert t.js("document.querySelector('#train-teacher').value") == selected["nnue"]
        click("#relabel")
        click("#nnue-play")
        wait("document.querySelector('#data-teacher')?.value===" + json.dumps(selected["nnue"]))
        click("#manage-dataset")
        click("#data-label")
        fill("#label-source", play_status["uid"], "change")
        assert t.js("document.querySelector('#data-teacher').value") == ""
        click("#return-training")
        click("#task-generate")
        fill("#selfplay-eval", selected["nnue"], "change")
        wait("!!document.querySelector('#param-nnue_int8')")
        assert t.js("document.querySelector('#selfplay-eval').value") == selected["nnue"]
        click("#task-nnue")
        print("NNUE self-play, custom teacher, separate labeling and training handoff OK", flush=True)
        click("#data-manager")
        click("#manage-storage")
        wait("!!document.querySelector('#cleanup-start:not(:disabled)')")
        assert t.js("document.querySelector('#cleanup-temporary').checked")
        assert not t.js("document.querySelector('#cleanup-checkpoints').checked")
        assert not t.js("document.querySelector('#cleanup-models').checked")
        assert not t.js("document.querySelector('#cleanup-trash').checked")
        click("#cleanup-start")
        click("#cleanup-cancel")
        assert (play_job / "games.jsonl").exists()
        click("#cleanup-start")
        click("#cleanup-confirm")
        wait("!!document.querySelector('#cleanup-result')")
        wait("document.querySelector('#cleanup-temporary')?.disabled === true")
        assert not (play_job / "games.jsonl").exists()
        assert (play_job.parents[1] / "datasets" / play_status["uid"] / "samples.cashard").exists()
        assert list(play_job.parent.glob("*/1/train.pt"))
        click("#return-training")
        print("Storage preview, cancel, cleanup and protected datasets OK", flush=True)
        fill("#train-variant", "xiangqi", "change")
        click("#task-rounds")
        click("#route-trajectory")
        wait("!!document.querySelector('#param-trajectory_step') && !document.querySelector('#train-sims')")
        assert t.js("document.querySelector('#initial-policy').value") == "scratch"
        fill("#train-rounds", "1")
        fill("#train-games", "4")
        fill("#train-device", "cpu", "change")
        click("#train-start")
        wait("document.querySelector('#train-job')?.textContent.includes('单轨迹成对策略改进')")
        finished()
        click("#test-trajectory")
        wait("document.querySelector('#match-policy-0')?.selectedOptions[0]?.textContent.includes('单轨迹')")
        key = t.js("document.querySelector('#match-policy-0').value")
        assert t.js("document.querySelector('#match-mode-0').value === 'puct'")
        assert t.js("document.querySelector('#match-mode-1').value === 'ab'")
        fill("#match-mode-0", "direct", "change")
        wait("!document.querySelector('#match-sims-0') && !document.querySelector('#match-nnue-0')")
        fill("#match-depth-1", "1")
        fill("#match-plies", "4")
        click("#match-start")
        wait("document.querySelector('#match-live')?.dataset.state==='done'")
        assert t.js("document.querySelectorAll('.match-result').length") == 2
        assert t.js("document.querySelector('#match-live').innerText.includes('所选着法')")
        click(".modal .icon")
        click("#training")
        fill("#train-variant", "xiangqi", "change")
        click("#task-rounds")
        click("#route-trajectory")
        wait("document.querySelector('#initial-policy')?.options.length > 1")
        fill("#initial-policy", key, "change")
        wait("!document.querySelector('#param-model_channels')")
        click("#route-puct")
        wait("!!document.querySelector('#train-sims') && !document.querySelector('#param-trajectory_step')")
        print("Single-trajectory training, candidate handoff and direct network match OK", flush=True)
        click("#quick-preset")
        click("#route-gumbel")
        click("#param-rgsc")
        fill("#initial-policy", "scratch", "change")
        fill("#train-device", "cpu", "change")
        fill("#train-rounds", "2")
        fill("#train-games", "3")
        fill("#train-sims", "5")
        fill("#train-plies", "6")
        fill("#train-active", "1")
        fill("#param-workers_per_tree", "1")
        fill("#param-rgsc_probability", "1")
        fill("#train-starts", "4k4/9/9/9/9/9/R8/9/9/3K5 w - - 116 1")
        click("#train-skip-eval")
        click("#train-start")
        wait("!!document.querySelector('#train-stop')")
        finished()
        wait("document.querySelector('#rgsc-stats')?.textContent.includes('重开 3 局')")
        click("#test-rgsc")
        wait("document.querySelector('#match-route-0')?.value==='gumbel'")
        assert t.js("document.querySelector('#match-mode-1').value === 'ab'")
        fill("#match-sims-0", "4")
        fill("#match-depth-1", "1")
        fill("#match-plies", "4")
        click("#match-start")
        wait("document.querySelector('#match-live')?.dataset.state==='done'")
        assert t.js("document.querySelector('#match-live').innerText.includes('遗憾值')")
        click(".modal .icon")
        click("#training")
        print("Gumbel RGSC training, restarts and Alpha-Beta match OK", flush=True)
        print(
            "Training worker, stop, resume, reload, policy/NNUE export, select and unselect OK",
            flush=True,
        )
    click(".modal .icon")
    wait("!document.querySelector('.modal')")
    old_version = state()["version"]
    t.js("setTimeout(()=>location.reload(),50)")
    t.wait(
        lambda: t.app.state["studio"].version > old_version,
        description="reload disconnect",
    )
    ready()
    if not os.getenv("CHESSALPHA_TEST_TRAINING"):
        wait("document.querySelectorAll('.branches button').length===2")
    click("#endings")
    if (Path(__file__).resolve().parents[1] / "runs/real/catalog/chess/datasets").exists():
        click(".endgames .switch button:nth-child(2)")
        wait(
            "!!document.querySelector('.challenge') && !!document.querySelector('#start-ending')"
        )
        click("#start-ending")
        wait("!!document.querySelector('#ending-hint')")
        assert sum(c.isalpha() for c in state()["fen"].split()[0]) <= 10
        click("#endings")
    click("#start-ending")
    wait("!!document.querySelector('#ending-hint')")
    click("#ending-hint")
    wait("document.querySelector('#ending-status').textContent.includes('g6')")
    move("g6g7")
    wait("document.querySelector('#ending-status').textContent.includes('挑战成功')")
    click("#ending-retry")
    wait("document.querySelector('main').dataset.result==='*'")
    click("#endings")
    fill(".endgames select", "xiangqi", "change")
    click("#start-ending")
    wait("document.querySelectorAll('[data-square]').length===90")
    move("d7e7")
    wait("document.querySelector('#ending-status').textContent.includes('挑战成功')")
    click("#ending-next")
    wait("document.querySelector('main').dataset.result==='*'")
    click("#endings")
    click(".endgames .switch button:nth-child(3)")
    fill("#ending-fen", "4k4/9/3R5/9/9/9/9/9/9/5K3 w - - 0 1")
    click("#ending-check")
    click("#start-ending")
    wait("!document.querySelector('.modal')")
    assert state()["fen"].startswith("4k4/9/3R5/")
    print("Both endgame sets, hints, success, retry, next and custom FEN OK", flush=True)
    click("[data-variant=go]")
    fill("#mode", "manual", "change")
    wait("document.querySelectorAll('.arena [data-square]').length===361")
    click(".arena [data-square=j10]")
    wait("document.querySelector('.arena [data-last=to]')?.dataset.square==='j10'")
    click("#go-pass")
    wait("document.querySelectorAll('.sheet .move').length===2")
    click("#go-pass")
    wait("document.querySelector('main').dataset.result==='1-0'")
    assert state()["points"] == [361, 7.5]
    wait("document.querySelector('#life-status')?.textContent.includes('未定保留')")
    wait("document.querySelectorAll('.move .grade').length===3")
    assert t.js("document.querySelector('.win-curve').innerText.includes('黑方')")
    assert t.js("document.querySelector('.win-curve strong').textContent") == "100.0%"
    click("#undo")
    wait("document.querySelector('main').dataset.result==='*'")
    click("#new")
    click("#confirm-new")
    wait("!document.querySelector('.modal') && !document.querySelector('.move')")
    for i, square in enumerate(("c19", "a19", "b18", "s1", "a18"), 1):
        click(f".arena [data-square={square}]")
        wait(f"document.querySelectorAll('.move').length==={i}")
    click("#go-pass")
    wait("document.querySelectorAll('.move').length===6")
    click("#go-pass")
    wait("!!document.querySelector('.arena [data-dead=a19]')")
    assert state()["life"]["dead"] == ["a19"]
    click("#undo")
    wait("!document.querySelector('.arena [data-dead]')")
    click("[data-variant=gomoku]")
    wait("document.querySelectorAll('.arena [data-square]').length===225")
    click("#setup-position")
    click("#setup-piece-X")
    for n in range(1,5):
        click(f"#position-editor [data-square=a{n}]")
    click("#setup-apply")
    wait("!document.querySelector('.modal')")
    click(".arena [data-square=a5]")
    wait("document.querySelector('main').dataset.result==='1-0'")
    wait("!!document.querySelector('.move.current .grade.best')")
    assert t.js("document.querySelector('.move.current').title.includes('终局结果')")
    click("#data-hub")
    wait("!!document.querySelector('#manage-model.on')")
    fill("#history-variant", "chess", "change")
    wait("!!document.querySelector('#manage-dataset.on')")
    click("#training-history")
    wait("!!document.querySelector('#manage-job.on')")
    click("#data-hub")
    wait("!!document.querySelector('#manage-dataset.on')")
    click("#board-home")
    click("#data-hub")
    fill("#history-variant", "chess", "change")
    if not os.getenv("CHESSALPHA_TEST_DEVICE"):
        click("#data-import")
        wait("!!document.querySelector('#dataset-drop')")
    click("#board-home")
    print("Go scoring, Gomoku setup, independent data and history navigation OK", flush=True)
    if os.getenv("CHESSALPHA_TEST_TRAINING"):
        for variant in ("gomoku", "go"):
            click("#training")
            fill("#train-variant", variant, "change")
            wait("!!document.querySelector('#param-trajectory_step')")
            fill("#train-rounds", "1")
            fill("#train-games", "2")
            fill("#param-model_channels", "8")
            fill("#param-model_blocks", "1")
            fill("#param-save_every", "2")
            fill("#param-save_epochs", "0")
            fill("#param-keep_checkpoints", "2")
            fill("#train-device", "cpu", "change")
            click("#train-start")
            finished()
            click("#test-checkpoint")
            wait("document.querySelector('#match-policy-0')?.value.startsWith('pt:')")
            click("#board-home")
            click("#training")
            fill("#train-variant", variant, "change")
            wait("!!document.querySelector('#test-trajectory')")
            click("#test-trajectory")
            wait("document.querySelector('#match-mode-0')?.value==='direct'")
            wait("document.querySelector('#match-mode-1')?.value==='pattern'")
            fill("#match-plies", "4")
            click("#match-start")
            wait("document.querySelector('#match-live')?.dataset.state==='done'")
            click("#board-home")
            if state()["variant"] != variant:
                click("[data-variant=" + variant + "]")
                wait("document.querySelectorAll('.arena [data-square]').length===361")
            else:
                click("#new")
                click("#confirm-new")
            wait("document.querySelector('main').dataset.result==='*' && !document.querySelector('.modal')")
            click("#settings")
            wait("document.querySelector('#search-policy')?.options.length > 1")
            model = t.js("document.querySelector('#search-policy').options[1].value")
            fill("#search-policy", model, "change")
            click("#apply-settings")
            wait("!document.querySelector('.modal')")
            click("#analyze")
            wait("document.querySelector('.analysis')?.textContent.includes('行棋方网络预测')")
            assert state()["analysis"]["policy_id"].startswith("ca-pv-v1-" + variant)
            click(".arena [data-square=j10]")
            wait("document.querySelector('.move.current')?.title.includes('着法胜和负预测')")
            assert t.js("document.querySelector('.move.current').title.includes('策略网络直出')")
            for algorithm in ("puct", "gumbel"):
                click("#settings")
                fill("#search-route", algorithm, "change")
                fill("#simulations", "8")
                click("#apply-settings")
                wait("!document.querySelector('.modal')")
                click("#analyze")
                wait("document.querySelector('#tree-stats')?.textContent.includes('模拟 8')")
                assert state()["review_config"]["algorithm"] == algorithm
                label = "PUCT" if algorithm == "puct" else "Gumbel"
                wait(f"document.querySelector('.move.current')?.title.includes('{label}')")
            click("#settings")
            fill("#search-route", "auto", "change")
            fill("#search-policy", "", "change")
            click("#apply-settings")
            wait("document.querySelector('.analysis')?.textContent.includes('单步棋形评估')")
            wait("document.querySelector('.move.current')?.title.includes('棋形分差')")
            click("#training")
            wait("document.querySelector('#initial-policy')?.options.length > 1 && !document.querySelector('#route-puct').matches(':disabled')")
            click("#route-puct")
            wait("!!document.querySelector('#param-cpuct')")
            click("#route-gumbel")
            click("#param-rgsc")
            fill("#initial-policy", model, "change")
            fill("#train-rounds", "1")
            fill("#train-games", "2")
            fill("#train-simulations", "2")
            fill("#param-rgsc_probability", "1")
            click("#stone-skip-eval")
            wait("document.querySelector('#param-eval_budget')?.value==='simulations'")
            fill("#param-eval_simulations", "3")
            fill("#param-eval_plies", "2")
            fill("#train-device", "cpu", "change")
            click("#train-start")
            wait("!!document.querySelector('#train-stop')")
            finished()
            wait("!!document.querySelector('#rgsc-stats')")
            click("#test-rgsc")
            wait("document.querySelector('#match-route-0')?.value==='gumbel'")
            fill("#match-sims-0", "4")
            fill("#match-mode-1", "puct", "change")
            fill("#match-route-1", "puct", "change")
            fill("#match-sims-1", "4")
            fill("#inference-device", "gpu", "change")
            wait("!!document.querySelector('#inference-batch')")
            fill("#inference-device", "cpu", "change")
            fill("#match-budget", "simulations", "change")
            fill("#match-count", "4")
            fill("#match-plies", "4")
            click("#match-start")
            wait("document.querySelector('#match-live')?.dataset.state==='done'")
            assert t.js("document.querySelector('#match-live').innerText.includes('遗憾值')")
            click("#board-home")
            print(variant, "Gumbel RGSC, PUCT, live review and network matches OK", flush=True)
    # Shut down with both a deep review and an independent live search in flight.
    session = t.app.state["studio"]
    session.dispatch("new", {"version": session.version, "variant": "xiangqi"})
    session.dispatch("play", {"version": session.version, "move": "b2e2"})
    session.dispatch("configure", {"version": session.version, "config": dict(session.config, mode="ab")})
    review = session.dispatch("review.configure", {"version": session.version, "depth": 32, "nnue": "classical"})
    session.dispatch("review", {"review_id": review["review_id"], "leaf": 1})
    assert not session.review.cancelled.is_set()
    result = t.invoke(
        "studio.action",
        {
            "scope": "desktop",
            "action": "search",
            "params": {
                "version": state()["version"],
                "apply": True,
                "config": {"threads": 4, "time_ms": 30000, "depth": 24, "lmr": True},
            },
        },
    )
    assert result["data"]["running"]
    print("Branch navigation, analysis, reload OK", flush=True)


if __name__ == "__main__":
    project = Path(__file__).parent / "src-serpens"
    if os.getenv("CHESSALPHA_TEST_DEVICE"):
        import shutil
        from importlib.util import find_spec

        root = Path(sys.executable).resolve().parents[1]
        project = root / "app"
        assert all(Path(p).resolve().is_relative_to(root) for p in sys.path), sys.path
        assert not (root / "chessalpha/__init__.py").exists()
        assert not shutil.which("python") and not shutil.which("uv") and not find_spec("torch")
    with tempfile.TemporaryDirectory() as directory:
        os.environ["CHESSALPHA_DATA"] = directory
        # WebKitGTK only assigns viewport dimensions to a presented window.
        with desktop(project, visible=sys.platform == "linux") as test:
            studio = test.app.state["studio"]
            try:
                exercise(test)
            except BaseException:
                studio.close()
                raise
        assert studio.active is None, "window closed with active search"
        assert studio.review.cancelled.is_set(), "window closed with active review"
        studio.close()
        assert not studio.watchers and not studio.trainer.running
        print("WebView close and job cleanup OK")
