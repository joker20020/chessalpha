<script setup lang="ts">
import { computed, nextTick, onMounted, onUnmounted, ref } from "vue"
import { invoke } from "@serpens-app/api/core"
import { listen } from "@serpens-app/api/event"
import {
  Swords,
  Puzzle,
  FlaskConical,
  BookOpen,
  Plus,
  Save,
  RefreshCw,
  RotateCcw,
  Cpu,
  User,
  ChevronLeft,
  ChevronRight,
  ChevronsLeft,
  ChevronsRight,
  ScanSearch,
  Settings2,
  X,
  Square,
  Play,
  History,
  Copy,
  ArrowRight,
  Check,
} from "lucide-vue-next"
import Endgames from "./Endgames.vue"
import { puzzles, type Ending } from "./endgames"
import Library from "./Library.vue"
import Matches from "./Matches.vue"
import Training from "./Training.vue"
import Board from "./Board.vue"
import type { Snapshot, Config, RecordItem, Variant } from "./model"

const game = ref<Snapshot>()
const practice = ref<Ending>()
const hint = ref("")
const expired = computed(()=>!!practice.value?.line && game.value!.line.length>=practice.value.line.length)
const practiceText = computed(()=>{
  const g=game.value!, e=practice.value!
  if(g.result!=="*"){
    const won=g.result===(e.fen.split(" ")[1]==="b"?"0-1":"1-0")
    if(e.line)return won&&g.line.length<=e.line.length?"挑战成功 · "+outcome.value:"未过关 · "+outcome.value
    return outcome.value
  }
  if(expired.value)return "未在限定步数内取胜，试试其他走法"
  return hint.value||e.goal+" · "+outcome.value
})
const config = ref<Config>({ depth: 6, time_ms: 1500, threads: 4, lmr: true })
const mode = ref("black")
const flipped = ref(false),
  busy = ref(false),
  pending = ref(false)
const dialog = ref(""),
  message = ref(""),
  name = ref(""),
  fen = ref("")
const trash=ref(false)
const records = ref<RecordItem[]>([])
const exchange = ref("")
const startsBlack = computed(() => game.value?.start.split(" ")[1] === "b")
const variants = { xiangqi: "中国象棋", chess: "国际象棋" }
const titles: Record<string, string> = {
  matches: "AI 对局",
  training: "训练与模型",
  history: "训练记录与数据管理",
  endings: "残局练习",
  settings: "搜索设置",
  library: "本地棋谱",
  new: "新对局",
  save: "保存棋谱",
  fen: "局面 FEN",
  exchange: "交换棋谱",
}
const sides = computed(() => (game.value?.variant === "chess" ? ["白方", "黑方"] : ["红方", "黑方"]))
const reason: Record<string, string> = {
  checkmate: "将死",
  stalemate: "无合法着法",
  threefold: "三次重复",
  move_limit: "无进展和棋",
  perpetual_check: "长将判负",
  insufficient_material: "子力不足",
}
const outcome = computed(() => {
  const g = game.value!
  return g.result === "*"
    ? (g.in_check ? "将军 · " : "") + "轮到" + sides.value[Number(g.turn === "b")]
    : (g.result === "1-0" ? sides.value[0] + "胜" : g.result === "0-1" ? "黑方胜" : "和棋") +
        " · " +
        reason[g.reason]
})
const ai = (black: boolean) => mode.value === "both" || mode.value === (black ? "black" : "white")
const report = computed(() => game.value?.analysis)
const hasPolicy = computed(() => game.value?.policy_variants.includes(game.value.variant))
const engine = computed(() => {
  const selected = config.value.mode
  return !selected || selected === "auto" ? hasPolicy.value ? "hybrid" : "ab" : selected
})
const engines = { ab: "Alpha-Beta", hybrid: "MCTS · B+D", puct: "PUCT" }
const decisions: Record<string,string> = {
  stable_lead: "连续两层领先，改选",
  keep_visits: "保留访问冠军",
  insufficient_depth: "共同深度不足",
  single_candidate: "仅一名候选",
  disabled: "未启用",
  not_run: "未复核",
}
const evaluation = computed(() => {
  const r = report.value
  if (!r?.depth && !r?.simulations) return "—"
  const sign = r.score > 0 ? "+" : r.score < 0 ? "−" : ""
  if (Math.abs(r.score) > 31744) return sign + "M" + Math.ceil((32000 - Math.abs(r.score)) / 2)
  return sign + (Math.abs(r.score) / 100).toFixed(2)
})
const choices = computed(
  () =>
    game.value?.tree
      .map(([parent, move], id) => ({ id, parent, move }))
      .filter((n) => n.parent === game.value?.cursor) ?? [],
)
const timeline = computed(() => {
  const g = game.value
  if (!g) return []
  const list = [...g.line]
  let n = g.cursor
  while ((n = g.tree.findIndex(([p]) => p === n)) >= 0) list.push(n)
  return list
})
let timer: number, unlisten: (() => Promise<void>) | undefined
function notify(text: string) {
  message.value = text
  clearTimeout(timer)
  timer = window.setTimeout(() => (message.value = ""), 3400)
}
function accept(g: Snapshot) {
  if (game.value && g.seq <= game.value.seq) return
  const changed = g.cursor !== game.value?.cursor
  game.value = g
  if (changed) hint.value=""
  if (changed)
    nextTick(() => document.querySelector(".move.current")?.scrollIntoView({ block: "nearest" }))
}
async function rpc<T>(action: string, params: object = {}) {
  const reply = await invoke<{ data: T; error?: string }>("studio.action", {
    scope: "desktop",
    action,
    params: { version: game.value?.version ?? 0, ...params },
  })
  if (reply.error) throw new Error(reply.error)
  return reply.data
}
async function act(action: string, params: object = {}) {
  if (busy.value) return false
  busy.value = true
  try {
    const g = await rpc<Snapshot>(action, params)
    if(["new","import","load"].includes(action))practice.value=undefined
    accept(g)
    if (["connect", "load", "new", "configure"].includes(action)) config.value = { mode: "auto", simulations: 256, bootstrap: false, ...g.config }
    return true
  } catch (e) {
    notify(String(e))
    try {
      accept(await rpc<Snapshot>("snapshot"))
    } catch {}
    return false
  } finally {
    busy.value = false
  }
}

async function start(apply: boolean) {
  pending.value = apply
  const fallback=practice.value && !hasPolicy.value && !config.value.bootstrap && engine.value!=="ab"
  const searchConfig=fallback?{...config.value,mode:"auto"}:config.value
  if (!(await act("search", { apply, config: searchConfig }))) pending.value = false
}
function maybeAuto() {
  const g = game.value!
  if (!expired.value && g.result === "*" && !g.running && ai(g.turn === "b")) void start(true)
}
function receive(g: Snapshot) {
  const before = game.value
  if (before && g.seq <= before.seq) return
  accept(g)
  if (!g.running && g.analysis?.state === "failed") notify("引擎搜索失败")
  if (!g.running && pending.value) {
    pending.value = false
    if (g.cursor !== before?.cursor && mode.value === "both")
      window.setTimeout(() => {
        if (game.value?.version === g.version && mode.value === "both") maybeAuto()
      }, 350)
  }
}
async function playMove(move: string) {
  if (await act("play", { move })) maybeAuto()
}
async function navigate(cursor: number) {
  pending.value = false
  await act("goto", { cursor })
}
async function fresh(variant: Variant, start = "startpos") {
  pending.value = false
  if (await act("new", { variant, start })) {
    dialog.value = ""
    flipped.value = mode.value === "white"
    maybeAuto()
  }
}
async function beginEnding(variant:Variant,e:Ending) {
  pending.value=false
  if(!await act("new",{variant,start:e.fen}))return
  practice.value=e
  mode.value=game.value!.turn==="b"?"white":"black"
  flipped.value=mode.value==="white"
  hint.value=""
  dialog.value=""
}
function endingHint(){
  const g=game.value!, line=practice.value?.line
  if(line && line[g.line.length] && g.line.every((id,i)=>g.tree[id]?.[1]===line[i])){
    const m=line[g.line.length]!
    hint.value="提示 · "+m.slice(0,2)+" → "+m.slice(2)
  }else{
    hint.value="参考下方引擎分析的第一步"
    void start(false)
  }
}
function nextEnding(){
  const v=game.value!.variant,list=puzzles[v]
  const index=list.findIndex(p=>p.fen===practice.value?.fen)
  void beginEnding(v,list[(index+1)%list.length]!)
}
async function modelGame(v:Variant){
  mode.value="black"
  await fresh(v)
  if(!dialog.value){
    config.value.mode="auto"
    config.value.bootstrap=false
    await act("configure",{config:config.value})
  }
}
async function library(recycled=false) {
  try {
    records.value = await rpc<RecordItem[]>("list",{trash:recycled})
    trash.value=recycled
    dialog.value = "library"
  } catch (e) {
    notify(String(e))
  }
}
async function manageRecords(change:object){
  if(await act("records.manage",change))await library(trash.value)
}
async function preview(record:object){
  exchange.value=JSON.stringify(record)
  await importTree()
}
function exportTree() {
  const g = game.value!
  exchange.value = JSON.stringify({
    schema: 1,
    variant: g.variant,
    rules: g.rules,
    start: g.start,
    title: g.title,
    cursor: g.cursor,
    moves: g.tree.slice(1),
  })
  dialog.value = "exchange"
}
async function importTree() {
  try {
    const record = JSON.parse(exchange.value)
    if (await act("import", { record })) {
      pending.value = false
      mode.value = "manual"
      flipped.value = false
      dialog.value = ""
    }
  } catch {
    notify("请粘贴有效的 JSON 棋谱")
  }
}
function closeDialog() {
  if (dialog.value === "settings" && game.value) config.value = { mode: "auto", simulations: 256, bootstrap: false, ...game.value.config }
  dialog.value = ""
}
async function load(id: number) {
  pending.value = false
  if (await act("load", { id })) {
    dialog.value = ""
    mode.value = "manual"
    flipped.value = false
  }
}
function openPosition(kind: "new" | "fen") {
  dialog.value = kind
  fen.value = kind === "new" ? "" : game.value!.fen
}
function undo() {
  pending.value = false
  const g=game.value!
  if(practice.value&&g.line.length>=2&&g.turn===g.start.split(" ")[1]){
    void navigate(g.line.at(-3)??0)
  }else void act("undo")
}
async function configure() {
  if (await act("configure", { config: config.value })) dialog.value = ""
}
function openSave() {
  const g = game.value!
  name.value = g.title || variants[g.variant] + " · " + new Date().toLocaleString("zh-CN")
  dialog.value = "save"
}
async function save(copy=false) {
  if (await act("save", { title: name.value,copy })) {
    dialog.value = ""
    notify("已保存至本地棋谱")
  }
}
function copyFen() {
  const input = document.querySelector<HTMLTextAreaElement>("#fen")!
  input.select()
  notify(document.execCommand("copy") ? "已复制 FEN" : "请按 Ctrl+C 复制")
}
async function cancel() {
  pending.value = false
  if (mode.value === "both") mode.value = "manual"
  await act("cancel")
}
function chooseMode() {
  pending.value = false
  flipped.value = mode.value === "white"
  maybeAuto()
}
let poll: number
onMounted(async () => {
  try {
    unlisten = await listen<{ data: Snapshot }>("studio.progress", { scope: "desktop" }, (p) =>
      receive(p.data),
    )
    await act("connect")
    // Recover the latest state if WebView event delivery was interrupted.
    poll = window.setInterval(async () => {
      if (game.value?.running && !busy.value)
        try {
          receive(await rpc<Snapshot>("snapshot"))
        } catch {}
    }, 700)
  } catch (e) {
    notify(String(e))
  }
})
onUnmounted(() => {
  void unlisten?.()
  clearInterval(poll)
  clearTimeout(timer)
})
</script>

<template>
  <header>
    <div class="brand"><span>♞</span>ChessAlpha</div>
    <nav v-if="game">
      <button
        v-for="(label, key) in variants"
        :key="key"
        :data-variant="key"
        :class="{ active: game.variant === key }"
        @click="game.variant !== key && fresh(key)"
      >
        {{ label }}
      </button>
    </nav>
    <div class="tools">
      <button id="matches" @click="dialog='matches'"><Swords/>AI 对局</button>
      <button id="endings" @click="dialog='endings'"><Puzzle/>残局</button>
      <button id="training" @click="dialog = 'training'"><FlaskConical/>训练</button>
      <button id="training-history" @click="dialog = 'history'"><History/>训练记录</button>
      <button id="library" @click="library()"><BookOpen />棋谱库</button>
      <button
        v-if="game"
        id="new"
        class="gold"
        @click="openPosition('new')"
      >
        <Plus />新对局
      </button>
    </div>
  </header>
  <main v-if="game" :data-version="game.version" :data-running="game.running" :data-result="game.result">
    <section class="arena">
      <div class="player">
        <span class="avatar" :class="{ dark: !flipped }"
          ><Cpu v-if="ai(!flipped)" /><User v-else
        /></span>
        <strong>{{ ai(!flipped) ? "ChessAlpha" : "本地棋手" }}</strong
        ><small>{{ sides[flipped ? 0 : 1] }}</small>
        <button class="icon" title="翻转棋盘" id="flip" @click="flipped = !flipped">
          <RefreshCw />翻转
        </button>
      </div>
      <Board :game="game" :flipped="flipped" :locked="busy || game.running || expired" @play="playMove" />
      <div class="player">
        <span class="avatar" :class="{ dark: flipped }"><Cpu v-if="ai(flipped)" /><User v-else /></span>
        <strong>{{ ai(flipped) ? "ChessAlpha" : "本地棋手" }}</strong
        ><small>{{ sides[flipped ? 1 : 0] }}</small>
        <button
          id="undo"
          class="icon"
          :disabled="game.cursor === 0"
          @click="undo"
        >
          <RotateCcw />悔棋
        </button>
      </div>
    </section>
    <aside>
      <section v-if="practice" class="panel setup practice">
        <div class="row"><strong>{{practice.title}}</strong><button class="icon" @click="dialog='endings'">换题</button></div>
        <p id="ending-status">{{practiceText}}</p>
        <div class="row">
          <button id="ending-hint" :disabled="game.running||game.result!=='*'||expired" @click="endingHint">提示</button>
          <button id="ending-retry" @click="beginEnding(game.variant,practice)">重试</button>
          <button v-if="practice.line" id="ending-next" @click="nextEnding">下一题</button>
          <button @click="practice=undefined;mode='manual'">自由复盘</button>
        </div>
      </section>
      <section v-else class="panel setup">
        <div class="row">
          <strong class="status"><i :class="{ check: game.in_check }"></i>{{ outcome }}</strong>
          <button
            class="icon"
            title="局面 FEN"
            @click="openPosition('fen')"
          >
            FEN
          </button>
        </div>
        <div class="row">
          <label for="mode">对局模式</label>
          <select id="mode" v-model="mode" :disabled="game.running" @change="chooseMode">
            <option value="black">人机 · 我执{{ sides[0] }}</option>
            <option value="white">人机 · 我执黑方</option>
            <option value="manual">本地双人</option>
            <option value="both">AI 自动作战</option>
          </select>
        </div>
      </section>
      <section class="panel analysis">
        <div class="row">
          <h3><Cpu />引擎分析</h3>
          <button
            class="icon"
            id="settings"
            :disabled="game.running"
            title="搜索设置"
            @click="dialog = 'settings'"
          >
            <Settings2 />
          </button>
        </div>
        <div class="sub" :title="game.model_id">
          {{ engines[engine] }} · {{ game.model_id === "classical-v1" ? "基础评估" : "NNUE" }} · {{ config.threads }} 线程 · {{ config.time_ms / 1000 }} 秒
        </div>
        <div v-if="report?.model_id && report.model_id !== game.model_id" class="sub">
          历史分析 · {{ report.model_id }}
        </div>
        <div class="metrics">
          <div>
            <label>局面分</label
            ><b>{{
              evaluation
            }}</b>
          </div>
          <div>
            <label>深度</label><b>{{ report?.depth || "—" }}</b>
          </div>
          <div>
            <label>节点</label><b>{{ report?.nodes?.toLocaleString() ?? "—" }}</b>
          </div>
          <div>
            <label>耗时</label><b>{{ report ? (report.elapsed_ms / 1000).toFixed(2) + "s" : "—" }}</b>
          </div>
        </div>
        <div v-if="report?.mode" class="tree-stats" id="tree-stats" :title="report.policy_id">
          <span>模拟 {{ report.simulations }} · 在途 {{ report.in_flight }}</span>
          <span>批量 {{ report.effective_batch?.toFixed(1) }} · B {{ ((report.b_rate ?? 0)*100).toFixed(1) }}%</span>
          <div v-if="report.mode === 'hybrid'">
            D · {{ report.d_depth }} 层 · {{ decisions[report.d_reason ?? ''] ?? '搜索中' }}
            <template v-if="report.d_reason === 'stable_lead'">{{ report.champion }} → {{ report.bestmove }}</template>
          </div>
        </div>
        <div class="pv" id="pv">
          <label>主变化</label
          ><span>{{ report?.pv.join("  ") || (game.running ? "正在搜索…" : "等待分析") }}</span>
        </div>
        <div class="buttons">
          <button v-if="game.running" class="primary" id="stop" @click="cancel">
            <Square />停止搜索
          </button>
          <template v-else>
            <button :disabled="game.result !== '*' || busy" id="analyze" @click="start(false)">
              <ScanSearch />分析局面
            </button>
            <button :disabled="game.result !== '*' || busy || !!practice?.line" id="ai" class="primary" @click="start(true)">
              <Play />AI 走棋
            </button>
          </template>
        </div>
      </section>
      <section class="panel moves">
        <div class="row">
          <h3>
            <History />着法记录 <small>{{ game.ply }} 手</small>
          </h3>
          <button id="save" class="icon" @click="openSave"><Save />保存</button>
        </div>
        <div class="sheet">
          <div class="table-head">
            <span>回合</span><span>{{ sides[startsBlack ? 1 : 0] }}</span
            ><span>{{ sides[startsBlack ? 0 : 1] }}</span>
          </div>
          <div v-if="!timeline.length" class="empty">点击棋子，再选择落点</div>
          <div class="turn" v-for="i in Math.ceil(timeline.length / 2)" :key="i">
            <span>{{ i }}.</span>
            <button
              v-for="id in timeline.slice((i - 1) * 2, i * 2)"
              :key="id"
              class="move"
              :class="{ current: id === game.cursor }"
              @click="navigate(id)"
            >
              {{ game.tree[id]![1] }}
            </button>
          </div>
        </div>
        <div v-if="choices.length > 1" class="branches">
          分支<button v-for="c in choices" :key="c.id" @click="navigate(c.id)">{{ c.move }}</button>
        </div>
        <div class="playback">
          <button :disabled="!game.cursor" title="开局" id="first" @click="navigate(0)">
            <ChevronsLeft />
          </button>
          <button :disabled="!game.cursor" title="上一步" @click="navigate(game.tree[game.cursor]![0]!)">
            <ChevronLeft />
          </button>
          <button :disabled="!choices.length" title="下一步" @click="navigate(choices[0]!.id)">
            <ChevronRight />
          </button>
          <button :disabled="!choices.length" title="末局" id="last" @click="navigate(timeline.at(-1)!)">
            <ChevronsRight />
          </button>
        </div>
      </section>
    </aside>
  </main>
  <div v-else class="loading">正在连接本地引擎…</div>
  <div v-if="dialog && game" class="overlay" @click.self="closeDialog">
    <section class="panel modal" :class="{duel:dialog==='matches',wide:dialog==='training'||dialog==='history'||dialog==='endings'||dialog==='library'}">
      <div class="row">
        <h3>{{ titles[dialog] }}</h3>
        <button class="icon" title="关闭" @click="closeDialog"><X /></button>
      </div>
      <Matches v-if="dialog==='matches'" :game="game" :rpc="rpc" @preview="preview" />
      <Training v-if="dialog==='training'||dialog==='history'" :history="dialog==='history'"
        :variant="game.variant" :rpc="rpc" @play="modelGame" @preview="preview"
        @view="dialog=$event?'history':'training'"/>
      <Endgames v-if="dialog==='endings'" :game="game" :rpc="rpc" @open="beginEnding" @training="dialog='training'"/>
      <template v-if="dialog === 'settings'">
        <label>搜索方式
          <select id="engine" v-model="config.mode">
            <option value="auto">自动 · {{ hasPolicy ? "MCTS B+D" : "Alpha-Beta" }}</option>
            <option value="hybrid">MCTS · B 战术叶搜索 + D 根复核</option>
            <option value="puct">纯 PUCT</option>
            <option value="ab">Alpha-Beta</option>
          </select>
        </label>
        <template v-if="engine !== 'ab'">
          <label>模拟上限
            <input id="simulations" type="number" min="1" max="1000000" v-model.number="config.simulations" />
          </label>
          <label v-if="config.mode !== 'auto'">叶评估
            <select id="bootstrap" v-model="config.bootstrap">
              <option :value="false">{{ hasPolicy ? "ONNX 策略价值网络" : "未加载策略模型" }}</option>
              <option :value="true">无权重引导 · 均匀先验和静态估值</option>
            </select>
          </label>
        </template>
        <label v-if="engine === 'ab'"
          >引擎<select v-model="config.lmr">
            <option :value="true">Alpha-Beta · LMR 减深</option>
            <option :value="false">Alpha-Beta · 完整深度</option>
          </select></label
        >
        <label
          >搜索线程 · {{ config.threads
          }}<input type="range" min="1" max="8" v-model.number="config.threads"
        /></label>
        <label v-if="engine !== 'puct'"
          >{{ engine === "hybrid" ? "根复核深度" : "最大深度" }} · {{ config.depth
          }}<input type="range" min="1" max="16" v-model.number="config.depth"
        /></label>
        <label
          >每步限时 · {{ config.time_ms }} ms<input
            id="limit"
            type="range"
            min="100"
            max="10000"
            step="100"
            v-model.number="config.time_ms"
        /></label>
        <button
          class="primary"
          id="apply-settings"
          @click="configure"
        >
          <Check />下次搜索生效
        </button>
      </template>
      <template v-if="dialog === 'new' || dialog === 'fen'">
        <label
          >{{ variants[game.variant] }} ·
          {{ dialog === "new" ? "起始 FEN（留空使用标准开局）" : "当前 FEN" }}
          <textarea id="fen" v-model="fen" rows="4" spellcheck="false"></textarea>
        </label>
        <p>新对局会替换当前棋盘，请先保存棋谱。单独导入 FEN 不含此前的重复局面记录。</p>
        <button v-if="dialog === 'fen'" @click="copyFen"><Copy />复制 FEN</button>
        <button class="primary" id="confirm-new" @click="fresh(game.variant, fen.trim() || 'startpos')">
          开始对局<ArrowRight />
        </button>
      </template>
      <template v-if="dialog === 'save'">
        <label>棋谱名称<input id="title" maxlength="80" v-model="name" @keyup.enter="save()" /></label>
        <button class="primary" id="confirm-save" @click="save()">
          <Save />{{ game.record_id ? "更新棋谱" : "保存棋谱" }}
        </button>
        <button v-if="game.record_id" id="save-copy" @click="save(true)">另存为新棋谱</button>
      </template>
      <Library v-if="dialog==='library'" :records="records" :trash="trash" :busy="busy"
        :current="game.record_id" @manage="manageRecords" @refresh="library" @open="load" @exchange="exportTree"/>
      <template v-if="dialog === 'exchange'">
        <label
          >当前棋谱（包含分支）<textarea
            id="json"
            v-model="exchange"
            rows="7"
            spellcheck="false"
          ></textarea>
        </label>
        <p>可复制上方内容。粘贴其他棋谱并导入会替换当前棋盘。</p>
        <button class="primary" id="import" @click="importTree">导入并复盘</button>
      </template>
    </section>
  </div>
  <div v-if="message" class="toast">{{ message }}</div>
</template>
