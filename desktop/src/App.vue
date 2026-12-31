<script setup lang="ts">
import { routes, minimax, type Route } from "./routes"
import { computed, nextTick, onMounted, onUnmounted, ref, watch } from "vue"
import { invoke } from "@serpens-app/api/core"
import { listen } from "@serpens-app/api/event"
import {
  Database, Grid2X2, Swords,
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
  Pencil,
  ArrowRight,
} from "lucide-vue-next"
import Endgames from "./Endgames.vue"
import { puzzles, type Ending } from "./endgames"
import Library from "./Library.vue"
import Matches from "./Matches.vue"
import Training from "./Training.vue"
import ReviewSettings from "./ReviewSettings.vue"
import SearchSettings from "./SearchSettings.vue"
import Board from "./Board.vue"
import PositionEditor from "./PositionEditor.vue"
import NetworkPrediction from "./NetworkPrediction.vue"
import NnueDetails from "./NnueDetails.vue"
import WinCurve from "./WinCurve.vue"
import type { Snapshot, Config, RecordItem, Variant, MoveReview, MatchTarget } from "./model"

const game = ref<Snapshot>()
const matchTarget = ref<MatchTarget>()
function openMatch(target?: MatchTarget) {
  matchTarget.value = target
  dialog.value = "matches"
}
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
import { variants, intersection, sidesFor } from "./model"
const marks = { xiangqi: "帥", chess: "♞", go: "●", gomoku: "⁙" }
const workspace = computed(() => ["matches","training","history","data","endings","library"].includes(dialog.value))
const placement = computed(() => intersection(game.value?.variant))
const titles: Record<string, string> = {
  matches: "AI 对局",
  training: "训练与模型",
  history: "训练记录",
  data: "数据管理",
  endings: "残局练习",
  settings: "搜索设置",
  review: "复盘设置",
  library: "本地棋谱",
  new: "新对局",
  save: "保存棋谱",
  fen: "局面 FEN",
  setup: "摆谱",
  exchange: "交换棋谱",
}
const sides = computed(() => sidesFor(game.value?.variant))
const reason: Record<string, string> = {
  five: "连五", full: "满盘", area: "数子",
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
    : (g.result === "1-0" ? sides.value[0] + "胜" : g.result === "0-1" ? sides.value[1] + "胜" : "和棋") +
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
const stoneTree = computed(() => placement.value && ["gumbel", "puct"].includes(game.value!.review_config.algorithm))
const route = computed(() => (stoneTree.value ? game.value!.review_config.algorithm :
  engine.value === "puct" ? config.value.algorithm || "puct" : "puct") as Route)
const engineLabel = computed(() => {
  if (engine.value === "puct") return routes[route.value].short
  if (engine.value !== "hybrid") return engines[engine.value]
  if (config.value.ab_nodes === 0) return "MCTS · 无 AB"
  return config.value.root_verify === false ? "MCTS · B" : engines.hybrid
})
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
  if (placement.value) return String(Math.round(r.score))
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
const timeline = ref<number[]>([])
const reviews = ref<MoveReview[]>([])
const reviewFailed = ref(false)
const reviewButton = computed(() => {
  const cfg = game.value?.review_config
  if (!cfg) return ""
  if (cfg.algorithm === "ab") return `${cfg.nnue === "follow" ? "AB" : "自选"} ${cfg.depth} 层`
  if (cfg.algorithm === "pattern") return "棋形评估"
  if (cfg.algorithm === "direct") return "策略网络"
  return cfg.algorithm === "hybrid" ? "MCTS" : routes[cfg.algorithm].short
})
const reviewLabel = computed(() => {
  const cfg = game.value?.review_config
  if (!cfg) return "复盘设置"
  if (cfg.algorithm === "ab") {
    const model = cfg.nnue === "follow" ? "跟随对局" : "单独指定"
    return `Alpha-Beta · ${model} · ${cfg.name} · 深度 ${cfg.depth}`
  }
  if (cfg.algorithm === "pattern") return "棋形评估 · 比较落点和对手最强应手的棋形分，仅供参考"
  if (cfg.algorithm === "direct") return "策略网络直出 · 跟随对局模型"
  const name = cfg.algorithm === "hybrid" ? engineLabel.value : routes[cfg.algorithm].short
  return `${name} · 跟随对局搜索设置`
})
const reviewSources = {
  root_scores: "全着法评分", tree: "搜索估值", verify: "根节点复核",
  child: "落子后补算", action_wdl: "着法胜和负预测", terminal: "终局结果", pattern: "棋形分差",
}
const grades = {best: "最佳", good: "好棋", normal: "一般", mistake: "失误", blunder: "臭棋"}
const reviewed = computed(() => new Map(reviews.value.map((row, i) => [timeline.value[i], row])))
function reviewTitle(id: number) {
  const row = reviewed.value.get(id)
  if (!row) return reviewFailed.value ? "暂时无法评估" : "正在评估"
  const budget = row.simulations ? `${minimax(route.value) ? "扩展" : "模拟"} ${row.simulations}` : ""
  const policy = row.policy_id === "bootstrap" ? "无权重引导" : row.policy_id
  const best = row.best === "pass" ? "停一手" : row.best
  return [reviewLabel.value, policy, budget, reviewSources[row.source]].filter(Boolean).join(" · ") +
    `\n${sides.value[0]}估算胜率 ${row.win.toFixed(1)}%\n` +
    `推荐 ${best} · 行棋方损失 ${row.loss.toFixed(1)} 个百分点`
}
function updateLine(g: Snapshot, reset: boolean) {
  // Moving back along a variation must preserve its continuation.
  if (!reset && (!g.cursor || timeline.value.includes(g.cursor))) return
  const list = [...g.line]
  const first = new Map<number, number>()
  g.tree.forEach(([parent], id) => {
    if (parent !== null && !first.has(parent)) first.set(parent, id)
  })
  let n = first.get(g.cursor)
  while (n !== undefined) {
    list.push(n)
    n = first.get(n)
  }
  let common = 0
  while (!reset && common < list.length && timeline.value[common] === list[common]) common++
  reviews.value = reviews.value.slice(0, common)
  timeline.value = list
}
watch(timeline, (line, _, cleanup) => {
  reviewFailed.value = false
  const leaf = line.at(-1)
  if (!leaf) return
  const review_id = game.value!.review_id
  let stale = false, timer: number
  cleanup(() => { stale = true; clearTimeout(timer) })
  async function refresh() {
    try {
      const offset = reviews.value.length
      const rows = await rpc<MoveReview[]>("review", { review_id, leaf, offset })
      if (stale) return
      reviews.value.push(...rows)
      if (reviews.value.length < line.length)
        timer = window.setTimeout(refresh, rows.length ? 120 : 60)
    } catch (e) {
      if (!stale) {
        reviewFailed.value = true
        notify("复盘失败，请检查复盘设置。" + String(e))
      }
    }
  }
  void refresh()
})
let timer: number, unlisten: (() => Promise<void>) | undefined
function notify(text: string) {
  message.value = text
  clearTimeout(timer)
  timer = window.setTimeout(() => (message.value = ""), 3400)
}
function accept(g: Snapshot, configuring = false) {
  if (game.value && g.seq <= game.value.seq) return
  const reset = g.review_id !== game.value?.review_id
  const changed = reset || g.cursor !== game.value?.cursor
  if (reset && (configuring || game.value?.version === g.version)) {
    // Regrade the displayed variation, even when stepping back before a fork.
    reviews.value = []
    timeline.value = [...timeline.value]
  } else if (changed) updateLine(g, reset)
  if (reset && g.review_config.warning) notify(g.review_config.warning)
  game.value = g
  if (changed) hint.value=""
  if (changed)
    nextTick(() => document.querySelector(".move.current")?.scrollIntoView({ block: "nearest" }))
}
async function rpc<T>(action: string, params: object = {}) {
  const reply = await invoke<{ data: T; error?: string; training_reply?: string }>("studio.action", {
    scope: "desktop",
    action,
    params: { version: game.value?.version ?? 0, ...params },
  })
  if (reply.error) throw new Error(reply.error)
  const handle = reply.training_reply
  if (!handle) return reply.data
  const parts: string[] = []
  try {
    let offset: number | null = 0
    while (offset !== null) {
      const chunk: { items: string[]; next: number | null } =
        await rpc("training.read_reply", { handle, offset })
      parts.push(...chunk.items)
      offset = chunk.next
    }
    return JSON.parse(parts.join("")) as T
  } finally {
    await rpc("training.close_reply", { handle })
  }
}
async function act(action: string, params: object = {}) {
  if (busy.value) return false
  busy.value = true
  try {
    const g = await rpc<Snapshot>(action, params)
    if(["new","import","load"].includes(action))practice.value=undefined
    accept(g, action === "configure")
    if (["connect", "load", "new", "import", "configure"].includes(action)) config.value = { mode: "auto", simulations: 256, bootstrap: false, ...g.config }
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
  if (dialog.value !== "setup" && !expired.value && g.result === "*" && !g.running && ai(g.turn === "b")) void start(true)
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
    hint.value="提示 · "+(placement.value ? m : m.slice(0,2)+" → "+m.slice(2))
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
const workspacePanel = ref<HTMLElement>()
watch(dialog, () => workspacePanel.value?.scrollTo(0, 0), { flush: "post" })
function closeDialog() {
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
function setupPosition(start: string) {
  if (busy.value || game.value?.running) return
  fen.value = start.trim() || "startpos"
  dialog.value = "setup"
}
async function applyPosition(start: string, reverse: boolean) {
  const current = game.value!
  if (busy.value || current.running) return
  if (start !== current.fen && !await act("new", { variant: current.variant, start })) return
  pending.value = false
  practice.value = undefined
  mode.value = "manual"
  flipped.value = reverse
  dialog.value = ""
}
function undo() {
  pending.value = false
  const g=game.value!
  if(practice.value&&g.line.length>=2&&g.turn===g.start.split(" ")[1]){
    void navigate(g.line.at(-3)??0)
  }else void act("undo")
}
async function configure(next: Config, nnue?: string, policy?: string) {
  if (await act("configure", { config: next, nnue, policy })) dialog.value = ""
}
async function configureReview(depth: number, nnue: string, nnue_int8: boolean) {
  if (await act("review.configure", { depth, nnue, nnue_int8 })) dialog.value = ""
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
  <div class="rail" :inert="!game || (!!dialog && !workspace)">
    <div class="brand"><span>♞</span>ChessAlpha</div>
    <div class="rail-links" role="navigation" aria-label="功能">
      <small>对弈</small>
      <button id="board-home" :class="{ active: !workspace }" @click="closeDialog"><Grid2X2/>棋盘</button>
      <button id="matches" :class="{ active: dialog==='matches' }" @click="openMatch()"><Swords/>AI 对局</button>
      <button id="endings" :class="{ active: dialog==='endings' }" @click="dialog='endings'"><Puzzle/>残局练习</button>
      <button id="library" :class="{ active: dialog==='library' }" @click="library()"><BookOpen/>棋谱库</button>
      <small>训练</small>
      <button id="training" :class="{ active: dialog==='training' }" @click="dialog='training'"><FlaskConical/>训练与模型</button>
      <button id="training-history" :class="{ active: dialog==='history' }" @click="dialog='history'"><History/>训练记录</button>
      <button id="data-hub" :class="{ active: dialog==='data' }" @click="dialog='data'"><Database/>数据管理</button>
    </div>
  </div>
  <header :inert="!!dialog">
    <nav v-if="game" aria-label="切换棋种">
      <button v-for="(label, key) in variants" :key="key" :data-variant="key"
        :aria-pressed="game.variant === key" :class="{ active: game.variant === key }"
        @click="game.variant !== key && fresh(key)">
        <span class="variant-mark" aria-hidden="true">{{ marks[key] }}</span>{{ label }}
      </button>
    </nav>
    <div class="tools">
      <button v-if="game" id="new" class="new-game" @click="openPosition('new')"><Plus/>新对局</button>
    </div>
  </header>
  <main v-if="game" :inert="!!dialog" :data-version="game.version" :data-running="game.running" :data-result="game.result">
    <section class="arena" :class="{ western: game.variant !== 'xiangqi', placement }">
      <template v-for="(black, index) in [!flipped, flipped]" :key="index">
        <div class="player" :class="{ active: game.result === '*' && black === (game.turn === 'b') }">
          <span class="avatar" :class="{ dark: black }"><Cpu v-if="ai(black)" /><User v-else /></span>
          <strong>{{ ai(black) ? "ChessAlpha" : "本地棋手" }}</strong>
          <small>{{ sides[Number(black)] }}</small>
          <span v-if="game.last_move && black !== (game.turn === 'b')" class="last-play"
            :data-move="game.last_move" role="status">
            <small>上一步</small>
            <template v-if="placement">{{ game.last_move === "pass" ? "停一手" : game.last_move }}</template>
            <template v-else>{{ game.last_move.slice(0, 2) }} <ArrowRight /> {{ game.last_move.slice(2) }}</template>
          </span>
          <button v-if="!index" class="icon" title="翻转棋盘" id="flip" @click="flipped = !flipped">
            <RefreshCw />翻转
          </button>
          <button v-else id="undo" class="icon" :disabled="game.cursor === 0" @click="undo">
            <RotateCcw />悔棋
          </button>
        </div>
        <Board v-if="!index" :game="game" :flipped="flipped"
          :locked="busy || game.running || expired" @play="playMove" />
      </template>
    </section>
    <aside>
      <section v-if="practice" class="panel setup practice">
        <div class="row"><strong>{{practice.title}}</strong>
          <button v-if="game.variant === 'go'" :disabled="busy || game.running || game.result !== '*'" @click="playMove('pass')">停一手</button><button class="icon" @click="dialog='endings'">换题</button></div>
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
          <div class="position-tools">
            <button v-if="game.variant === 'go' && game.result === '*'" id="go-pass" class="icon"
              :disabled="busy || game.running" @click="playMove('pass')">停一手</button>
            <button id="setup-position" class="icon" :disabled="busy || game.running" @click="setupPosition(game.fen)">
              <Pencil />摆谱
            </button>
            <button class="icon" title="局面 FEN" @click="openPosition('fen')">FEN</button>
          </div>
        </div>
        <div class="row">
          <label for="mode">对局模式</label>
          <select id="mode" v-model="mode" :disabled="game.running" @change="chooseMode">
            <option value="black">人机 · 我执{{ sides[0] }}</option>
            <option value="white">人机 · 我执{{ sides[1] }}</option>
            <option value="manual">本地双人</option>
            <option value="both">AI 自动作战</option>
          </select>
        </div>
        <div class="rules-note" v-if="placement">
          <template v-if="game.points">
            黑 {{ game.points[0] }} · 白 {{ game.points[1] }}（含贴目）
            <div v-if="game.life" id="life-status" title="红叉标记判死的棋子。未定棋子留在盘上计分，争议局面可悔棋继续。">
              判死 {{ game.life.dead.length }} 子 · 确活 {{ game.life.alive.length }} 子 · 未定保留 {{ game.life.unsettled.length }} 子
            </div>
          </template>
          <template v-else-if="game.variant === 'go'">19 路 · 黑贴 7.5 目 · 双方停手后自动判定死活并数子</template>
          <template v-else>15 路 · 自由规则 · 连成五子或以上即胜</template>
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
        <div v-if="stoneTree" class="sub">{{ routes[route].name }} · {{ hasPolicy ? "策略网络" : "棋形引导" }} · {{ config.simulations }} 次模拟上限</div>
        <div v-else-if="placement && hasPolicy" class="sub">策略网络直出 · 仅比较合法落点</div>
        <div v-else-if="placement" class="sub">单步棋形评估 · {{ game.variant === 'go' ? "提子、救子与气" : "连线与防守" }}</div>
        <div v-else class="sub" :title="game.model_id">
          {{ engineLabel }}
          · {{ engine === "puct" && !config.bootstrap ? "策略网络" : game.model_id === "classical-v1" ? "基础评估" : "NNUE" }} · {{ config.threads }} 线程 · {{ config.time_ms / 1000 }} 秒
        </div>
        <div v-if="report?.model_id && report.model_id !== game.model_id && !placement" class="sub">
          历史分析 · {{ report.model_id }}
        </div>
        <div class="metrics">
          <div>
            <label>{{ placement ? (hasPolicy || stoneTree ? "价值 × 100" : "落点评分") : "局面分" }}</label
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
        <NetworkPrediction v-if="report" :prediction="report" label="行棋方网络预测" />
        <NnueDetails v-if="game.nnue?.breakdown && (engine === 'ab' || config.bootstrap || (engine === 'hybrid' && config.ab_nodes !== 0))"
          :data="game.nnue" :fast="config.nnue_int8 !== false" />
        <div v-if="report?.mode" class="tree-stats" id="tree-stats" :title="report.policy_id">
          <span>{{ minimax(route) ? "扩展" : "模拟" }} {{ report.simulations }} · 估值 {{ report.requests }}</span>
          <span>{{ report.inference_gpu != null ? "GPU " + report.inference_gpu : "CPU" }} · 批量 {{ report.effective_batch?.toFixed(1) }}<template v-if="report.mode === 'hybrid'"> · B {{ ((report.b_rate ?? 0)*100).toFixed(1) }}%</template></span>
          <div v-if="report.halving">根候选 {{ report.halving.join(" → ") }}</div>
          <div v-if="report.ubfm_expansions != null">UBFM {{ report.ubfm_expansions }} · Descent {{ report.descent_expansions }}
            <template v-if="report.solved != null"> · 已证{{ ["负", "和", "胜"][report.solved + 1] }} · {{ report.proof_distance }} 手</template>
          </div>
          <div v-if="report.mode === 'hybrid'">
            D · {{ report.d_depth }} 层 · {{ decisions[report.d_reason ?? ''] ?? '搜索中' }}
            <template v-if="report.d_reason === 'stable_lead'">{{ report.champion }} → {{ report.bestmove }}</template>
          </div>
        </div>
        <div class="pv" id="pv">
          <label>主变化</label
          ><span>{{ report?.pv.map(m => m === "pass" ? "停一手" : m).join("  ") || (game.running ? "正在搜索…" : "等待分析") }}</span>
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
          <div class="review-tools">
            <button id="review-settings" class="icon" :title="reviewLabel" :aria-label="'复盘设置 · ' + reviewButton"
              @click="dialog = game.review_config.algorithm === 'ab' ? 'review' : 'settings'">
              <Settings2 />{{ reviewButton }}
            </button>
            <button id="save" class="icon" @click="openSave"><Save />保存</button>
          </div>
        </div>
        <WinCurve v-if="timeline.length" :label="reviewLabel" :rows="reviews" :length="timeline.length"
          :side="sides[0]!" :cursor="game.line.length" :failed="reviewFailed"
          @jump="ply => navigate(ply ? timeline[ply - 1]! : 0)" />
        <div class="sheet">
          <div class="table-head">
            <span>回合</span><span>{{ sides[startsBlack ? 1 : 0] }}</span
            ><span>{{ sides[startsBlack ? 0 : 1] }}</span>
          </div>
          <div v-if="!timeline.length" class="empty">{{ placement ? "点击交叉点落子" : "点击棋子，再选择落点" }}</div>
          <div class="turn" v-for="i in Math.ceil(timeline.length / 2)" :key="i">
            <span>{{ i }}.</span>
            <button
              v-for="id in timeline.slice((i - 1) * 2, i * 2)"
              :key="id"
              class="move"
              :title="reviewTitle(id)"
              :class="{ current: id === game.cursor }"
              @click="navigate(id)"
            >
              <span class="notation">{{ game.tree[id]![1] === "pass" ? "停一手" : game.tree[id]![1] }}</span>
              <span v-if="reviewed.has(id)" class="grade" :class="reviewed.get(id)!.grade">{{
                grades[reviewed.get(id)!.grade]
              }}</span>
              <span v-else class="waiting">{{ reviewFailed ? "—" : "…" }}</span>
            </button>
          </div>
        </div>
        <div v-if="choices.length > 1" class="branches">
          分支<button v-for="c in choices" :key="c.id" @click="navigate(c.id)">{{ c.move === "pass" ? "停一手" : c.move }}</button>
        </div>
        <div class="playback">
          <button :disabled="!game.cursor" title="开局" id="first" @click="navigate(0)">
            <ChevronsLeft />
          </button>
          <button :disabled="!game.cursor" title="上一步" @click="navigate(game.tree[game.cursor]![0]!)">
            <ChevronLeft />
          </button>
          <button :disabled="!choices.length" title="下一步" @click="navigate(timeline[game.line.length]!)">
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
  <div v-if="dialog && game" ref="workspacePanel" class="overlay" :class="{ workspace }" @click.self="closeDialog">
    <section class="panel modal" :role="workspace ? 'region' : 'dialog'" :aria-label="titles[dialog]" :data-page="dialog" :class="{duel:dialog==='matches'||dialog==='setup',wide:dialog==='settings'||dialog==='training'||dialog==='history'||dialog==='endings'||dialog==='library'}">
      <div class="row">
        <h3>{{ titles[dialog] }}<small v-if="dialog === 'setup'">{{ variants[game.variant] }}</small></h3>
        <button class="icon" title="关闭" @click="closeDialog"><X /></button>
      </div>
      <Matches v-if="dialog==='matches'" :game="game" :target="matchTarget" :rpc="rpc" @preview="preview" />
      <PositionEditor v-if="dialog === 'setup'" :game="game" :initial="fen" :flipped="flipped"
        :rpc="rpc" :busy="busy" @apply="applyPosition" @cancel="closeDialog" @notify="notify" />
      <Training v-if="['training','history','data'].includes(dialog)" :history="dialog!=='training'" :datasets="dialog==='data'"
        :variant="game.variant" :rpc="rpc" @play="modelGame" @preview="preview" @test="openMatch"
        @view="dialog=$event"/>
      <Endgames v-if="dialog==='endings'" :game="game" :rpc="rpc" @open="beginEnding" @training="dialog='training'"/>
      <ReviewSettings v-if="dialog === 'review'" :game="game" :rpc="rpc" :busy="busy" @apply="configureReview" />
      <SearchSettings v-if="dialog === 'settings'" :game="game" :rpc="rpc" :busy="busy" @apply="configure" />
      <template v-if="dialog === 'new' || dialog === 'fen'">
        <label
          >{{ variants[game.variant] }} ·
          {{ dialog === "new" ? "起始 FEN（留空使用标准开局）" : "当前 FEN" }}
          <textarea id="fen" v-model="fen" rows="4" spellcheck="false"></textarea>
        </label>
        <p v-if="placement">X 表示黑子，x 表示白子。行棋方 w 为黑方，b 为白方。数字表示连续空点。</p>
        <p>新对局会替换当前棋盘，请先保存棋谱。单独导入 FEN 不含此前的重复局面记录。</p>
        <button v-if="dialog === 'fen'" @click="copyFen"><Copy />复制 FEN</button>
        <button id="edit-position" :disabled="busy || game.running" @click="setupPosition(fen)"><Pencil />摆谱</button>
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
