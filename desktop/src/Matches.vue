<script setup lang="ts">
import InferenceSettings from "./InferenceSettings.vue"
import ModelSelect from "./ModelSelect.vue"
import { computed, onMounted, onUnmounted, ref } from "vue"
import { ChevronRight, Pause, Play, RefreshCw, Settings2, Square, Swords } from "lucide-vue-next"
import { rcasDefaults, rcasFields, routes, minimax, dualModes, singleTree, helpText, type Route } from "./routes"
import Board from "./Board.vue"
import NetworkPrediction from "./NetworkPrediction.vue"
import { type NetworkShape, type MatchTarget, type Prediction, type Snapshot, type Variant } from "./model"

const props = defineProps<{
  game: Snapshot
  target?: MatchTarget
  rpc: <T>(action: string, params: object) => Promise<T>
}>()
const emit = defineEmits<{ preview: [record: object] }>()
const modes = {
  direct: "策略直出 · 无搜索",
  ab: "Alpha-Beta", hybrid: "MCTS · B+D", puct: "独立算法 · 五条路线",
  fast_mcts: "快速 MCTS · 基线", random: "随机走子 · 基线",
}
import { variants, intersection, sidesFor } from "./model"
const stoneModes = { puct: "树搜索 · PUCT / Gumbel", pattern: "棋形评估", direct: modes.direct, random: modes.random }
const modeName = (p: Player) => p.mode === "pattern" ? stoneModes.pattern : modes[p.mode]
const phases = {
  preparing: "正在准备模型与推理设备",
  running: "对局中", paused: "已暂停", stopping: "正在停止", stopped: "已停止",
  done: "对局结束", failed: "对局失败",
}
const reasons: Record<string, string> = {
  five: "连五", area: "数子", full: "满盘", checkmate: "将死", stalemate: "无合法着法", threefold: "三次重复", move_limit: "无进展",
  perpetual_check: "长将判负", insufficient_material: "子力不足", truncated: "达到步限",
}
type Model = { algorithm?: Route; training_method?: string; architecture?: NetworkShape; outputs?: string[]; key: string; name: string; kind: "policy" | "nnue"; job?: string; round?: number }
type Player = typeof rcasDefaults & {
  mode: keyof typeof modes | "pattern"
  seed: number | ""
  algorithm: Route
  dual_mode: string
  gumbel_candidates: number
  gumbel_scale: number
  descent_ratio: number
  policy_bonus: number
  proof_bonus: number
  uncertainty: number
  policy: string | null
  nnue: string | null
  nnue_int8: boolean
  moves_left_bonus: number
  draw_bias: number
  depth: number
  simulations: number | string
  names?: { policy?: string; nnue?: string }
}
type Series = {
  state: keyof typeof phases
  config: {
    players: Player[]
    variant: Variant
    start: string
    games: number
    plies: number
    threads: number
    time_ms: number
    budget: "both" | "time" | "simulations"
    simulations: number
    inference_gpu: number
    inference_batch: number
  }
  error?: string
  board: Pick<Snapshot, "variant" | "turn" | "fen" | "legal_moves" | "last_move" | "ply" | "life" | "points">
  game: number
  first: number
  wins: number[]
  draws: number
  truncated: number
  stats: (Prediction & { moves: number; elapsed_ms: number; inference_gpu: number; inference_batch: number; effective_batch?: number; requests?: number; simulations?: number })[]
  results: { first: number; winner: number | null; reason: string; plies: number }[]
}
const letter = (index: number) => index === 0 ? "A" : "B"
const colour = (v: Variant, i = 0) => sidesFor(v)[i][0]
const defaults = (mode: Player["mode"]): Player => ({
  mode, seed: "", policy: null, nnue: null, nnue_int8: true, depth: 5, simulations: 128,
  ...rcasDefaults, moves_left_bonus: .03, draw_bias: 0, algorithm: "puct", dual_mode: "parallel",
  gumbel_candidates: 16, gumbel_scale: 1, descent_ratio: .35, policy_bonus: .35, proof_bonus: .03, uncertainty: .15,
})
const form = ref<Series["config"]>({
  variant: props.game.variant, start: "startpos", games: 2, plies: 512, threads: 2,
  budget: "both", simulations: 128, inference_gpu: -1, inference_batch: 0,
  time_ms: 250, players: [defaults("ab"), defaults("hybrid")],
})
const models = ref<Model[]>([])
// Keep the optional baseline count independent of the other routes' defaults.
const fastSimulations = ref(["", ""])
const fastBudget = (index: number) => fastSimulations.value[index].replace(/^0+/, "")
const position = ref("standard")
const fen = ref(props.game.fen)
const series = ref<Series>()
const editing = ref(false)
const busy = ref(false)
const error = ref("")
const flipped = ref(false)
const review = ref<number>()
const active = computed(() => ["preparing", "running", "paused", "stopping"].includes(series.value?.state ?? ""))
const turn = computed(() => series.value!.first ^ Number(series.value!.board.turn === "b"))
const score = computed(() => series.value?.wins.map(w => w + series.value!.draws / 2).join(" : "))
const usesSharedLimits = (p: Player) => p.mode !== "random" && p.mode !== "direct" && p.mode !== "pattern"
const usesPolicy = (p: Player) => p.mode === "hybrid" || p.mode === "puct" || p.mode === "direct"
const usesModels = (p: Player) => p.mode === "ab" || usesPolicy(p)
const usesNNUE = (p: Player) => !intersection(form.value.variant) && (p.mode === "ab" || p.mode === "hybrid" || (p.mode === "puct" && !p.policy))
const route = (p: Player) => p.mode === "puct" ? p.algorithm : "puct"
const independent = computed(() => form.value.players.every(p => p.mode === "fast_mcts" ||
  p.mode === "hybrid" || (p.mode === "puct" && !minimax(route(p)))))
const budget = computed(() => independent.value ? form.value.budget : "both")
const hasPolicy = computed(() => form.value.players.some(p => usesPolicy(p) && p.policy))
const serial = computed(() => !form.value.players.some(p => usesPolicy(p) && p.mode !== "direct" && p.policy))
function supports(p: Player, output: string) {
  if (intersection(form.value.variant) || p.mode === "direct" || route(p) !== "puct") return false
  const names = models.value.find(m => m.key === p.policy)?.outputs
  return usesPolicy(p) && !!p.policy && (!names || names.includes(output))
}
const selected = computed(() => form.value.players.flatMap(p =>
  [usesNNUE(p) && p.nnue, usesPolicy(p) && p.policy].filter((k): k is string => !!k)))
const missing = computed(() => selected.value.some(k => !models.value.some(m => m.key === k)))
const needsPolicy = computed(() => form.value.players.some(p => p.mode === "direct" && !p.policy))
const converting = computed(() => selected.value.some(k => k.startsWith("pt:")))
const loading = ref(false)
const target = ref(props.target)
const identical = computed(() => {
  if (form.value.players.some(p => p.mode === "random")) return false
  const compare = (p: Player, index: number) => p.mode === "direct" ? [p.mode, p.policy]
    : p.mode === "fast_mcts" ? [p.mode, budget.value === "both" && fastBudget(index)] : [
    p.mode, route(p),
    route(p) === "rcas" && rcasFields.map(f => p[f.key]),
    route(p) === "gumbel" && [p.gumbel_candidates, p.gumbel_scale],
    route(p) === "athenan_plus" && [p.dual_mode, !singleTree(p.dual_mode) && p.descent_ratio, p.policy_bonus, p.proof_bonus, p.uncertainty],
    usesNNUE(p) && p.nnue, p.mode !== "ab" && p.policy, p.mode !== "ab" && budget.value === "both" && p.simulations,
    p.mode !== "puct" && p.depth, usesNNUE(p) && !!p.nnue && p.nnue_int8,
    supports(p, "moves_left") && p.moves_left_bonus, supports(p, "draw") && p.draw_bias,
  ]
  return JSON.stringify(compare(form.value.players[0], 0)) === JSON.stringify(compare(form.value.players[1], 1))
})
function describe(p: Player) {
  if (p.mode === "pattern") return "单步棋形评估"
  if (p.mode === "direct") return p.names?.policy
  if (p.mode === "random") return "等概率抽取合法着法 · 种子 " + p.seed
  if (p.mode === "fast_mcts") return "基础评估 · " + (p.simulations ? p.simulations + " 次模拟上限" : "不限模拟次数")
  return [
    usesNNUE(p) && (p.nnue ? p.names!.nnue : "基础评估"),
    p.nnue && (p.nnue_int8 ? "INT8" : "FP32"),
    p.mode !== "ab" && (p.policy ? p.names!.policy : "无权重引导"),
    p.mode !== "puct" && "深度 " + p.depth,
    p.mode !== "ab" && !!p.simulations && p.simulations + (minimax(route(p)) ? " 次扩展" : " 次模拟"),
    route(p) === "rcas" && "筛查 " + p.rcas_depth + " 层 · 触发 " + p.rcas_gap + " 分 · 引导 " + p.rcas_guidance,
    route(p) === "athenan_plus" && dualModes[p.dual_mode],
    supports(p, "moves_left") && "步数偏好 " + p.moves_left_bonus,
    supports(p, "draw") && "和棋偏好 " + p.draw_bias,
  ].filter(Boolean).join(" · ")
}
let timer: number
let alive = true
async function configure() {
  error.value = ""
  review.value = undefined
  const cfg = series.value?.config
  if (target.value) {
    form.value.variant = target.value.variant
  } else if (cfg) {
    fastSimulations.value = cfg.players.map(p => p.mode === "fast_mcts" && p.simulations ? String(p.simulations) : "")
    form.value = {
      ...cfg, time_ms: cfg.time_ms || 250, simulations: cfg.simulations || 128,
      players: cfg.players.map(p => p.mode === "fast_mcts" ? defaults(p.mode) : { ...defaults(p.mode), ...p, simulations: p.simulations || 128 }),
    }
    position.value = cfg.start === "startpos" ? "standard" : "custom"
    if (position.value === "custom") fen.value = cfg.start
  }
  editing.value = true
  await refreshModels()
}
async function refreshModels(changeVariant = false) {
  const variant = form.value.variant
  if (changeVariant) {
    target.value = undefined
    for (const p of form.value.players) p.policy = p.nnue = null
  }
  if (variant !== props.game.variant && position.value === "current") position.value = "standard"
  error.value = ""
  if (intersection(variant)) {
    if (changeVariant || form.value.players.some(p => !(p.mode in stoneModes)))
      form.value.players = [defaults("pattern"), defaults("random")]
  } else if (form.value.players.some(p => p.mode === "pattern")) form.value.players = [defaults("ab"), defaults("hybrid")]
  loading.value = true
  try {
    const rows = await props.rpc<Model[]>("match.models", { variant, checkpoints: true })
    if (form.value.variant !== variant) return
    models.value = rows
    const t = target.value
    if (t) {
      const model = rows.find(m => t.key ? m.key === t.key : m.job === t.job && (!t.round || m.round === t.round))
      if (!model) {
        error.value = t.job ? "该任务尚无可用检查点，保存后请刷新模型。" : "该版本已不可用，请重新选择模型。"
        return
      }
      const a = defaults(intersection(variant) && !model.algorithm ? "direct" : model.kind === "policy" ? "puct" : "ab")
      if (model.training_method === "trajectory") a.moves_left_bonus = 0
      if (model.algorithm && routes[model.algorithm]) {
        a.algorithm = model.algorithm
        a.simulations = routes[a.algorithm].budget
      }
      a[model.kind] = model.key
      form.value.players = [a, defaults(intersection(variant) ? "pattern" : "ab")]
      target.value = undefined
    }
  } catch (e) {
    error.value = String(e)
  } finally {
    loading.value = false
  }
}
let request = 0
async function action(name: string, params: object = {}) {
  const id = ++request
  clearTimeout(timer)
  busy.value = name !== "status"
  error.value = ""
  try {
    const state = await props.rpc<Series | { state: "idle" }>("match." + name, params)
    if (!alive || id !== request) return
    if (state.state === "idle") {
      await configure()
      return
    }
    series.value = state
    if (target.value) {
      if (!active.value) return await configure()
      error.value = "已有 AI 对局正在进行。请先结束当前测试。"
      target.value = undefined
    }
    editing.value = false
  } catch (e) {
    if (id === request) error.value = String(e)
  } finally {
    if (alive && id === request) {
      busy.value = false
      if (active.value) timer = window.setTimeout(() => action("status"), 160)
    }
  }
}
function start() {
  if (busy.value || loading.value || target.value || missing.value || needsPolicy.value) return
  const start = position.value === "standard" ? "startpos"
    : position.value === "current" ? props.game.fen : fen.value.trim()
  const players = form.value.players.map((p, i) => {
    if (p.mode === "direct") return { mode: p.mode, policy: p.policy }
    if (p.mode === "random") return { mode: p.mode, seed: p.seed === "" ? undefined : p.seed }
    if (p.mode === "fast_mcts") return { mode: p.mode, simulations: fastBudget(i) || undefined }
    return { ...p, nnue: usesNNUE(p) ? p.nnue : null, policy: usesPolicy(p) ? p.policy : null }
  })
  void action("start", { ...form.value, start, players, budget: budget.value,
    inference_gpu: hasPolicy.value ? form.value.inference_gpu : -1,
    inference_batch: hasPolicy.value && form.value.inference_gpu >= 0 && !serial.value ? form.value.inference_batch : 0 })
}
function chooseOther() {
  target.value = undefined
  error.value = ""
}
async function openRecord() {
  try {
    emit("preview", await props.rpc<object>("match.record", { index: review.value }))
  } catch (e) {
    error.value = String(e)
  }
}
onMounted(() => action("status"))
onUnmounted(() => {
  alive = false
  clearTimeout(timer)
})
</script>

<template>
  <form v-if="editing" class="match-form" @submit.prevent="start">
    <div class="row">
      <label>棋种
        <select v-model="form.variant" id="match-variant" :disabled="loading" @change="refreshModels(true)">
          <option v-for="(name, key) in variants" :key="key" :value="key">{{ name }}</option>
        </select>
      </label>
      <label>起始局面
        <select id="match-position" v-model="position">
          <option value="standard">标准开局{{ form.games > 2 ? "和不同开局分支" : "" }}</option>
          <option v-if="form.variant === game.variant" value="current">当前棋盘（仅 FEN）</option>
          <option value="custom">自定义 FEN</option>
        </select>
      </label>
      <label>测试局数
        <select v-model="form.games" id="match-games">
          <option :value="1">单局 · A 执{{ colour(form.variant) }}</option>
          <option v-for="n in [2, 4, 10, 20, 40]" :key="n" :value="n">{{ n }} 局 · {{ n / 2 }} 组换边</option>
        </select>
      </label>
    </div>
    <textarea v-if="position === 'custom'" id="match-fen" aria-label="起始 FEN"
      v-model="fen" required rows="2" spellcheck="false" />
    <small v-if="intersection(form.variant)">黑方先行，棋形评估逐一比较合法落点。可与随机落子换边测试。</small>
    <small v-else-if="form.players.some(p => !usesSharedLimits(p) || !usesModels(p))">搜索限时和线程数不影响策略直出或随机走子。建议多局换边，并关注截断局数。</small>
    <small v-else>比较搜索算法时可选同一权重，交换先后手。每次扩展会评估全部合法后续，建议统一限时并查看实际用时。</small>
    <div v-if="independent" class="row">
      <label>评测预算
        <select v-model="form.budget" id="match-budget">
          <option value="both">双上限 · 先到为准</option>
          <option value="simulations">固定模拟次数 · 不限时</option>
          <option value="time">固定时间 · 不限模拟次数</option>
        </select>
      </label>
      <label v-if="budget === 'simulations'">双方每步模拟次数
        <input v-model.number="form.simulations" id="match-count" type="number" min="1" max="1000000" required />
      </label>
      <small v-if="budget === 'simulations'">统一搜索次数，比较同等模拟预算下的表现。</small>
      <small v-else-if="budget === 'time'">统一搜索时限，比较实战表现和每步完成的模拟数。</small>
    </div>
    <small v-else>双方都选择 PUCT、Gumbel、融合或快速 MCTS 后，可固定双方模拟次数或时间。</small>
    <div class="contestants">
      <section v-for="(player, i) in form.players" :key="i">
        <div class="row">
          <h3><b class="badge" :class="{ bronze: i }">{{ letter(i) }}</b>AI {{ letter(i) }}</h3>
          <small>首局执{{ colour(form.variant, i) }}</small>
        </div>
        <label>走子方式
          <select :id="'match-mode-' + i" v-model="player.mode">
            <option v-for="(name, key) in (intersection(form.variant) ? stoneModes : modes)" :key="key" :value="key">{{ name }}</option>
          </select>
        </label>
        <small v-if="player.mode === 'pattern'">{{ form.variant === "go" ? "优先提子和救子，避免自紧气。" : "比较各方向的连线机会，优先取胜或阻止对手连五。" }}</small>
        <template v-else-if="player.mode === 'random'">
          <small>每步从所有合法着法中等概率抽取，不使用模型或搜索。</small>
          <label>随机种子（可选）
            <input :id="'match-seed-' + i" type="number" v-model.number="player.seed"
              min="0" max="2147483647" step="1" placeholder="留空自动生成" />
          </label>
          <small>固定种子可在相同局次、执色和局面序列下重复抽样。每局独立抽样。</small>
        </template>
        <template v-else-if="player.mode === 'fast_mcts'">
          <small>各着法初始概率相同，用基础评估判断局面，按访问次数选招。无需模型。</small>
          <label v-if="budget === 'both'">每步模拟次数（可选）
            <input :id="'match-fast-' + i" type="text" inputmode="numeric" pattern="[0-9]*"
              v-model.trim="fastSimulations[i]" placeholder="留空不限次数" title="请输入非负整数，留空或填 0 表示不限次数" />
          </label>
          <small v-if="budget === 'both'">留空或填 0 时只按时间搜索。填写正整数后，达到次数或每步限时就走子。所有线程合计计数。</small>
        </template>
        <template v-else-if="player.mode === 'puct'">
          <label>算法路线
            <select :id="'match-route-' + i" v-model="player.algorithm"
              @change="player.simulations = routes[player.algorithm].budget">
              <option v-for="(r, key) in (intersection(form.variant) ? { puct: routes.puct, gumbel: routes.gumbel } : routes)" :key="key" :value="key">{{ r.name }}</option>
            </select>
          </label>
          <small>{{ routes[player.algorithm].hint }}</small>
          <details v-if="player.algorithm === 'rcas'">
            <summary>反驳搜索 · {{ player.rcas_depth }} 层筛查</summary>
            <label v-for="f in rcasFields" :key="f.key" :title="helpText[f.key]">{{ f.name }}
              <input type="number" v-model.number="player[f.key]" :min="f.min" :max="f.max" :step="f.key === 'rcas_guidance' ? 'any' : 1" required />
            </label>
            <small>分差使用引擎评分。预测引导仅对 RCAS 模型生效，设为 0 可对照。</small>
          </details>
          <details v-if="player.algorithm === 'athenan_plus'">
            <summary>增强参数 · {{ dualModes[player.dual_mode] }}</summary>
            <label>双树调度<select v-model="player.dual_mode">
              <option v-for="(name, key) in dualModes" :key="key" :value="key">{{ name }}</option>
            </select></label>
            <small>{{ helpText.dual_mode }}</small>
            <label v-if="!singleTree(player.dual_mode)" :title="helpText.descent_ratio">Descent 预算占比
              <input type="number" v-model.number="player.descent_ratio" min="0" max="0.9" step="any" required /></label>
            <label :title="helpText.policy_bonus">策略引导强度<input type="number" v-model.number="player.policy_bonus" min="0" max="5" step="any" required /></label>
            <label :title="helpText.proof_bonus">胜负证明引导<input type="number" v-model.number="player.proof_bonus" min="0" max="2" step="any" required /></label>
            <label :title="helpText.uncertainty">估值变化奖励<input type="number" v-model.number="player.uncertainty" min="0" max="2" step="any" required /></label>
          </details>
          <details v-if="player.algorithm === 'gumbel'">
            <summary>淘汰参数 · {{ player.gumbel_candidates }} 候选</summary>
            <label :title="helpText.gumbel_candidates">根候选上限<input type="number" v-model.number="player.gumbel_candidates" min="2" max="128" required /></label>
            <label :title="helpText.gumbel_scale">价值缩放<input type="number" v-model.number="player.gumbel_scale" min=".01" max="10" step="any" required /></label>
          </details>
        </template>
        <label v-if="usesNNUE(player)">局面评估
          <ModelSelect :models="models.filter(m => m.kind === 'nnue')" :id="'match-nnue-' + i" v-model="player.nnue">
            <option :value="null">基础评估</option>
          </ModelSelect>
        </label>
        <label v-if="usesNNUE(player) && player.nnue" class="precision">
          <input type="checkbox" :id="'match-int8-' + i" v-model="player.nnue_int8" />NNUE 隐藏层 INT8 推理
        </label>
        <label v-if="usesPolicy(player)">策略与价值
          <ModelSelect :models="models.filter(m => m.kind === 'policy')" :id="'match-policy-' + i" v-model="player.policy">
            <option :value="null">{{ player.mode === "direct" ? "请选择策略模型" : "无权重引导" }}</option>
          </ModelSelect>
        </label>
        <small v-if="player.mode === 'direct'">每步只用一次网络预测，选择概率最高的合法着法。可用于测试单轨迹成对策略改进训练出的网络。</small>
        <small v-if="player.mode === 'puct' && player.algorithm !== 'rcas' && player.policy">独立搜索直接使用策略网络的价值输出。切换「策略直出」可单独测试网络。</small>
        <details v-if="supports(player, 'moves_left') || supports(player, 'draw')">
          <summary>ONNX 搜索偏好</summary>
          <label v-if="supports(player, 'moves_left')">剩余步数偏好 · 0 关闭
            <input :id="'match-moves-' + i" type="number" v-model.number="player.moves_left_bonus" min="0" max="0.2" step="any" required />
          </label>
          <label v-if="supports(player, 'draw')">和棋偏好 · 正值求和，负值避和
            <input :id="'match-draw-' + i" type="number" v-model.number="player.draw_bias" min="-0.5" max="0.5" step="any" required />
          </label>
          <small>只在模型有对应输出时生效。步数偏好越大，优势时越追求快赢，劣势时越倾向延长抵抗。</small>
        </details>
        <div class="row" v-if="usesModels(player) && usesSharedLimits(player)">
          <label v-if="player.mode !== 'puct'">{{ player.mode === "ab" ? "最大深度" : "根复核深度" }}
            <input :id="'match-depth-' + i" type="number" v-model.number="player.depth" min="1" max="32" required />
          </label>
          <label v-if="player.mode !== 'ab' && budget === 'both'">{{ minimax(route(player)) ? "每步扩展上限" : "每步模拟上限" }}
            <input :id="'match-sims-' + i" type="number" v-model.number="player.simulations" min="1" max="1000000" required />
          </label>
        </div>
      </section>
    </div>
    <InferenceSettings v-if="hasPolicy" v-model:device="form.inference_gpu" v-model:batch="form.inference_batch" :serial="serial" :placement="intersection(form.variant)" />
    <div class="row">
      <template v-if="form.players.some(usesSharedLimits)">
        <label v-if="budget !== 'simulations'">每步搜索限时（毫秒）<input type="number" id="match-ms" v-model.number="form.time_ms" min="10" max="60000" required /></label>
        <label v-if="!intersection(form.variant)">每方搜索线程<input type="number" id="match-threads" v-model.number="form.threads" min="1" max="8" required /></label>
      </template>
      <label>每局步限（半回合）<input type="number" id="match-plies" v-model.number="form.plies" min="1" max="1024" required /></label>
    </div>
    <button v-if="target && !loading" type="button" @click="chooseOther">改为手动配置双方</button>
    <p v-else-if="needsPolicy" class="warning">策略直出需要选择策略模型。可在「训练与模型」中训练或导入。</p>
    <p v-else-if="missing" class="warning">所选模型或检查点已更新，请重新选择。</p>
    <p v-else-if="converting">开始时锁定检查点，在 CPU 上临时转换。训练继续运行，测试不会新增模型版本。</p>
    <p v-else-if="identical" class="warning">两方配置相同。选择不同模型、搜索方式或深度可比较效果。</p>
    <p v-else>每组两局使用相同开局并交换执色。达到步限仍未结束的对局单独统计。</p>
    <div class="row">
      <button id="match-refresh" type="button" :disabled="busy || loading" @click="refreshModels()"><RefreshCw />刷新模型</button>
      <button v-if="series" type="button" @click="editing = false">返回比分</button>
      <small v-else>测试不会更改主棋盘或已选用的模型。</small>
      <button id="match-start" class="primary" :disabled="busy || loading || !!target || missing || needsPolicy" type="submit"><Swords />开始对局</button>
    </div>
  </form>

  <div v-else-if="series && !series.board" id="match-live" :data-state="series.state">
    <p role="status">{{ series.error || phases[series.state] }}</p>
    <button v-if="active" id="match-stop" @click="action('stop')" :disabled="busy || series.state === 'stopping'">取消测试</button>
    <button v-else id="match-configure" @click="configure">重新配置</button>
  </div>
  <div v-else-if="series" id="match-live" :data-state="series.state">
    <div class="scoreboard">
      <div v-for="(p, i) in series.config.players" :key="i" :class="{ right: i }">
        <h3>AI {{ letter(i) }} · {{ p.mode === "puct" ? routes[p.algorithm].name : modeName(p) }}</h3>
        <small :title="describe(p)">{{ describe(p) }}</small>
      </div>
      <strong id="match-score">{{ score }}</strong>
    </div>
    <div class="live-grid">
      <div class="watch">
        <div class="row">
          <strong>{{ variants[series.config.variant] }} · 第 {{ series.game }} / {{ series.config.games }} 局</strong>
          <button class="icon" @click="flipped = !flipped"><RefreshCw />翻转</button>
        </div>
        <Board :game="series.board" :flipped="flipped" locked />
        <small v-if="series.board.points && series.board.life">
          黑 {{ series.board.points[0] }} · 白 {{ series.board.points[1] }}（含贴目） · 判死 {{ series.board.life.dead.length }} 子 · 未定保留 {{ series.board.life.unsettled.length }} 子
        </small>
        <div class="row">
          <span>{{ colour(series.config.variant) }}方 AI {{ letter(series.first) }}　{{ colour(series.config.variant,1) }}方 AI {{ letter(1 - series.first) }}</span>
          <span>{{ series.board.ply }} 手　<template v-if="intersection(series.config.variant)">{{ series.board.last_move === "pass" ? "停一手" : series.board.last_move }}</template>
            <template v-else-if="series.board.last_move">{{ series.board.last_move.slice(0, 2) }} → {{ series.board.last_move.slice(2) }}</template></span>
        </div>
      </div>
      <div class="results">
        <div class="row">
          <h3>{{ phases[series.state] }}<template v-if="series.state === 'running'"> · AI {{ letter(turn) }} {{ series.config.players[turn].mode === "random" ? "随机走子" : "思考中" }}</template></h3>
          <small v-if="series.config.players.some(usesSharedLimits)">{{ series.config.budget === "simulations" ? "固定 " + series.config.simulations + " 次模拟" :
            (series.config.budget === "time" ? "固定时间 " : "搜索限时 ") + series.config.time_ms + " ms" }} / 步 · {{ series.config.threads }} 线程</small>
        </div>
        <div class="tally">
          <span>A 胜 <b>{{ series.wins[0] }}</b></span><span>和棋 <b>{{ series.draws }}</b></span>
          <span>B 胜 <b>{{ series.wins[1] }}</b></span><span>截断 <b>{{ series.truncated }}</b></span>
        </div>
        <small>胜 1 分，和 0.5 分。截断与中止的对局不计分。</small>
        <div class="row">
          <span v-for="(stat, i) in series.stats" :key="i">
            {{ letter(i) }} 平均用时 {{ stat.moves ? (stat.elapsed_ms / stat.moves).toFixed(series.config.players[i].mode === 'fast_mcts' ? 2 : 1) + " ms" : "—" }}
            <small v-if="stat.moves && stat.simulations"><br />每步 {{ (stat.simulations / stat.moves).toFixed(1) }}
              {{ minimax(route(series.config.players[i])) ? "扩展" : "模拟" }} · {{ ((stat.requests || 0) / stat.moves).toFixed(1) }} 次估值</small>
            <small v-else-if="stat.moves && series.config.players[i].mode === 'direct'"><br />{{ stat.requests }} 次网络预测 · 无搜索</small>
            <small v-if="series.config.players[i].policy"><br />{{ stat.inference_gpu >= 0 ? "GPU " + stat.inference_gpu : "CPU" }}
              · 有效批量 {{ stat.effective_batch?.toFixed(2) ?? "—" }}{{ stat.inference_batch ? " / " + stat.inference_batch : "" }}</small>
          </span>
        </div>
        <NetworkPrediction v-for="(stat, i) in series.stats" :key="i" :prediction="stat"
          :label="'AI ' + letter(i) + ' 上次走前预测'" />
        <div class="buttons" v-if="active">
          <button v-if="series.state === 'paused'" id="match-resume" @click="action('resume')" :disabled="busy"><Play />继续</button>
          <button v-else id="match-pause" @click="action('pause')" :disabled="busy || series.state !== 'running'"><Pause />暂停</button>
          <button id="match-stop" @click="action('stop')" :disabled="busy || series.state === 'stopping'"><Square />结束测试</button>
        </div>
        <button v-else id="match-configure" class="primary" @click="configure"><Settings2 />重新配置</button>
        <div class="row"><strong>逐局结果</strong><small>已完成 {{ series.results.length }} 局</small></div>
        <div class="rounds">
          <p v-if="!series.results.length">首局结束后可在这里查看结果和棋谱。</p>
          <button v-for="(g, i) in series.results" :key="i" class="match-result"
            :class="{ selected: review === i }" @click="review = i">
            <span>{{ i + 1 }}.　{{ letter(g.first) }} 执{{ colour(series.config.variant) }}</span>
            <strong>{{ g.winner != null ? letter(g.winner) + " 胜" : g.reason === "truncated" ? "截断" : "和棋" }}</strong>
            <small>{{ g.plies }} 手 · {{ reasons[g.reason] || g.reason }}</small><ChevronRight />
          </button>
        </div>
        <template v-if="review != null">
          <p>复盘会替换主棋盘，未保存的对局将丢失。</p>
          <button id="match-review" @click="openRecord">在主棋盘复盘第 {{ review + 1 }} 局</button>
        </template>
        <small v-else-if="active">关闭面板会保留当前状态，点「AI 对局」可返回。</small>
        <small v-else>下一次测试将替换本次结果，所需棋谱可在复盘时保存。</small>
      </div>
    </div>
    <p v-if="series.error" class="warning">{{ series.error }}</p>
  </div>
  <p v-else-if="!error">正在读取对局…</p>
  <p v-if="error" class="warning" role="alert">{{ error }}</p>
</template>

<style scoped>
.match-form, #match-live, .contestants section {
  display: grid;
  gap: 16px;
  min-width: 0;
}
.match-form label {
  flex: 1;
  min-width: 0;
}
.match-form :is(select, input) {
  min-width: 0;
  height: 37px;
}
.match-form .precision { display: flex; align-items: center; gap: 6px; font-size: 13px; }
.match-form .precision input { height: auto; }
.match-form p, .results p { line-height: 1.55; }
.contestants, .live-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 20px;
}
.contestants section {
  align-content: start;
  padding: 16px 18px;
  background: #eff6f2;
  border-top: 3px solid var(--green);
  border-radius: 4px 4px 12px 12px;
  gap: 12px;
}
.contestants section + section { background: #faf4e9; border-color: #ad722c; }
.contestants :is(select, input) { background: white; }
.badge {
  display: grid;
  place-items: center;
  background: var(--green);
  color: white;
  width: 28px;
  height: 28px;
  border-radius: 50%;
}
.bronze { background: #965e20; }
.scoreboard {
  display: grid;
  align-items: center;
  grid-template-columns: minmax(0, 1fr) auto minmax(0, 1fr);
  gap: 16px;
  padding: 16px 20px;
  background: #153c33;
  color: white;
  border-radius: 12px;
}
.scoreboard > div { min-width: 0; }
.scoreboard small {
  display: block;
  margin-top: 5px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  color: #c6dcd3;
}
.scoreboard .right { grid-column: 3; text-align: right; }
.right h3 { justify-content: flex-end; }
#match-score {
  grid-column: 2;
  grid-row: 1;
  color: #c0ecdf;
  font: bold 32px Georgia, serif;
  font-variant-numeric: tabular-nums;
}
.watch {
  --size: 100%;
  width: min(100%, max(295px, calc((94vh - 258px) * .9)));
  justify-self: center;
  align-self: center;
}
.watch .row { padding: 8px 0; font-size: 13px; }
.results {
  display: flex;
  flex-direction: column;
  gap: 13px;
  font-size: 13px;
  font-variant-numeric: tabular-nums;
  min-width: 0;
}
.tally {
  display: flex;
  justify-content: space-between;
  padding: 14px;
  background: #f2f6f2;
  border-radius: 9px;
}
.tally b { font-size: 18px; margin-left: 4px; }
.rounds { flex: 1 1 86px; overflow-y: auto; border-top: 1px solid var(--border); }
.rounds p { text-align: center; padding: 20px 0; }
.match-result {
  display: grid;
  grid-template-columns: 1fr auto 1.4fr auto;
  width: 100%;
  text-align: left;
  border: 0;
  border-bottom: 1px solid var(--border);
  border-radius: 0;
  padding: 10px 6px;
}
.match-result small { text-align: right; }
.match-result.selected { background: #e6f3ed; }
.warning { color: #a33f25; }
@media (max-width: 820px), (max-height: 780px) {
  .contestants, .live-grid, .results, .match-form, #match-live { gap: 10px; }
  .contestants section { gap: 8px; padding: 12px; }
  .results .row { flex-wrap: wrap; }
  .scoreboard { padding: 12px; }
  .tally { padding: 10px; }
}
</style>
