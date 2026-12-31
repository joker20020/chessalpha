<script setup lang="ts">
import ModelSelect from "./ModelSelect.vue"
import { nextTick, computed, onMounted, onUnmounted, ref, watch } from "vue"
import {
  Play,
  Square,
  Pause,
  RotateCcw,
  Check,
  Upload,
  Database,
  SlidersHorizontal,
  ArrowRight,
  ChevronLeft,
  ChevronRight,
} from "lucide-vue-next"
import { routes, dualModes, minimax, relevant, helpText, type Route } from "./routes"
import DataManager from "./DataManager.vue"
import TeacherSelect from "./TeacherSelect.vue"
import ModelExport from "./ModelExport.vue"
import ModelFilters from "./ModelFilters.vue"
import { useModelFilters } from "./modelFilters"
import Presets from "./Presets.vue"
import { nnueFeatures, type MatchTarget, type Variant } from "./model"

type Model = {
  display?: string
  group?: string
  name?: string
  note?: string
  algorithm?: Route
  key: string
  kind: "policy" | "nnue"
  id: string
  validation?: { max_error: number; outputs?: string[]; int8_max_error?: number }
  outputs?: string[]
  imported?: boolean
  architecture?: Form
  created: number
}
type Data = {
  splits?: { train: { games: number; rows: number } }
  id: string
  name: string
  games: number
  rows: number
  known: number
  invalid: number
  errors: string[]
  duplicates: number
  endings: number
  limit: number
  shard?: boolean
  teacher_depth?: number
  teacher?: string
}
type Job = {
  candidate?: string
  requests?: number
  proofs?: number
  informative_rows?: number
  action_ce?: number
  rcas_reply_rows?: number
  rcas_reviewed_rows?: number
  rcas_updates?: number
  rgsc_stats?: { buffer: number; labeled: number; bootstrap: number; tree: number; trajectory: number; replay: number }
  rgsc_rows?: number
  rgsc_updates?: number
  rgsc_mse?: number | null
  rcas?: { estimated_gain?: number | null; effective_samples?: number; unsupported?: number; gap: number; audited_changes: number; deep: number; audits: number; changed: number; counterexamples: number; incomplete: number }
  uid: string
  state: string
  phase: string
  kind: string
  round?: number
  rounds?: number
  error?: string
  target?: number
  games?: number
  rows?: number
  train_rows?: number
  valid_rows?: number
  valid_seen?: number
  loss?: number
  epoch?: number
  epochs?: number
  valid_rate?: number
  truncated_rate?: number
  policy_id?: string
  selfplay_eval?: string
  algorithm?: Route
  model_id?: string
  internal_rows?: number
  q_rows?: number
  pruned_models?: number
  retention_warning?: string
  device?: string
  pairs_done?: number
  dataset?: string
  dataset_name?: string
  invalid?: number
  duplicates?: number
  processed?: number
  cached?: number
  truncated?: number
  teacher_depth?: number
  seen?: number
  steps?: number
  update_target?: number
  replay_rows?: number
  warmup_samples?: number
  warming_up?: boolean
  actor_round?: number
  actor_games?: number
  actor_target?: number
  actor_rows?: number
  actor_inference_devices?: number[]
  actor_inference_rows?: number[]
  train_devices?: number[]
  inference_devices?: number[]
  inference_rows?: number[]
  lr?: number
  promoted?: boolean
  eval_skipped?: boolean
  arena?: { wins: number; draws: number; losses: number; truncated: number; ci: number[]
    budget?: string; stats?: { moves: number; simulations: number; elapsed_ms: number }[] }
}
type Status = {
  job?: Job
  active?: Variant
  busy: boolean
  component: "dev" | "missing" | "cpu" | "cuda"
  installing: boolean
  stopping: boolean
  versions: Model[]
  replay?: string
  selected: Record<string, string | null>
  datasets: Data[]
}
const props = defineProps<{
  history?: boolean
  datasets?: boolean
  variant: Variant
  rpc: <T>(action: string, params: object) => Promise<T>
}>()
const emit = defineEmits<{ view: ["training" | "history" | "data"]; preview: [record: object]; play: [v: Variant]; test: [MatchTarget] }>()
const variant = ref(props.variant)
import { variants as names, intersection } from "./model"
const placement = computed(() => intersection(variant.value))
const tasks = { nnue: "局面评估", policy: "策略与价值", generate: "只生成棋谱", rounds: "自博弈训练" }
const help = {
  nnue: "推荐入门。用棋谱训练 NNUE，让引擎判断哪一方占优。",
  policy: "学习下一步走法和胜负。实战棋谱模仿棋手，自博弈数据学习搜索策略与价值。",
  generate: "让 AI 自己下棋，保存对局与搜索分布。完成后可选择「策略与价值」训练。",
  rounds: "每轮依次下棋、训练策略网络并校验导出的模型。可选择是否进行配对评测。",
}
const phases: Record<string, string> = {
  warmup: "回放预热",
  queued: "排队中",
  init: "初始化",
  import: "检查走法与去重",
  generate: "自博弈",
  actor_wait: "等待下一轮自博弈",
  pack: "整理自博弈局面",
  train: "正在训练",
  validate: "正在验证",
  annotate: "准备训练样本",
  export: "导出校验",
  arena: "配对评测",
  complete: "已完成",
  done: "已完成",
  failed: "失败",
  cancelled: "已停止",
}
const kind = ref<keyof typeof tasks>(placement.value ? "rounds" : "nnue")
const info = ref<Status>()
const modelQuery = ref("")
const { category: modelCategory, source: modelSource, rows: filteredModels, counts: modelCounts, reset: resetFilters } =
  useModelFilters(computed(() => (info.value?.versions ?? []).map(m => ({
    ...m, selected: info.value?.selected[m.kind] === m.key,
  }))), modelQuery)
const modelPage = ref(1)
const modelPageSize = ref(6)
const modelPages = computed(() => Math.max(1, Math.ceil(filteredModels.value.length / modelPageSize.value)))
const modelOffset = computed(() => (modelPage.value - 1) * modelPageSize.value)
const pageModels = computed(() => filteredModels.value.slice(modelOffset.value, modelOffset.value + modelPageSize.value))
watch([modelCategory, modelSource, modelQuery, modelPageSize], () => { modelPage.value = 1 })
watch(modelPages, pages => { modelPage.value = Math.min(pages, modelPage.value) })
function resetModels() {
  resetFilters()
  modelPage.value = 1
}
const job = computed(() => info.value?.job)
function inferenceUsage(devices?: number[], rows?: number[]) {
  return devices?.map((id, i) => `GPU ${id} · ${(rows?.[i] ?? 0).toLocaleString()} 次`).join("，")
}
const nnueProgress = computed(() => {
  const j = job.value
  if (j?.kind !== "nnue" || !j.epoch || !j.epochs || !j.train_rows ||
      !["train", "validate"].includes(j.phase)) return
  const perEpoch = j.train_rows + (j.valid_rows ?? 0)
  const value = (j.epoch - 1) * perEpoch + (j.seen ?? 0) + (j.valid_seen ?? 0)
  const max = j.epochs * perEpoch
  const validating = j.phase === "validate"
  return {
    value, max, percent: (Math.floor(value * 1000 / max) / 10).toFixed(1),
    label: validating ? "本遍验证" : "本遍训练",
    current: validating ? j.valid_seen : j.seen,
    total: validating ? j.valid_rows : j.train_rows,
  }
})
const device = ref("auto"),
  candidate = ref(""),
  error = ref(""),
  pending = ref(false)
const source = ref(""),
  upload = ref<number | null>(null),
  file = ref<HTMLInputElement>()
const modelFile = ref<HTMLInputElement>()
const importOpen = ref(false)
const importLimit = ref(0)
const dragging = ref(false)
const fileError = ref("")
const generating = computed(() => ["generate", "rounds"].includes(kind.value))
const trainsPolicy = computed(() => ["rounds", "policy"].includes(kind.value))
const percent = (n?: number) => (n == null ? "—" : (n * 100).toFixed(1) + "%")
const datasets = computed(
  () => info.value?.datasets.filter((d) => kind.value !== "policy" || !d.shard) ?? [],
)
const selected = computed(() => datasets.value.find((d) => d.id === source.value))
type Form = Record<string, number | boolean | string>
type Field = {
  group: string
  modes: string[]
  choices?: string[]
  label: string
  min?: number
  max?: number
  integer?: boolean
}
type PresetData = {
  fields: Form
  device: string
  starts?: string
  candidate?: string
  selfplay_eval?: string
  stage?: number
}
type Schema = {
  trajectory_fields: string[]
  algorithm_presets: (PresetData & { id: string; name: string })[]
  px0: Form
  px0_stages: (PresetData & { id: string; name: string })[]
  quick: Record<string, Form>
  fields: Record<string, Field>
  defaults: Record<string, Form>
}
const schema = ref<Schema>()
const trajectorySelected = ref(false)
const trajectory = computed(() => kind.value === "rounds" && (placement.value || trajectorySelected.value))
const trajectoryForm = ref<Form>({})
const trajectorySource = ref("scratch")
const localPolicies = computed(() => info.value?.versions.filter(m => m.kind === "policy" && !m.imported) ?? [])
const stoneRoute = ref<"trajectory" | "puct" | "gumbel" | "pretrain">("trajectory")
const pretraining = computed(() => variant.value === "go" && stoneRoute.value === "pretrain")
const goDatasets = computed(() => datasets.value.filter(d => d.splits?.train.games && !d.shard))
const treeTraining = computed(() => placement.value && ["puct", "gumbel"].includes(stoneRoute.value))
const stoneEvalKeys = computed(() => {
  if (!treeTraining.value && !pretraining.value) return []
  const f = trajectoryForm.value
  if (f.skip_eval) return ["skip_eval"]
  return ["skip_eval", "eval_budget", "pairs", "eval_plies", "inference_gpu", "inference_batch",
    ...(f.eval_budget === "time" ? [] : ["eval_simulations"]),
    ...(f.eval_budget === "simulations" ? [] : ["eval_ms"]),
    "auto_promote", ...(f.auto_promote ? ["min_pairs", "min_score"] : [])]
})
const trajectoryKeys = computed(() => {
  const keys = (schema.value?.trajectory_fields ?? []).filter(k =>
    (placement.value || schema.value!.fields[k].group !== "检查点") &&
    (trajectorySource.value === "scratch" || schema.value!.fields[k].group !== "策略网络结构"))
  if (pretraining.value)
    return ["epochs", "limit", ...stoneEvalKeys.value, ...keys.filter(k => !["games", "rounds", "plies", "check_wins", "trajectory_step"].includes(k))]
  if (!treeTraining.value) return keys
  const search = stoneRoute.value === "puct" ? ["cpuct", "noise", "alpha"] : ["gumbel_candidates", "gumbel_scale"]
  if (stoneRoute.value === "gumbel" && trajectoryForm.value.rgsc)
    search.push("rgsc_probability", "rgsc_capacity", "rgsc_temperature", "rgsc_alpha")
  return [...keys.filter(k => !["check_wins", "trajectory_step"].includes(k)),
    "simulations", "temperature", "temperature_plies", ...search, ...stoneEvalKeys.value]
})
const trajectoryShape = computed(() => trajectorySource.value === "scratch" ? trajectoryForm.value
  : localPolicies.value.find(m => m.key === trajectorySource.value)?.architecture)
const trajectoryBasic = computed(() => pretraining.value ? ["epochs", "limit"] : ["rounds", "games", "plies", treeTraining.value ? "simulations" : "trajectory_step"])
const trajectoryAdvanced = computed(() => trajectoryKeys.value.filter(k => !trajectoryBasic.value.includes(k) && k !== "check_wins" && !stoneEvalKeys.value.includes(k)))
const px0Stages = computed(() => {
  if (kind.value !== "rounds") return
  const presets = schema.value && [...schema.value.px0_stages, ...schema.value.algorithm_presets]
  if (info.value?.component !== "cpu") return presets
  return presets?.map(preset => ({
    ...preset,
    device: "cpu",
    fields: { ...preset.fields, inference_gpu: -1, inference_gpus: 1, amp: false, actor_learner: false },
  }))
})
const forms = ref<Record<string, Form>>({})
const formKey = computed(() => variant.value + "/" + kind.value)
const fields = computed(() => forms.value[formKey.value] ?? {})
const reuseShard = computed(() => selected.value?.shard && !fields.value.relabel)
const teacherKey = ref("")
const evaluators = ref<Record<string, string>>({})
const evaluator = computed({
  get: () => evaluators.value[formKey.value] ?? "current",
  set: (value: string) => { evaluators.value[formKey.value] = value },
})
const route = computed(() => (fields.value.algorithm || "puct") as Route)
const pure = computed(() => route.value !== "puct" || (generating.value && evaluator.value === "pure"))
const routePreset = computed(() => px0Stages.value?.find(p => p.fields.algorithm === route.value))
const focusedHelp = ref("")
function chooseRoute(key: Route) {
  trajectorySelected.value = false
  if (key === route.value) return
  focusedHelp.value = ""
  stages.value[formKey.value] = 0
  const preset: Form | undefined = px0Stages.value?.find(p => p.fields.algorithm === key)?.fields
  const f = fields.value
  f.algorithm = key
  if (key !== "gumbel") f.rgsc = false
  if (kind.value === "rounds") f.rcas_heads = key === "rcas" && variant.value === "xiangqi"
  f.simulations = routes[key].budget
  f.eval_simulations = routes[key].budget
  f.tactical_simulations = routes[key].budget * 2
  if (key !== "puct") evaluator.value = "pure"
  if (preset) for (const k of ["q_ratio", "policy_weight", "moves_weight", "tree_weight", "tree_samples"])
    f[k] = preset[k]
  if ((key === "athenan_plus" || key === "rcas") && +f.workers_per_tree === 1 && +f.threads >= +f.active * 2)
    f.workers_per_tree = 2
}
const nnues = computed(() => info.value?.versions.filter(m => m.kind === "nnue") ?? [])
const currentPolicy = computed(() => info.value?.versions.find(m => m.key === info.value?.selected.policy)?.display ?? "策略与价值")
const currentEvaluator = computed(() => {
  const key = info.value?.selected.nnue
  return key ? nnues.value.find(m => m.key === key)?.display ?? "NNUE" : "基础评估"
})
const stages = ref<Record<string, number>>({})
function px0Preset() {
  stages.value[formKey.value] = 0
  chooseRoute("puct")
  Object.assign(fields.value, schema.value!.px0)
}
function policyHeads(shape: Form, published = false, outputs?: string[]) {
  return [shape.rcas_heads && "RCAS 预测头", (shape.rgsc_heads || (!published && route.value === "gumbel" && shape.rgsc)) && "RGSC 遗憾值与排序",
    placement.value ? "交叉点策略" : shape.compact_policy ? "着法注意力" : "全连接策略头",
    outputs?.includes("action_wdl") && "逐着胜和负",
    shape.wdl ? "胜和负 WDL" : "标量价值",
    shape.moves_left && (published && !outputs?.includes("moves_left") ? "剩余步数仅在训练权重中" : "剩余步数")
  ].filter(Boolean).join(" · ")
}
const nnueInference = computed(() => {
  if (kind.value === "nnue") return scoring.value && !!teacherKey.value
  if (kind.value === "policy") return !fields.value.skip_eval && !!info.value?.selected.nnue
  return !pure.value && evaluator.value !== "classical" &&
    (evaluator.value !== "current" || !!info.value?.selected.nnue)
})
const scoring = computed(() => kind.value === "nnue" && !reuseShard.value && !!fields.value.depth)
function labelDefaults() {
  if (kind.value !== "nnue" || !schema.value) return
  fields.value.relabel = false
  teacherKey.value = ""
  fields.value.use_teacher = false
  fields.value.label_games = 0
  fields.value.depth = selected.value?.shard ? 4 : selected.value?.known ? 0 : 2
  fields.value.beta = selected.value?.teacher_depth ? 0.85 : 0.7
}
function toggleRelabel() {
  if (!fields.value.relabel) return
  fields.value.depth = 4
  fields.value.beta = 0.85
  fields.value.label_games = 1300
  fields.value.use_teacher = false
  teacherKey.value = ""
}
const pikaSizes = [
  { width: 256, heads: 4, name: "轻量" },
  { width: 512, heads: 8, name: "均衡" },
  { width: 1024, heads: 16, name: "大型" },
]
function applyPikaSize(width: number, heads: number) {
  Object.assign(fields.value, { nnue_width: width, nnue_hidden: 32, nnue_hidden2: 32, nnue_heads: heads })
}
// Remember the three shared dimensions separately while comparing architectures.
const otherNNUE = new Map<string, Form>()
function setPika(enabled: boolean) {
  const f = fields.value
  if (enabled === f.nnue_pikafish) return
  const previous = otherNNUE.get(formKey.value)
  const { nnue_width, nnue_hidden, nnue_hidden2 } = f
  otherNNUE.set(formKey.value, { nnue_width, nnue_hidden, nnue_hidden2 })
  f.nnue_pikafish = enabled
  if (previous) Object.assign(f, previous)
  else if (enabled) applyPikaSize(512, 8)
  else Object.assign(f, { nnue_width: 256, nnue_hidden: 32, nnue_hidden2: 0 })
}
function nnueShape(shape: Form) {
  const w = Number(shape.nnue_width), h = Number(shape.nnue_hidden), h2 = Number(shape.nnue_hidden2)
  if (!w || !h || shape.nnue_hidden2 === "") return "请补全网络参数"
  const pika = shape.nnue_pikafish
  const dims = [pika && shape.nnue_pairwise ? w : 2 * w, h, ...(h2 ? [h2] : []), 1].join(" → ")
  return pika ? `Pikafish 风格 · ${dims} · ${shape.nnue_heads} 头` : dims
}
const nnueSize = computed(() => {
  const f = fields.value
  const w = Number(f.nnue_width), h = Number(f.nnue_hidden), h2 = Number(f.nnue_hidden2)
  const chess = variant.value === "chess"
  const features = chess ? 12288 : 11340
  let count = (features + 1) * w + (2 * w + 1) * h + (h + 1) * h2 + (h2 || h) + 1
  if (f.nnue_pikafish) {
    const slots = (chess ? 736 * 8 : 846 * 6) * (f.nnue_material ? 4 : 1)
      + (f.nnue_threats ? (chess ? 86808 : 66562) : 0)
    const heads = Number(f.nnue_heads), factor = f.nnue_dual ? 2 : 1
    const perHead = ((f.nnue_pairwise ? w : 2 * w) + 1) * h + (factor * h + 1) * h2 + factor * (h + h2) + 1
    count = slots * (w + (f.nnue_psqt ? heads : 0)) + w + heads * perHead
  }
  return (count * 4 / 1048576).toFixed(1)
})
const initialPolicy = computed(() =>
  info.value?.versions.find((m) => m.key === (candidate.value || info.value?.selected.policy)),
)
const inherit = computed(() => trainsPolicy.value && !!initialPolicy.value && !fields.value.fresh_policy)
// Older weights omit disabled features. Restore their defaults before displaying
// or saving the inherited shape so a previous form's SE settings cannot leak in.
const inheritedShape = computed(() => {
  const shape: Form = {}
  for (const [key, spec] of Object.entries(schema.value?.fields ?? {})) {
    if (spec.group === "策略网络结构" && key !== "fresh_policy")
      shape[key] = initialPolicy.value?.architecture?.[key] ?? schema.value!.defaults.policy[key]
  }
  return shape
})
const hasRcasHeads = computed(() => !!(inherit.value && initialPolicy.value?.architecture?.rcas_heads))
const showRcasHeads = computed(() => variant.value === "xiangqi" &&
  (kind.value === "policy" || (kind.value === "rounds" && route.value === "rcas")))
const network = computed(() =>
  inherit.value ? inheritedShape.value : fields.value,
)
const previousSE = new Map<string, number>()
const seEnabled = computed(() => (network.value.se_ratio ?? 0) !== 0)
const seRatio = computed({
  get: () => fields.value.se_ratio,
  set: (value: number | string) => {
    // Only the type selector can disable SE. Keep an invalid edit visible.
    fields.value.se_ratio = value === 0 ? "" : value
  },
})
function setResidual(se: boolean) {
  if (inherit.value || se === seEnabled.value) return
  const ratio = Number(fields.value.se_ratio)
  if (Number.isSafeInteger(ratio) && ratio > 0) previousSE.set(formKey.value, ratio)
  fields.value.se_ratio = se ? previousSE.get(formKey.value) ?? 8 : 0
}
const updates = computed(() => (trainsPolicy.value ? Number(fields.value.updates_per_round) : 0))
const starts = ref<Record<string, string>>({})
const notes: Record<string, string> = {
  "NNUE 网络结构":
    "双方视角拼接后送入第一隐藏层。第二隐藏层填 0 可保留单层结构。",
  策略网络结构:
    "续训自动沿用原网络结构。勾选从头训练后可修改结构，初始模型仍可生成棋谱，后续轮次可继续使用新候选。",
  更新与回放:
    "每轮更新次数大于 0 时替代训练遍数。未达到预热数量时只生成数据。自动扩展会按需多保留几轮以满足预热数量，仍受回放容量限制。",
  优化器: "训练批大小按局面计。学习率从每轮第一次更新起线性升至目标值，预热设为 0 可直接使用目标值。",
  检查点:
    "仅控制断点续训用的 train.pt 和分步快照，跨轮计数，含最新一次。每隔指定更新次数或遍数保存，正常结束和训练中手动停止时也会保存。",
  模型保留:
    "每轮结束后永久删除本任务的过期候选模型。最近版本、指定轮次和最佳评测版本合并保留。当前选用、最近晋级、已命名、已备注或被预设及未完成任务引用的版本受保护。",
  "NNUE 标注": "深度为 0 时只用胜负和。深度大于 0 时用 Alpha-Beta 标注，默认教师使用基础评估。多线程按棋局并行，恢复任务时复用已标注的棋局。",
  并行与批推理:
    "GPU 从起始编号连续分配。卡数填 0 使用剩余全部可见显卡，只有一张时自动使用单卡。训练批大小为各卡合计。",
  "Gumbel 搜索": "候选先按先验与随机扰动排序，逐轮分配模拟并淘汰约一半。评测保持确定性排序。",
  反驳搜索: "分差以引擎评分计。自博弈会保留被否决候选的应答，作为额外策略样本。",
  增强搜索: "引导项只影响扩展顺序。胜负证明按实际终局和全部合法后续推导。",
  树内学习: "把搜索过的内部局面补充到回放中，学习其极大极小值。未展开的网络估值不作为独立样本。",
  "MCTS 搜索": "虚访问与虚损失帮助并行线程探索不同分支。根噪声和温度仅用于自博弈。步数偏好鼓励快赢、延缓失败。和棋偏好为正时倾向求和，为负时倾向避和。缺少对应 ONNX 输出时自动忽略。",
  "B 战术融合": "在满足触发条件的叶节点做短程搜索。节点预算用尽后使用策略网络估值。",
  "Alpha-Beta 搜索": "控制教师标注或战术搜索。关闭置换表、静态搜索或 LMR 时，对应细项不生效。",
  "D 根节点复核": "只在评测中对双方同时启用。自博弈始终按访问分布选招，不做根节点改判。",
  评测与晋级: "每对评测交换先后手。晋级最低对数默认 100，样本过少时评测结果可能不稳定。",
}
const ids: Record<string, string> = { eval_plies: "eval-plies", active: "train-active" }
const manager = ref(!!props.history),
  replayKey = ref("")
const openPlay = ref(false)
watch(() => props.history, value => { manager.value = !!value })
watch(manager, (value) => {
  if (!value) openPlay.value = false
  if (value !== props.history) emit("view", value ? (openPlay.value ? "data" : "history") : "training")
})
watch(generating, enabled => {
  if (!enabled && candidate.value === "scratch") candidate.value = ""
})
watch([kind, variant, manager], () => { importOpen.value = false })
function showImport() {
  importLimit.value = 0
  fileError.value = ""
  dragging.value = false
  importOpen.value = true
}
function switchHistory(v: Variant) {
  variant.value = v
  change()
}
const advanced = ref<HTMLDetailsElement>()
function editNNUE() {
  if (!advanced.value) return
  advanced.value.open = true
  const input = advanced.value.querySelector<HTMLInputElement>("#param-nnue_width")
  const section = input?.closest("details")
  if (section) {
    section.open = true
    section.scrollIntoView({ block: "center" })
    input?.focus({ preventScroll: true })
  }
}
function applyPreset(data: PresetData) {
  trajectorySelected.value = false
  focusedHelp.value = ""
  previousSE.delete(formKey.value)
  stages.value[formKey.value] = data.stage ?? 0
  if (generating.value) {
    if (data.selfplay_eval !== undefined) evaluator.value = data.selfplay_eval
    if (data.candidate !== undefined) candidate.value = data.candidate
  }
  otherNNUE.delete(formKey.value)
  forms.value[formKey.value] = { ...schema.value!.defaults[kind.value], ...data.fields }
  device.value = data.device
  starts.value[formKey.value] = data.starts ?? ""
  teacherKey.value = data.fields.use_teacher ? info.value?.selected.nnue ?? "" : ""
}
function resetForm(quick = false) {
  focusedHelp.value = ""
  previousSE.delete(formKey.value)
  stages.value[formKey.value] = 0
  if (!schema.value) return
  otherNNUE.delete(formKey.value)
  forms.value[formKey.value] = { ...(quick ? schema.value.quick : schema.value.defaults)[kind.value] }
  device.value = "auto"
  candidate.value = ""
  evaluator.value = "current"
  labelDefaults()
  starts.value[formKey.value] = ""
}
function setParallel(mode: "single" | "auto" | "all") {
  device.value = "cuda"
  Object.assign(fields.value, {
    inference_gpu: 0, inference_gpus: mode === "single" ? 1 : 0,
    train_gpu: 0, train_gpus: mode === "all" ? 0 : 1,
    actor_learner: mode !== "single",
  })
}
const applicable = computed(() =>
  Object.entries(schema.value?.fields ?? {}).filter(
    ([key, spec]) =>
      spec.modes.includes(kind.value) &&
      relevant(route.value, spec.group, key, fields.value.dual_mode) &&
      !(key === "eval_budget" && minimax(route.value)) &&
      !(key === "eval_ms" && !minimax(route.value) && fields.value.eval_budget === "simulations") &&
      !(key === "eval_simulations" && !minimax(route.value) && fields.value.eval_budget === "time") &&
      (spec.group !== "RGSC 遗憾引导" || key === "rgsc" || fields.value.rgsc) &&
      (spec.group !== "RCAS 学习" || (showRcasHeads.value &&
        (key === "rcas_heads" || hasRcasHeads.value || fields.value.rcas_heads))) &&
      !(spec.group === "树内学习" && kind.value !== "policy" && !minimax(route.value)) &&
      !(route.value === "athenan" && kind.value === "rounds" &&
        ["q_ratio", "policy_weight", "moves_weight", "tree_weight"].includes(key)) &&
      !(key === "nnue_int8" && !nnueInference.value) &&
      !(pure.value && ["B 战术融合", "Alpha-Beta 搜索", "D 根节点复核"].includes(spec.group)) &&
      !(key === "moves_weight" && !network.value?.moves_left) &&
      !(fields.value.skip_eval && ["评测与晋级", "D 根节点复核"].includes(spec.group)) &&
      !(inherit.value && spec.group === "策略网络结构" && key !== "fresh_policy") &&
      !(kind.value === "nnue" && (
        (spec.group === "NNUE 网络结构" && !fields.value.nnue_pikafish &&
          !["nnue_pikafish", "nnue_width", "nnue_hidden", "nnue_hidden2"].includes(key)) ||
        (key === "relabel" && !selected.value?.shard) ||
        (key === "valid" && selected.value?.shard) ||
        (key === "beta" && !(reuseShard.value ? selected.value?.teacher_depth : fields.value.depth)) ||
        (reuseShard.value && (spec.group === "Alpha-Beta 搜索" ||
          ["threads", "depth", "label_games", "use_teacher"].includes(key)))
      )),
  ),
)
const groups = computed(() => {
  const sections: Record<string, Record<string, Field>> = {}
  for (const [key, spec] of applicable.value) {
    if (spec.group === "基本参数" || (key === "dual_mode" && generating.value) || ["nnue_pikafish", "se_ratio", "fresh_policy", "rcas_heads", "rgsc"].includes(key)) continue
    if (selected.value?.shard && fields.value.relabel && ["depth", "label_games", "beta"].includes(key)) continue
    ;(sections[spec.group] ??= {})[key] = spec
  }
  return sections
})
const problem = computed(() => {
  const f = trajectory.value ? trajectoryForm.value : fields.value
  if (!schema.value) return "正在加载参数…"
  if (pretraining.value && !selected.value?.splits?.train.games) return "请选择已准备的围棋棋谱数据集。"
  if (trajectory.value && trajectorySource.value !== "scratch" && !localPolicies.value.some(m => m.key === trajectorySource.value))
    return "所选初始权重不可用，请重新选择本地策略或从零开始。"
  if (!trajectory.value) {
    if (scoring.value && teacherKey.value && !info.value?.versions.some(m => m.kind === "nnue" && m.key === teacherKey.value))
      return "教师模型不可用，请重新选择。"
    if (kind.value === "nnue" && selected.value?.shard && fields.value.relabel && !fields.value.depth)
      return "重新生成评分时，教师深度至少为 1。"
    if (inherit.value && initialPolicy.value?.imported)
      return "外部 ONNX 仅支持推理。请勾选「不继承初始权重，从头训练新网络」，或切换初始策略。"
    if (trainsPolicy.value && !inherit.value && seEnabled.value &&
        (!Number.isSafeInteger(f.se_ratio) || +f.se_ratio < 1))
      return "SE 压缩比需填写正整数。"
  }
  const options = trajectory.value
    ? trajectoryKeys.value.map(k => [k, schema.value!.fields[k]] as const) : applicable.value
  for (const [k, s] of options) {
    if (s.min == null) continue
    const n = f[k]
    if (typeof n !== "number" || !Number.isFinite(n) || (s.integer && !Number.isSafeInteger(n)))
      return s.label + (s.integer ? " 需填写有效整数" : " 需填写有限数值")
    if (n < s.min) return s.label + (s.min === Number.MIN_VALUE ? " 必须大于 0" : " 不能小于 " + s.min)
    if (s.max != null && n > s.max)
      return s.label + (s.max === 0.9999999999999999 ? " 必须小于 1" : " 不能超过 " + s.max)
  }
  if (trajectory.value) return ""
  if (kind.value === "nnue" && f.nnue_pikafish) {
    if (f.nnue_pairwise && +f.nnue_width % 2) return "启用成对相乘时，累加器宽度必须为偶数。"
    if (f.nnue_skip && +f.nnue_hidden < 2) return "启用分差跳连时，第一隐藏层至少需要 2 个单元。"
  }
  if (generating.value) {
    if (candidate.value && candidate.value !== "scratch" && !initialPolicy.value)
      return "预设中的初始策略不可用，请重新选择。"
    if (!["current", "classical", "pure"].includes(evaluator.value) && !nnues.value.some(m => m.key === evaluator.value))
      return "自博弈评估模型不可用，请重新选择。"
    if (+f.active > Math.min(+f.games, +f.threads))
      return "请在「并行与批推理」中调低并发局数，不能超过每轮局数或搜索线程数。"
    if (+f.active * +f.workers_per_tree > +f.threads) return "并发局数 × 每树线程超过搜索线程总数。"
  }
  if (kind.value === "rounds") {
    if (stages.value[formKey.value] > 1 && !f.fresh_policy) {
      const shape = initialPolicy.value?.architecture
      const matches = shape && Object.entries(schema.value.fields).every(([key, spec]) =>
        spec.group !== "策略网络结构" || key === "fresh_policy" || shape[key] === f[key])
      if (!matches) return "强化和精调需要上一阶段的 Px0 128×10 策略模型。请在「初始策略」选择对应候选。"
    }
    const span = f.adaptive_warmup ? +f.rounds : Math.min(+f.rounds, +f.replay_rounds || +f.rounds)
    const max = +f.games * +f.plies * span * (minimax(route.value) ? 1 + Math.min(+f.tree_samples, +f.simulations - 1) : 1)
    if (+f.warmup_samples > Math.min(max, +f.replay_capacity || max))
      return "回放预热数量超过回放容量或计划能生成的最多局面数。"
  }
  if (trainsPolicy.value && !f.policy_weight && !f.value_weight) return "策略和价值损失权重不能同时为零。"
  return ""
})
watch(
  formKey,
  () => {
    if (!forms.value[formKey.value]) resetForm()
  },
  { flush: "sync" },
)
watch(
  () => selected.value?.id,
  () => {
    labelDefaults()
  },
)
function newTrajectory() {
  if (!schema.value) return
  stoneRoute.value = "trajectory"
  trajectoryForm.value = { ...schema.value.defaults.trajectory }
  if (placement.value) Object.assign(trajectoryForm.value, {
    skip_eval: true, auto_promote: false, eval_budget: "simulations", eval_simulations: 32,
    eval_plies: variant.value === "go" ? 1024 : 225, inference_gpu: -1, inference_batch: 8,
    epochs: 1, limit: 0, games: 8, rounds: 3, batch: 64, model_blocks: 4, model_channels: 64, simulations: 16, gumbel_candidates: 8,
    plies: variant.value === "go" ? 1024 : 225,
  })
}
async function loadParameters() {
  try {
    schema.value = await props.rpc<Schema>("training.parameters", { variant: variant.value })
    newTrajectory()
    resetForm()
  } catch (e) {
    error.value = String(e)
  }
}
const modelOnly = computed(() => info.value?.component === "missing")
const modelBusy = computed(() => !info.value || pending.value || info.value.busy ||
  info.value.installing || upload.value != null)
const locked = computed(() => !schema.value || modelOnly.value || modelBusy.value)
const ready = computed(() =>
  generating.value
    ? trajectory.value || !!(fields.value.bootstrap || candidate.value || info.value?.selected.policy)
    : !!selected.value ||
      (kind.value === "policy" && source.value === "history" && !!replayKey.value) ||
      ["true", "false"].includes(source.value) ||
      !!(info.value?.replay && source.value === "replay"),
)
const jobNames: Record<string, string> = { ...tasks, trajectory: "单轨迹成对策略改进", import: "棋谱导入", label: "生成教师评分", nnue_play: "NNUE 自博弈" }
const hasCheckpoints = computed(() => !!job.value && (["rounds", "nnue", "policy"].includes(job.value.kind)
  || (placement.value && job.value.kind === "trajectory")))
const taskName = computed(() => placement.value && job.value?.kind === "policy" ? "棋谱预训练"
  : placement.value && job.value?.kind === "rounds" && job.value.algorithm
  ? routes[job.value.algorithm].name + (job.value.rgsc_stats ? " + RGSC" : "") : jobNames[job.value?.kind ?? ""])
const label = (m: Model) => (m.kind === "nnue" ? "局面评估 · NNUE" : "策略与价值")
let timer: number | undefined,
  seq = 0,
  waiting = "",
  alive = true
function explain(reason: string) {
  return reason
    .replace("move after end", "本软件规则已判终局，棋谱仍有后续着法")
    .replace("ambiguous move", "走法不唯一")
    .replace("illegal move", "非法走法")
    .replace("result conflicts with position", "结果与终局不符")
    .replace("empty source", "本地棋谱库还没有该棋种的可用对局，请先保存一盘棋或导入新数据。")
    .replace("CUDA unavailable", "CUDA 不可用，请将设备改为「自动选择」或 CPU。")
    .replace(
      "No module named 'torch'",
      "未安装训练组件。请在项目根目录执行 uv sync --locked --group train。",
    )
    .replace(/ply (\d+):/, "第 $1 个半回合 ·")
}
function recommend() {
  const sample =
    datasets.value.find((d) => d.limit === (kind.value === "nnue" ? 8192 : 2048)) ??
    datasets.value.find((d) => d.limit === 128)
  source.value =
    sample?.id ??
    datasets.value.find((d) => d.games <= 1000)?.id ??
    datasets.value[0]?.id ??
    (kind.value === "nnue" ? "false" : "")
}
watch(kind, () => {
  if (kind.value === "policy" && info.value?.replay && !selected.value) source.value = "replay"
  else if (!generating.value && !selected.value) recommend()
})
async function request(action = "status", args: object = {}) {
  if (pending.value || upload.value != null) return
  const requestId = ++seq
  if (action !== "status") {
    pending.value = true
    error.value = ""
  }
  try {
    const data = await props.rpc<Status>("training." + action, { variant: variant.value, ...args })
    if (seq !== requestId) return
    const initial = !info.value
    info.value = data
    if (data.component === "cpu" && device.value === "cuda") device.value = "cpu"
    if (initial) recommend()
    if (
      data.job && ["import", "label", "nnue_play"].includes(data.job.kind) &&
      data.job.state === "done" &&
      data.datasets.some((d) => d.id === data.job?.uid) &&
      (initial || waiting === data.job.uid)
    ) {
      source.value = data.job.uid
      importOpen.value = false
      waiting = ""
      if (data.datasets.find((d) => d.id === source.value)?.shard) kind.value = "nnue"
    }
  } catch (e) {
    error.value = String(e)
  } finally {
    if (seq === requestId) pending.value = false
  }
}
function change() {
  if (placement.value) kind.value = "rounds"
  newTrajectory()
  resetModels()
  trajectorySource.value = "scratch"
  candidate.value = ""
  teacherKey.value = ""
  openPlay.value = false
  replayKey.value = ""
  info.value = undefined
  source.value = ""
  error.value = ""
  waiting = ""
  request()
}
function resume() {
  waiting = job.value!.uid
  request("resume")
}
async function refreshManager(clearedReplay: boolean | string[] = false) {
  const removed = Array.isArray(clearedReplay) ? clearedReplay.includes(replayKey.value.split("-")[0]) : clearedReplay
  if (removed && replayKey.value) {
    replayKey.value = ""
    if (source.value === "history") source.value = ""
  }
  await request()
  if (candidate.value && candidate.value !== "scratch" && !info.value?.versions.some((m) => m.key === candidate.value))
    candidate.value = ""
  if (!generating.value && !ready.value) recommend()
}
function resumeJob(uid: string) {
  manager.value = false
  waiting = uid
  request("resume", { uid })
}
async function fromLibrary(action: string, key: string) {
  manager.value = false
  if (action === "select" || action === "unselect") {
    await request(action, { key })
    return
  }
  if (action === "import") {
    if (generating.value) kind.value = "policy"
    await nextTick()
    showImport()
    return
  }
  if (variant.value === "go" && action === "policy") {
    stoneRoute.value = "pretrain"
    source.value = key
    return
  }
  kind.value = action === "nnue" ? "nnue" : "policy"
  await nextTick()
  if (action === "replay") {
    replayKey.value = key
    source.value = "history"
  } else source.value = key
}
async function reuse(type: string, options: Record<string, unknown>) {
  manager.value = false
  trajectorySelected.value = type === "trajectory"
  if (type === "trajectory" || (placement.value && type === "rounds") || (variant.value === "go" && type === "policy")) {
    kind.value = "rounds"
    newTrajectory()
    if (type === "policy") source.value = String(options.dataset ?? "")
    stoneRoute.value = type === "policy" ? "pretrain" : type === "trajectory" ? "trajectory" : options.algorithm === "gumbel" ? "gumbel" : "puct"
    trajectoryForm.value.rgsc = !!options.rgsc
    trajectoryForm.value.skip_eval = options.skip_eval !== false
    trajectoryForm.value.auto_promote = !!options.auto_promote
    trajectoryForm.value.eval_budget = String(options.eval_budget ?? "both")
    trajectorySource.value = String(options.candidate ?? "scratch")
    for (const key of trajectoryKeys.value) {
      const value = options[key]
      if (typeof value === "number" || typeof value === "boolean") trajectoryForm.value[key] = value
    }
    device.value = String(options.device ?? "auto")
    error.value = ""
    return
  }
  kind.value = type as keyof typeof tasks
  await nextTick()
  if (typeof options.dataset === "string" && datasets.value.some((d) => d.id === options.dataset))
    source.value = options.dataset
  if (
    typeof options.candidate === "string" &&
    ((generating.value && options.candidate === "scratch") || info.value?.versions.some((m) => m.key === options.candidate))
  )
    candidate.value = options.candidate
  else candidate.value = ""
  await nextTick()
  const fields: Form = {}
  for (const [key, value] of Object.entries(options)) {
    if (schema.value?.fields[key] && (typeof value === "number" || typeof value === "boolean" || (typeof value === "string" && schema.value.fields[key].choices?.includes(value))))
      fields[key] = value
  }
  applyPreset({
    fields,
    device: String(options.device ?? "auto"),
    starts: Array.isArray(options.starts) ? options.starts.join("\n") : "",
  })
  if (generating.value) evaluator.value = String(options.selfplay_eval ?? "current")
  if (type === "nnue" && typeof options.teacher_key === "string") teacherKey.value = options.teacher_key
  if (advanced.value) advanced.value.open = true
  error.value = ""
}
function jumpTo(id: string) {
  document.getElementById(id)?.scrollIntoView({ block: "start" })
}
function start() {
  if (importOpen.value) return
  if (trajectory.value) {
    request("start", { kind: pretraining.value ? "policy" : treeTraining.value ? "rounds" : "trajectory", options: {
      ...(pretraining.value ? { dataset: selected.value?.id } : {}),
      ...(treeTraining.value ? { algorithm: stoneRoute.value, rgsc: stoneRoute.value === "gumbel" && !!trajectoryForm.value.rgsc } : {}),
      ...Object.fromEntries(trajectoryKeys.value.map(k => [k, trajectoryForm.value[k]])),
      device: device.value, candidate: trajectorySource.value,
    } })
    return
  }
  const dataset = generating.value ? null : (selected.value?.id ?? null)
  request("start", {
    kind: kind.value,
    records: kind.value === "nnue" && source.value === "true",
    options: {
      ...Object.fromEntries(applicable.value.map(([k]) => [k, fields.value[k]])),
      ...(generating.value && starts.value[formKey.value]?.trim()
        ? {
            starts: starts.value[formKey.value]
              .trim()
              .split(/\r?\n/)
              .map((line) => line.trim())
              .filter(Boolean),
          }
        : {}),
      dataset,
      replay: kind.value === "policy" && source.value === "history" ? replayKey.value : null,
      device: device.value,
      ...(generating.value ? { selfplay_eval: evaluator.value } : {}),
      candidate: kind.value === "nnue" ? null : candidate.value || null,
      ...(kind.value === "nnue" ? { teacher_key: scoring.value ? teacherKey.value || null : null, use_teacher: false } : {}),
      amp: trainsPolicy.value && device.value !== "cpu" && !!fields.value.amp,
    },
  })
}
function importFiles(files?: FileList | null) {
  dragging.value = false
  if (!files?.length || locked.value) return
  if (files.length !== 1) {
    fileError.value = "请一次导入一个文件。"
    return
  }
  if (/\.(onnx|nnue)$/i.test(files[0].name)) {
    fileError.value = "这是模型文件，请在「选用模型」中点击「导入模型」。"
    return
  }
  fileError.value = ""
  add(files[0], true)
}
async function add(f?: File, dataset = false) {
  if (!f || (dataset ? locked.value : modelBusy.value)) return
  if (!dataset && !/\.(onnx|nnue)$/i.test(f.name)) {
    error.value = "请选择 ONNX 或 NNUE 模型文件。"
    return
  }
  seq++
  upload.value = 0
  error.value = ""
  const call = <T,>(action: string, p: object) =>
    props.rpc<T>("training." + action, { variant: variant.value, ...p })
  try {
    const { token } = await call<{ token: string }>("begin", { name: f.name, size: f.size })
    let offset = 0
    while (offset < f.size && alive) {
      const bytes = new Uint8Array(await f.slice(offset, offset + 32768).arrayBuffer())
      let binary = ""
      for (let i = 0; i < bytes.length; i += 8192)
        binary += String.fromCharCode(...bytes.subarray(i, i + 8192))
      const reply = await call<{ received: number }>("chunk", { token, offset, data: btoa(binary) })
      offset = reply.received
      upload.value = Math.round((100 * offset) / f.size)
    }
    if (alive) {
      const limit = dataset && !/\.cashard$/i.test(f.name) ? importLimit.value : 0
      const result = await call<{ uid?: string; key?: string }>("finish", { token, limit })
      waiting = result.uid ?? ""
      if (result.key) {
        resetModels()
        manager.value = false
      }
    }
  } catch (e) {
    if (dataset) fileError.value = String(e)
    else error.value = String(e)
  } finally {
    upload.value = null
    if (file.value) file.value.value = ""
    if (modelFile.value) modelFile.value.value = ""
    if (alive) request()
  }
}
onMounted(() => {
  loadParameters()
  request()
  timer = window.setInterval(() => request(), 600)
})
onUnmounted(() => {
  alive = false
  window.clearInterval(timer)
})
</script>

<template>
  <input
    ref="modelFile"
    hidden
    type="file"
    id="model-file"
    :accept="placement ? '.onnx' : '.onnx,.nnue'"
    @change="add(modelFile?.files?.[0])"
  />
  <DataManager
    v-if="manager"
    :key="variant"
    :datasets-first="props.datasets"
    @section="emit('view', $event)"
    @variant="switchHistory"
    :variant="variant"
    :locked="!!locked"
    :model-busy="!!modelBusy"
    :model-only="modelOnly"
    :gpu-available="info?.component === 'cuda' || info?.component === 'dev'"
    :open-play="openPlay"
    :job="job"
    :stopping="info?.stopping"
    @start-data="(kind, options) => request('start', { kind, options })"
    @stop="request('stop')"
    :upload="upload"
    :upload-error="error"
    @import-model="modelFile?.click()"
    :rpc="rpc"
    @back="manager = false"
    @refresh="refreshManager"
    @preview="emit('preview', $event)"
    @test="emit('test', $event)"
    @resume="resumeJob"
    @use="fromLibrary"
    @reuse="reuse"
  />
  <div class="lab" v-else>
    <div class="row" v-if="info && info.component !== 'dev'">
      <small v-if="info.installing">请在安装窗口中完成操作。</small>
      <small v-else-if="info.component === 'missing'">当前可直接导入、导出模型并对弈。训练时再安装组件。</small>
      <small v-else>已安装 {{ info.component.toUpperCase() }} 训练组件</small>
      <button id="train-install" :disabled="info.busy || pending || info.installing || upload != null"
        @click="request('install')">{{ info.component === 'missing' ? '安装训练组件' : '更换训练组件' }}</button>
    </div>
    <div class="row">
      <h4 v-if="!modelOnly"><b>1</b>{{ placement ? "选择训练方式" : "选择训练目标" }}</h4>
      <button v-if="job && !modelOnly" class="source-action" @click="jumpTo('train-job')">
        {{ job.state === "running" ? "查看进度" : "最近任务" }}
      </button>
      <button v-if="info?.versions.length && !modelOnly" class="source-action" @click="jumpTo('versions')">已存模型</button>
      <button id="data-manager" :disabled="pending || upload != null" @click="manager = true">
        <Database />查看训练记录
      </button>
      <select
        id="train-variant"
        v-model="variant"
        :disabled="pending || upload != null"
        @change="change"
      >
        <option v-for="(name, v) in names" :key="v" :value="v">{{ name }}</option>
      </select>
    </div>
    <fieldset v-if="!modelOnly" :disabled="locked">
      <div v-if="!placement" class="tabs">
        <button
          v-for="(name, k) in tasks"
          :id="'task-' + k"
          :key="k"
          :class="{ picked: kind === k }"
          :aria-pressed="kind === k"
          @click="kind = k"
        >
          {{ name }}
        </button>
      </div>
      <template v-if="placement">
        <div class="tabs">
          <button v-for="(title, id) in { trajectory: '单轨迹', puct: 'PUCT', gumbel: 'Gumbel AlphaZero' }"
            :key="id" :id="'route-' + id" :aria-pressed="stoneRoute === id" :class="{ picked: stoneRoute === id }"
            @click="stoneRoute = id">{{ title }}</button>
          <button v-if="variant === 'go'" id="route-pretrain" :aria-pressed="pretraining"
            :class="{ picked: pretraining }" @click="stoneRoute = 'pretrain'">棋谱预训练</button>
        </div>
        <template v-if="pretraining">
          <label>围棋棋谱
            <select id="go-dataset" v-model="source">
              <option v-for="d in goDatasets" :key="d.id" :value="d.id">{{ d.name }}</option>
            </select>
          </label>
          <small v-if="selected?.splits">训练集 {{ selected.splits.train.games.toLocaleString() }} 局 · {{ selected.splits.train.rows.toLocaleString() }} 手。验证集和测试集不参与训练。</small>
        </template>
        <p v-else>{{ stoneRoute === 'trajectory' ? '按终局回报更新策略，每手采样一次。' :
          stoneRoute === 'puct' ? '按访问次数生成策略目标，使用终局结果训练价值。' :
          '逐轮淘汰根候选，用搜索改进后的分布训练策略。' }}截断对局不参与训练。</p>
        <template v-if="stoneRoute === 'gumbel'">
          <label class="flags"><input id="param-rgsc" type="checkbox" v-model="trajectoryForm.rgsc"/>RGSC 遗憾引导自博弈</label>
          <small v-if="trajectoryForm.rgsc">训练遗憾值和排序预测头，优先从容易误判的局面重开。可在训练参数中调整重开概率及容量。</small>
        </template>
      </template>
      <p v-else>{{ trajectory ? "根据自博弈的终局胜负更新策略。训练完成后，可直接测试网络或加上搜索进行对局。" : help[kind] }}</p>
      <div class="row">
        <h4><b>2</b>{{ generating ? "设置自博弈" : importOpen ? "导入新数据" : "选择训练数据" }}</h4>
        <button v-if="importOpen" id="cancel-import" class="source-action" @click="importOpen = false">
          <ChevronLeft />返回已有数据
        </button>
        <div v-else-if="!generating" class="row">
          <button v-if="kind === 'nnue'" id="nnue-play" class="source-action"
            @click="openPlay = true; manager = true">
            <Play />NNUE 自博弈
          </button>
          <button id="add-dataset" class="source-action" @click="showImport">
            <Upload />导入新数据
          </button>
        </div>
      </div>
      <div v-if="importOpen" class="import-panel">
        <label class="import-range">
          棋谱导入范围
          <select id="import-limit" v-model="importLimit">
            <option :value="0">全部对局</option>
            <option :value="128">前 128 局</option>
            <option :value="1000">前 1,000 局</option>
          </select>
        </label>
        <input
          ref="file"
          hidden
          type="file"
          id="dataset-file"
          accept=".pgn,.pgns,.gz,.bz2,.zst,.json,.jsonl,.db,.sqlite3,.cashard"
          @change="importFiles(file?.files)"
        />
        <button
          id="dataset-drop"
          class="drop"
          :class="{ dragging }"
          @click="file?.click()"
          @dragover.prevent="dragging = !locked"
          @dragleave="dragging = false"
          @drop.prevent="importFiles($event.dataTransfer?.files)"
        >
          <Upload />
          <strong>{{ dragging ? "松开以导入文件" : "点击选择文件，或拖到这里" }}</strong>
          <small>{{ variant === "xiangqi" ? "ICCS 坐标 PGN / PGNS" : "标准 PGN（SAN）" }}、JSON、JSONL、SQLite、.cashard</small>
        </button>
        <small role="status" aria-live="polite">
          <template v-if="upload != null">正在上传 {{ upload }}%</template>
          <template v-else-if="info?.busy && job?.kind === 'import'">正在校验数据，完成后自动选用。</template>
          <template v-else>导入后自动选用。NNUE 分片（.cashard）始终完整导入。</template>
        </small>
        <small v-if="fileError" role="alert" class="error">{{ fileError }}</small>
      </div>
      <div v-else-if="!generating" class="source-panel">
        <select id="train-source" v-model="source" aria-label="训练数据">
          <option disabled value="">请选择数据，或点击「导入新数据」</option>
          <option v-for="d in datasets" :key="d.id" :value="d.id">
            {{ d.name }}{{ d.shard ? "（已标注）" : "" }}
          </option>
          <option v-if="kind === 'nnue'" value="true">本地已保存棋谱</option>
          <option v-if="kind === 'nnue'" value="false">内置 6 个示例局面 · 仅体验</option>
          <option v-if="kind === 'policy' && replayKey" value="history">
            历史自博弈 · {{ replayKey.slice(0, 8) }} 第 {{ replayKey.split("-")[1] }} 轮
          </option>
          <option v-if="kind === 'policy' && info?.replay" value="replay">最近一批自博弈</option>
        </select>
        <div v-if="selected" class="dataset" role="status">
          <strong>{{ selected.games.toLocaleString() }} 局，{{ selected.rows.toLocaleString() }} 个样本</strong>
          <small v-if="selected.shard">
            {{ selected.teacher_depth == null ? "标签信息不可用" : selected.teacher_depth === 0
              ? "仅胜负和 · 无教师评分" : "教师深度 " + selected.teacher_depth +
                " · " + (selected.teacher === "classical-v1" ? "基础评估" : "NNUE") }}
          </small>
          <small v-else-if="selected.limit">导入上限 {{ selected.limit.toLocaleString() }} 局</small>
          <details v-if="!selected.shard">
            <summary>导入详情{{ selected.invalid ? '（跳过 ' + selected.invalid + ' 局）' : '' }}</summary>
            <p>重复 {{ selected.duplicates }} 局，跳过 {{ selected.invalid }} 局，提取残局 {{ selected.endings }} 个</p>
            <p v-for="e in selected.errors" :key="e">{{ explain(e) }}</p>
          </details>
        </div>
        <template v-if="kind === 'nnue' && selected?.shard && schema">
          <div class="flags">
            <label><input id="relabel" type="checkbox" v-model="fields.relabel" @change="toggleRelabel" />重新生成教师评分</label>
            <small v-if="reuseShard && selected.teacher_depth">教师分占比 {{ fields.beta }} · 可在高级设置中修改</small>
          </div>
          <div v-if="fields.relabel" class="section">
            <div class="fields">
              <label>教师搜索深度<input id="label-depth" type="number" min="1" :max="schema?.fields.depth.max" v-model.number="fields.depth" /></label>
              <label>标注局数 · 0 全部<input id="label-games" type="number" min="0" v-model.number="fields.label_games" /></label>
              <label>教师分占比<input id="label-beta" type="number" min="0" max="1" step="any" v-model.number="fields.beta" /></label>
            </div>
            <small>保留原训练集和验证集划分，原文件不变。全量标注可能需要数小时，支持停止后恢复。</small>
          </div>
        </template>
        <TeacherSelect v-if="scoring" id="train-teacher" v-model="teacherKey"
          :models="info?.versions ?? []" :selected="info?.selected.nnue" />
        <small v-if="source === 'true'">使用棋谱库中{{ names[variant] }}的已保存主线。</small>
        <small v-else-if="source === 'false'">内置示例仅供试跑。正式训练请选择实战数据。</small>
        <small v-else-if="source === 'history'">使用所选历史轮次的自博弈分片。</small>
        <small v-else-if="source === 'replay'">使用最近完成的自博弈批次，读取已保存的搜索目标。</small>
        <small v-else-if="!selected">可导入实战棋谱，或先用「只生成棋谱」生成自博弈数据。</small>
      </div>
      <section v-if="generating && !placement" class="route-panel">
        <div class="row">
          <strong>{{ kind === "rounds" ? "训练路线" : "搜索路线" }}</strong>
          <button v-if="!trajectory && routePreset" id="route-preset" class="source-action"
            title="替换当前表单、设备和初始模型选择。不会启动任务。"
            @click="applyPreset(routePreset)">{{ route === "rcas" ? "载入预设 · 跟随当前策略" : "载入本路线起步预设 · 从零训练" }}</button>
        </div>
        <div class="route-tabs" role="group" :aria-label="kind === 'rounds' ? '训练路线' : '搜索路线'">
          <button v-if="kind === 'rounds'" id="route-trajectory" :aria-pressed="trajectory" @click="trajectorySelected = true">
            单轨迹成对策略改进 · 无树搜索
          </button>
          <button v-for="(item, key) in routes" :key="key" :id="'route-' + key"
            :aria-pressed="!trajectory && route === key" @click="chooseRoute(key)">
            {{ item.name }}
          </button>
        </div>
        <small v-if="trajectory">每个局面只采样一着，无需 MCTS、Alpha-Beta 或 NNUE。达到步限仍未结束的对局不参与训练。</small>
        <small v-else>{{ routes[route].hint }}
          <template v-if="minimax(route) && route !== 'rcas'">每次扩展评估一个节点的全部合法后续，不能直接与模拟次数比较。</template>
        </small>
        <template v-if="!trajectory && route === 'gumbel'">
          <label class="flags"><input id="param-rgsc" v-model="fields.rgsc" type="checkbox" />
            RGSC 遗憾引导自博弈
          </label>
          <small v-if="fields.rgsc">优先从容易误判的局面重开。{{ kind === "rounds" ? "训练遗憾值与排序两个预测头。" : "生成带遗憾标签的回放。" }}未训练时先用已结束对局的实测误差。可在高级设置调整重开概率。</small>
          <small v-if="fields.rgsc && kind === 'rounds' && +fields.batch === 1">批大小为 1 时只能训练遗憾值。排序头至少需要两个遗憾值不同的有效样本。</small>
        </template>
        <label v-if="!trajectory && route === 'athenan_plus'">双树调度
          <select id="param-dual_mode" v-model="fields.dual_mode">
            <option v-for="(text, key) in dualModes" :key="key" :value="key">{{ text }}</option>
          </select>
          <small v-if="fields.dual_mode === 'parallel' && (+fields.workers_per_tree || Math.floor(+fields.threads / +fields.active)) < 2">当前每局仅 1 条线程，将串行执行。并行需要每树至少 2 条线程。</small>
          <small v-else>{{ helpText.dual_mode }}</small>
        </label>
      </section>
      <template v-if="trajectory && schema">
        <div class="player-select">
          <label>初始策略<ModelSelect id="initial-policy" :models="localPolicies" v-model="trajectorySource">
            <option value="scratch">从零开始 · 随机初始化</option>
          </ModelSelect></label>
          <label>设备<select id="train-device" v-model="device">
            <option value="auto">自动选择</option>
            <option value="cpu">CPU</option>
            <option value="cuda" :disabled="info?.component === 'cpu'">CUDA</option>
          </select></label>
        </div>
        <small>可继承本地策略网络继续训练。外部 ONNX 仅供对局测试。</small>
        <div class="fields">
          <label v-for="k in trajectoryBasic" :key="k">{{ k === 'limit' ? '每遍最多局数 · 0 为全部' : schema.fields[k].label }}
            <input :id="k === 'trajectory_step' ? 'param-' + k : 'train-' + k" type="number"
              v-model.number="trajectoryForm[k]" :min="schema.fields[k].min" :max="schema.fields[k].max"
              :step="schema.fields[k].integer ? 1 : 'any'" />
          </label>
        </div>
        <div class="flags">
          <label v-if="!treeTraining && !pretraining"><input id="param-check_wins" type="checkbox" v-model="trajectoryForm.check_wins" />优先走一步胜着</label>
        </div>
        <details v-if="treeTraining || pretraining">
          <summary>训练后评测 · {{ trajectoryForm.skip_eval ? "跳过" : "换边对局" }}</summary>
          <div class="flags">
            <label><input id="stone-skip-eval" type="checkbox" v-model="trajectoryForm.skip_eval" />跳过评测</label>
            <label v-if="!trajectoryForm.skip_eval"><input type="checkbox" v-model="trajectoryForm.auto_promote" />允许合格版本自动晋级</label>
          </div>
          <template v-if="!trajectoryForm.skip_eval">
            <small>最终候选与{{ trajectorySource === 'scratch' ? '棋形引导搜索' : '初始模型' }}换边对局，{{ pretraining ? '使用 PUCT' : '沿用训练搜索路线' }}。推理设备填 −1 使用 CPU，0 起为 GPU 编号。</small>
            <div class="fields">
              <label>评测预算
                <select id="param-eval_budget" v-model="trajectoryForm.eval_budget">
                  <option value="both">双上限 · 先到为准</option>
                  <option value="simulations">固定模拟次数 · 不限时</option>
                  <option value="time">固定时间 · 不限模拟次数</option>
                </select>
              </label>
              <template v-for="k in stoneEvalKeys" :key="k">
                <label v-if="schema.fields[k].min != null">{{ schema.fields[k].label }}
                  <input :id="'param-' + k" type="number" v-model.number="trajectoryForm[k]"
                    :min="schema.fields[k].min" :max="schema.fields[k].max" :step="schema.fields[k].integer ? 1 : 'any'" />
                </label>
              </template>
            </div>
          </template>
        </details>
        <div class="nnue-preview" v-if="trajectoryShape">
          <b>{{ trajectoryShape.se_ratio ? "SE-ResNet" : "ResNet" }} · {{ trajectoryShape.model_channels }} 通道 × {{ trajectoryShape.model_blocks }} 块</b>
          <small>{{ placement ? "交叉点策略" : trajectoryShape.compact_policy ? "着法注意力" : "全连接策略" }} · 局面胜和负 · 剩余步数 · 逐着胜和负<template v-if="treeTraining && stoneRoute === 'gumbel' && trajectoryForm.rgsc"> · RGSC 遗憾值与排序</template></small>
          <small v-if="variant === 'xiangqi'">中国象棋还输出条件应答、风险和收益。当前用实走应答训练，没有深搜标签时保留风险和收益参数。</small>
        </div>
        <details>
          <summary>训练参数与网络结构</summary>
          <div class="fields">
            <label v-for="k in trajectoryAdvanced" :key="k">{{ schema.fields[k].label }}
              <input :id="'param-' + k" type="number" v-model.number="trajectoryForm[k]"
                :min="schema.fields[k].min" :max="schema.fields[k].max" :step="schema.fields[k].integer ? 1 : 'any'" />
            </label>
          </div>
          <small v-if="placement">暂停时会保存进度，恢复任务沿用原参数。保存间隔设为 0 只关闭对应的定期保存。</small>
          <small v-if="trajectorySource !== 'scratch'">继承原网络主干和策略头，补齐缺失的预测头。</small>
        </details>
      </template>
      <template v-else>
      <div class="fields" v-if="generating">
        <label title="每轮生成一批对局，自博弈训练还会用回放更新模型。"
          >自博弈轮数<input id="train-rounds" v-model.number="fields.rounds" type="number" min="1"
        /></label>
        <label
          title="每轮生成的对局数，更多对局可以提高开局和中盘覆盖率。">每轮局数<input id="train-games" v-model.number="fields.games" type="number" min="1"
        /></label>
        <label
          :title="minimax(route) ? '每步可展开的节点总数，包含根节点和两棵树。' : '每步从根出发的搜索次数，更多模拟需要更多时间。'">{{ route === "rcas" ? "深搜扩展上限" : minimax(route) ? "每步扩展" : "每步模拟" }}<input id="train-sims" v-model.number="fields.simulations" type="number" min="1"
        /></label>
        <label
          title="单方走一步算一个半回合，超过上限记为截断。">每局半回合上限<input id="train-plies" v-model.number="fields.plies" type="number" min="1"
        /></label>
      </div>
      <div class="player-select" v-if="kind !== 'nnue'">
        <label>初始策略<ModelSelect :models="info?.versions.filter(m => m.kind === 'policy') ?? []" :selected="info?.selected.policy" follow="" id="initial-policy" v-model="candidate">
            <option value="">{{ info?.selected.policy ? "跟随当前选用 · " + currentPolicy : "当前版本（暂无策略权重）" }}</option>
            <option v-if="generating" value="scratch">从零开始 · 不用已有策略</option>
          </ModelSelect>
        </label>
        <label v-if="generating">自博弈评估
          <ModelSelect :models="nnues" :selected="info?.selected.nnue" follow="current" id="selfplay-eval" v-model="evaluator" :disabled="route !== 'puct'">
            <option value="current">跟随当前选用 · {{ currentEvaluator }}</option>
            <option value="classical">基础评估 · 无需 NNUE</option>
            <option value="pure">{{ route === 'rcas' ? "策略价值网络 + 基础评估筛查" : "仅策略价值网络 · 无 AB" }}</option>
          </ModelSelect>
        </label>
      </div>
      <small v-if="generating">
        <template v-if="route === 'rcas'">建议用已训练的策略模型起步。基础评估负责筛查，低风险局面仅在随机抽检时深搜。</template>
        <template v-else-if="pure">关闭 Alpha-Beta 和 NNUE。没有初始策略时，用随机初始化的网络启动自博弈。</template>
        <template v-else>所选评估用于无权重引导和战术叶节点搜索，任务启动时锁定，不改变对战设置。{{ !fields.ab_nodes ? "当前 AB 节点预算为 0，已关闭战术搜索。" : "" }}</template>
      </small>
      <div class="flags" v-if="generating || trainsPolicy">
        <label v-if="generating && !initialPolicy && candidate !== 'scratch'"
          ><input
            id="train-bootstrap"
            type="checkbox"
            v-model="fields.bootstrap"
          />无权重时允许从零启动</label
        >
        <label v-if="kind === 'rounds'"
          ><input type="checkbox" v-model="fields.follow_candidate" />下轮使用上一轮实验模型</label
        >
        <label v-if="trainsPolicy"
          ><input id="train-skip-eval" type="checkbox" v-model="fields.skip_eval" />跳过评测</label
        >
      </div>
      <small v-if="trainsPolicy && fields.skip_eval">
        仍会校验并保存候选模型，跳过战术测试和配对对局，关闭自动晋级。
      </small>
      <small v-if="generating && !candidate && !info?.selected.policy && !fields.bootstrap"
        >还没有策略模型。首次自博弈请勾选上方「无权重时允许从零启动」。</small
      >
      <div class="row">
        <label v-if="kind !== 'generate'" class="inline"
          >设备<select id="train-device" v-model="device">
            <option value="auto">自动选择</option>
            <option value="cpu">CPU</option>
            <option value="cuda" :disabled="info?.component === 'cpu'">CUDA</option>
          </select></label
        >
        <label v-if="kind !== 'generate'" class="inline"
          ><template v-if="updates">每轮 {{ updates }} 次更新</template
          ><template v-else
            >训练遍数<input type="number" v-model.number="fields.epochs" min="1" /></template
        ></label>
        <button
          id="advanced"
          @click="
            ($refs.advanced as HTMLDetailsElement).open = !($refs.advanced as HTMLDetailsElement).open
          "
        >
          <SlidersHorizontal />高级设置与预设
        </button>
      </div>
      <div v-if="kind === 'nnue' && schema" class="nnue-preview">
        <div class="row">
          <div class="nnue-choice" role="group" aria-label="NNUE 架构">
            <button id="nnue-basic" :aria-pressed="!fields.nnue_pikafish" @click="setPika(false)">基础 NNUE</button>
            <button id="nnue-pika" :aria-pressed="!!fields.nnue_pikafish" @click="setPika(true)">Pikafish 风格</button>
          </div>
          <button id="edit-nnue" @click="editNNUE"><SlidersHorizontal />修改结构</button>
        </div>
        <strong id="nnue-summary">{{ nnueShape(fields) }}</strong>
        <small v-if="!problem">双视角各 {{ fields.nnue_width }} 维 · 权重约 {{ nnueSize }} MiB{{ fields.nnue_pikafish ? " · CA-NNUE v3" : "" }}</small>
      </div>
      <div v-if="trainsPolicy && schema" class="nnue-preview">
        <div class="row">
          <b v-if="inherit && initialPolicy?.imported">初始策略为外部模型 · 仅推理</b>
          <b v-else>{{ inherit ? "沿用初始网络" : "新网络" }} · {{ network.model_channels }} 通道 × {{ network.model_blocks }} 块</b>
          <button id="px0-preset" @click="px0Preset">应用 Px0 风格配置</button>
        </div>
        <div v-if="initialPolicy || fields.fresh_policy" class="flags policy-init">
          <label><input id="param-fresh_policy" v-model="fields.fresh_policy" type="checkbox" />
            不继承初始权重，从头训练新网络</label>
        </div>
        <template v-if="!(inherit && initialPolicy?.imported)">
          <div v-if="showRcasHeads">
            <label class="flags" :title="helpText.rcas_heads">
              <input id="param-rcas_heads" type="checkbox" :checked="hasRcasHeads || !!fields.rcas_heads"
                :disabled="hasRcasHeads" @change="fields.rcas_heads = ($event.target as HTMLInputElement).checked" />
              RCAS 预测头 · 风险、收益和应答
            </label>
            <small v-if="hasRcasHeads || fields.rcas_heads">可用实战棋谱预训练策略、价值和下一手应答。风险和收益从 RCAS 深搜回放学习。{{ inherit && !hasRcasHeads ? "保留已有权重，新增预测头。" : "" }}</small>
          </div>
          <div class="residual-controls">
            <span id="residual-label">残差块类型</span>
            <div class="nnue-choice" role="group" aria-labelledby="residual-label">
              <button id="resnet-basic" :disabled="inherit" :aria-pressed="!seEnabled"
                @click="setResidual(false)">ResNet</button>
              <button id="resnet-se" :disabled="inherit" :aria-pressed="seEnabled"
                @click="setResidual(true)">SE-ResNet</button>
            </div>
            <label v-if="seEnabled" class="inline">SE 压缩比
              <input v-if="!inherit" id="param-se_ratio" v-model.number="seRatio"
                type="number" min="1" step="1" required />
              <b v-else>{{ network.se_ratio }}</b>
            </label>
          </div>
          <small v-if="inherit">续训沿用初始模型结构。勾选上方「从头训练新网络」即可切换类型。</small>
          <small v-else-if="!network.model_blocks">残差块数为 0。请在「高级设置与预设 → 策略网络结构」将块数设为正数。</small>
          <small v-else>{{ seEnabled ? "每个残差块使用 SE 通道注意力。" : "使用普通残差块。" }}
            {{ policyHeads(network) }}</small>
          <small v-if="network.moves_left">
            剩余步数由策略价值网络预测，双方各走一次计两步。
            {{ fields.moves_weight ? "只用有终局结果的样本学习，预测可在引擎分析和 AI 对局中查看。" : "损失权重为 0，当前任务不会训练步数预测头。" }}
          </small>
        </template>
        <small>应用 Px0 配置会从头训练 128 通道、10 块的 SE-ResNet，保留自博弈评估选择。</small>
      </div>
      <details ref="advanced" class="advanced">
        <summary>更多参数</summary>
        <small v-if="trainsPolicy && network && !(inherit && initialPolicy?.imported)" id="network-summary">
          {{ inherit ? "沿用初始模型" : "新网络" }} · {{ network.model_channels }} 通道 ·
          {{ network.model_blocks }} 块 · 策略头 {{ network.policy_channels }} 通道 ·
          价值头 {{ network.value_channels }} 通道 / {{ network.value_hidden }} 隐藏单元
        </small>
        <Presets
          v-if="schema"
          :key="formKey"
          :kind="kind"
          :variant="variant"
          :rpc="rpc"
          :invalid="!!problem"
          :stages="px0Stages"
          :data="{
            fields: inherit ? { ...fields, ...inheritedShape } : fields,
            device,
            starts: starts[formKey],
            ...(generating ? { selfplay_eval: evaluator, candidate } : {}),
          }"
          @apply="applyPreset"
          @reset="resetForm"
        />
        <label v-if="generating"
          >自博弈起始局面 · 每行一条 FEN
          <textarea
            id="train-starts"
            v-model="starts[formKey]"
            rows="2"
            placeholder="留空使用标准开局"
          />
        </label>
        <label v-if="kind === 'policy' && !fields.skip_eval">评测搜索路线
          <select v-model="fields.algorithm">
            <option v-for="(item, key) in routes" :key="key" :value="key">{{ item.name }}</option>
          </select>
        </label>
        <small class="param-tip" role="status">{{ focusedHelp || "悬停或选中参数可查看用途。" }}</small>
        <details
          v-for="(group, name) in groups"
          :key="name"
          class="section"
          :open="name === '更新与回放' || name === 'NNUE 网络结构' || name === '模型保留'"
        >
          <summary>
            {{ name === "MCTS 搜索" && route !== "puct" ? "搜索预算与采样" : name }} <small>{{ Object.keys(group).length }} 项</small>
          </summary>
          <template v-if="name === 'NNUE 网络结构' && fields.nnue_pikafish">
            <p>按双方剩余子力选择一个输出头。三档预设均使用两层 32 维隐藏层，可继续调整。</p>
            <div class="pika-sizes">
              <button v-for="size in pikaSizes" :id="'pika-' + size.width" :key="size.width"
                @click="applyPikaSize(size.width, size.heads)">
                {{ size.name }} · {{ size.width }} 维 / {{ size.heads }} 头
              </button>
            </div>
          </template>
          <p v-else-if="name === 'MCTS 搜索' && route !== 'puct'">温度仅用于开局探索，评测始终关闭探索。内存预算按每局计算。</p>
          <p v-else>{{ notes[name] }}</p>
          <template v-if="name === '并行与批推理' && generating">
            <p>并发局数 × 每树线程不能超过搜索线程数。推理 GPU 填 -1 使用 CPU，填 0 从第一张卡开始。GPU 推理需要 CUDA 版 ONNX Runtime，配对评测只用起始卡。</p>
            <template v-if="kind === 'rounds'">
              <div v-if="info?.component !== 'cpu'" class="pika-sizes" aria-label="CUDA 快捷设置">
                <button id="parallel-single" @click="setParallel('single')">单卡串行</button>
                <button id="parallel-auto" @click="setParallel('auto')">全卡采样 · 单卡训练</button>
                <button id="parallel-all" @click="setParallel('all')">全卡采样与训练</button>
              </div>
              <p v-if="fields.actor_learner">训练时用上一版模型提前采样下一轮。同卡运行会额外占用显存，显存紧张时请关闭并行采样。</p>
              <p v-else>每轮先自博弈，再训练。启用并行采样后，单卡也能同时执行两项工作。</p>
            </template>
          </template>
          <p v-if="name === '模型保留' && fields.skip_eval">已跳过评测，本任务不会产生最佳评测模型。</p>
          <p v-if="name === '优化器' && trainsPolicy">
            Q 占比控制搜索与终局的混合。旧回放和棋谱只用已知结果，有 Q 的截断局可单独学习搜索价值。EMA 平滑每轮导出的权重。
          </p>
          <p v-if="name === '更新与回放' && variant === 'chess'">
            左右镜像仅用于双方均已失去王车易位权的局面，升变和吃过路兵会同步翻转。
          </p>
          <label v-if="group.eval_budget">评测预算
            <select id="param-eval_budget" v-model="fields.eval_budget">
              <option value="both">双上限 · 先到为准</option>
              <option value="simulations">固定模拟次数 · 不限时</option>
              <option value="time">固定时间 · 不限模拟次数</option>
            </select>
            <small>仅用于候选模型与基准的换边对局。战术题单独计数，自博弈参数保持不变。</small>
          </label>
          <label v-if="name === '增强搜索' && !generating">双树调度
            <select v-model="fields.dual_mode">
              <option v-for="(text, key) in dualModes" :key="key" :value="key">{{ text }}</option>
            </select>
          </label>
          <div class="fields" :class="{ 'pika-fields': name === 'NNUE 网络结构' && fields.nnue_pikafish }">
            <template v-for="(spec, key) in group" :key="key">
              <label v-if="spec.min != null" :title="helpText[key] || spec.label"
                @focusin="focusedHelp = helpText[key] || spec.label" @mouseenter="focusedHelp = helpText[key] || spec.label">
                {{ minimax(route) ? spec.label.replace("模拟", "扩展") : spec.label }}
                <input
                  :aria-description="helpText[key]"
                  :id="ids[key] || 'param-' + key"
                  v-model.number="fields[key]"
                  type="number"
                  :step="spec.integer ? 1 : 'any'"
                  :min="spec.min"
                  :max="spec.max"
                  required
                />
              </label>
            </template>
          </div>
          <div class="flags">
            <template v-for="(spec, key) in group" :key="key">
              <label v-if="spec.min == null && !spec.choices && key !== 'use_teacher'" :title="helpText[key] || spec.label"
                @focusin="focusedHelp = helpText[key] || spec.label" @mouseenter="focusedHelp = helpText[key] || spec.label"
                ><input :id="'param-' + key" type="checkbox" v-model="fields[key]" />{{
                  spec.label
                }}</label
              >
            </template>
          </div>
          <small v-if="name === 'NNUE 网络结构' && fields.nnue_pikafish" class="pika-note">
            成对相乘将每个视角的宽度减半，双激活会拼接截断值及其平方。量化感知训练模拟对弈时的 INT8 隐藏层，搜索加速需在对弈设置中开启。
          </small>
        </details>
        <div class="flags" v-if="trainsPolicy && device !== 'cpu'">
          <label><input type="checkbox" v-model="fields.amp" />CUDA 混合精度</label>
        </div>
        <small v-if="trainsPolicy && !fields.skip_eval && fields.auto_promote">
          每对评测交换先后手。晋级至少需要 {{ fields.min_pairs }} 对。
          <strong v-if="+fields.pairs < +fields.min_pairs">当前每轮只评测 {{ fields.pairs }} 对，无法自动晋级。</strong>
        </small>
      </details>
      </template>
      <small v-if="problem" class="error">{{ problem }}</small>
      <small v-else-if="pretraining">学习棋谱实战落子和终局胜负。完成后可用预训练模型继续自博弈。</small>
      <small v-else-if="trajectory">计划 {{ +trajectoryForm.games * +trajectoryForm.rounds }} 局，每轮采样 {{ trajectoryForm.games }} 局并训练一遍。仅发布末轮模型，完成后可点击「对局测试」。</small>
      <small v-else-if="kind === 'rounds'"
        >计划 {{ +fields.games * +fields.rounds }} 局 · 每轮
        {{ updates ? updates + " 次更新" : fields.epochs + " 遍" }} · 训练批 {{ fields.batch }} ·
        回放预热 {{ fields.warmup_samples }} 个局面
        <br />
        <template v-if="fields.auto_prune_models">
          自动清理旧模型 · 保留最近 {{ fields.keep_models }} 个
          <template v-if="fields.keep_model_every">及每 {{ fields.keep_model_every }} 轮的版本</template>
          <template v-if="fields.keep_best_model && !fields.skip_eval">、最佳评测模型</template>
          和受保护版本
        </template>
        <template v-else>自动清理已关闭，保留所有候选模型</template></small
      >
    </fieldset>
    <div v-if="!modelOnly" class="row launch">
      <small>{{
        upload != null
          ? "正在导入文件 " + upload + "%"
          : info?.busy
            ? "可以关闭面板，任务会继续运行。"
            : kind === "generate"
              ? "完成后在策略训练中选择最近一批自博弈。"
              : "完成后自动校验，点击下方「选用」应用到新对局。"
      }}</small>
      <div class="controls">
        <button
          id="train-stop"
          v-if="info?.busy"
          :disabled="pending || info.stopping"
          @click="request('stop')"
        >
          <template v-if="hasCheckpoints && info.active === variant">
            <Pause />{{ info.stopping ? "保存进度中" : "暂停训练" }}
          </template>
          <template v-else><Square />{{ info.stopping ? "停止中" : "停止" + names[info.active!] }}</template>
        </button>
        <template v-else>
          <button
            v-if="job && ['cancelled', 'failed'].includes(job.state)"
            id="train-resume"
            :disabled="locked"
            @click="resume"
          >
            <RotateCcw />恢复任务
          </button>
          <button
            id="train-start"
            class="picked"
            :disabled="importOpen || locked || !info || !ready || !!problem"
            @click="start"
          >
            <Play />{{ kind === "generate" ? "开始自博弈" : "开始训练" }}
          </button>
        </template>
      </div>
    </div>
    <div v-if="job && !modelOnly" id="train-job" :data-state="job.state" class="summary">
      <div class="row">
        <strong>{{ taskName }} · {{ hasCheckpoints && job.state === "cancelled" ? "已暂停" : phases[job.state === "running" ? job.phase : job.state] }}</strong>
        <button v-if="(placement || job.kind === 'trajectory' || job.rgsc_stats) && job.state === 'done' && job.candidate"
          :id="job.kind === 'trajectory' ? 'test-trajectory' : job.rgsc_stats ? 'test-rgsc' : 'test-stone-tree'"
          :disabled="pending" @click="emit('test', { variant, key: job.candidate })">对局测试</button>
        <button v-if="hasCheckpoints" id="test-checkpoint"
          :disabled="pending" @click="emit('test', { variant, job: job.uid })">测试最新检查点</button>
        <span v-if="job.round"
          >{{ job.rounds! > 1 ? "第 " + job.round + " / " + job.rounds + " 轮" : "" }}　{{
            job.device?.toUpperCase()
          }}
          <template v-if="job.epoch"> · 第 {{ job.epoch }}{{ job.epochs ? " / " + job.epochs : "" }} 遍</template></span
        >
      </div>
      <template v-if="nnueProgress">
        <div class="row" id="nnue-progress">
          <small>{{ nnueProgress.label }} {{ nnueProgress.current?.toLocaleString() }} / {{ nnueProgress.total?.toLocaleString() }} 个局面</small>
          <strong>总进度 {{ nnueProgress.percent }}%</strong>
        </div>
        <progress aria-label="训练与验证总进度" :value="nnueProgress.value" :max="nnueProgress.max" />
      </template>
      <progress
        v-else-if="(job.state === 'running' || (hasCheckpoints && job.state === 'cancelled')) && job.phase !== 'actor_wait'"
        :value="
          job.phase === 'annotate'
            ? job.processed
            : job.phase === 'generate'
              ? job.games
              : job.phase === 'train'
                ? job.update_target
                  ? job.steps
                  : job.seen
                : undefined
        "
        :max="job.phase === 'train' ? job.update_target || job.replay_rows || job.rows : job.target"
      />
      <small v-if="job.train_devices?.length">训练 GPU {{ job.train_devices.join('、') }}</small>
      <small v-if="job.inference_devices?.length">本轮推理 {{ inferenceUsage(job.inference_devices, job.inference_rows) }}</small>
      <template v-if="job.actor_round && job.state === 'running'">
        <small>第 {{ job.actor_round }} 轮预采样 · {{ job.actor_games }} / {{ job.actor_target }} 局 · {{ job.actor_rows }} 个局面</small>
        <progress aria-label="下一轮自博弈进度" :value="job.actor_games" :max="job.actor_target" />
        <small v-if="job.actor_inference_devices?.length">预采样推理 {{ inferenceUsage(job.actor_inference_devices, job.actor_inference_rows) }}</small>
      </template>
      <small v-if="job.dataset_name">{{ job.dataset_name }}</small>
      <small v-if="job.phase === 'annotate' && job.target">
        {{ job.teacher_depth ? "教师深度 " + job.teacher_depth : "胜负和" }} · 已处理 {{ job.processed }} / {{ job.target }} 局 · 复用 {{ job.cached ?? 0 }} 局
      </small>
      <small v-if="job.replay_rows != null"
        > {{ placement && job.kind === "policy" ? "本遍棋谱" : "经验回放" }} {{ job.replay_rows }} 个局面<span v-if="job.warming_up">
          · 未达到 {{ job.warmup_samples }} 个局面的预热门槛，本轮只生成数据</span
        ></small
      >
      <small id="train-updates" v-if="job.steps"
        >已更新 {{ job.steps }}{{ job.update_target ? " / " + job.update_target : "" }} 次 · 学习率
        {{ job.lr?.toPrecision(4) }}</small
      >
      <div class="metrics">
        <span
          >完成局数<b>{{ job.games ?? "—" }}</b></span
        >
        <span
          >样本数<b>{{ job.rows ?? job.train_rows ?? "—" }}</b></span
        >
        <template v-if="job.kind === 'import'">
          <span
            >跳过<b>{{ job.invalid ?? 0 }}</b></span
          ><span
            >重复<b>{{ job.duplicates ?? 0 }}</b></span
          >
        </template>
        <template v-else>
          <span v-if="placement && job.kind === 'policy'">本遍已训练<b>{{ job.seen ?? 0 }} / {{ job.replay_rows ?? 0 }}</b></span>
          <span v-else-if="job.kind === 'trajectory' || placement">采样推理局面<b>{{ job.requests ?? 0 }}</b></span>
          <span v-else>已知结果占比<b>{{ percent(job.valid_rate) }}</b></span>
          <span v-if="job.truncated_rate != null"
            >截断率<b>{{ percent(job.truncated_rate) }}</b></span
          >
          <span
            >损失<b>{{ job.loss?.toFixed(4) ?? "—" }}</b></span
          >
        </template>
      </div>
      <small v-if="job.kind === 'trajectory'">本轮一步胜着 {{ job.proofs ?? 0 }} 次 · 有胜负且可选多着的局面 {{ job.informative_rows ?? 0 }} 个</small>
      <small v-if="(placement || job.kind === 'trajectory') && job.action_ce != null">逐着胜和负交叉熵 {{ job.action_ce.toFixed(4) }}<template v-if="job.rcas_reply_rows != null"> · 应答样本 {{ job.rcas_reply_rows }}</template></small>
      <small v-if="job.policy_id">生成策略 {{ job.policy_id }}
        <template v-if="job.selfplay_eval === 'pure'"> · {{ routes[job.algorithm || "puct"].name }}</template>
        <template v-else-if="job.model_id"> · {{ job.model_id === "classical-v1" ? "基础评估" : "NNUE " + job.model_id }}</template>
        <template v-if="job.internal_rows"> · 本轮附加样本 {{ job.internal_rows.toLocaleString() }} 个</template>
        <template v-if="job.q_rows"> · Q 标签 {{ job.q_rows.toLocaleString() }} 个</template>
      </small>
      <small v-if="job.rgsc_stats" id="rgsc-stats">
        RGSC 遗憾池 {{ job.rgsc_stats.buffer }} 个局面 · 重开 {{ job.rgsc_stats.replay }} 局 ·
        实战候选 {{ job.rgsc_stats.bootstrap + job.rgsc_stats.trajectory }} 个 · 树内候选 {{ job.rgsc_stats.tree }} 个 ·
        有效标签 {{ job.rgsc_stats.labeled }} 条
        <template v-if="!job.rgsc_stats.labeled">。本轮无终局结果，可调高每局步数上限。</template>
      </small>
      <small v-if="job.rgsc_rows != null">遗憾训练样本 {{ job.rgsc_rows }} 条 · 排序更新 {{ job.rgsc_updates }} 次
        <template v-if="job.rgsc_mse != null"> · 末批遗憾均方误差 {{ job.rgsc_mse.toFixed(4) }}</template>
      </small>
      <small v-if="job.algorithm === 'rcas' && job.rcas">
        触发分差 {{ job.rcas.gap }} · 深搜 {{ job.rcas.deep }} 步 · 改选 {{ job.rcas.changed }} 步 ·
        抽检 {{ job.rcas.audits }} 步，改选 {{ job.rcas.audited_changes }} 步 ·
        反例 {{ job.rcas.counterexamples }} 条 · 筛查未完成 {{ job.rcas.incomplete }} 步
      </small>
      <small v-if="job.rcas?.estimated_gain != null" title="按抽检概率校正的深搜候选与原提议的估值差，不能直接换算成胜率。">
        校正估值差 {{ job.rcas.estimated_gain.toFixed(3) }} · 有效样本量 {{ job.rcas.effective_samples?.toFixed(1) }} · 无抽检覆盖 {{ job.rcas.unsupported }} 步
      </small>
      <small v-if="job.rcas_reply_rows != null && job.kind !== 'trajectory'">本遍应答 {{ job.rcas_reply_rows }} 条 · 深搜监督 {{ job.rcas_reviewed_rows }} 条 · 累计含深搜样本的更新 {{ job.rcas_updates }} 次</small>
      <small v-if="job.pruned_models">本任务已清理 {{ job.pruned_models }} 个过期候选模型，轮次记录仍可查看。</small>
      <small v-if="job.retention_warning" role="status">{{ job.retention_warning }}</small>
      <p v-if="job.arena">
        评测 {{ job.arena.wins }} 胜 {{ job.arena.draws }} 和 {{ job.arena.losses }} 负 ·
        {{ job.arena.truncated }} 截断　95% 区间 {{ job.arena.ci.map(percent).join(" – ") }} ·
        {{ job.promoted ? "已晋级" : "未晋级" }}
        <template v-if="job.arena.stats && job.arena.budget !== 'both'">
          <br />{{ job.arena.budget === "time" ? "固定时间" : "固定模拟次数" }}
          <template v-for="(s, i) in job.arena.stats" :key="i">
            <span v-if="s.moves"> · {{ i ? "候选" : "基准" }}每步 {{ (s.simulations / s.moves).toFixed(1) }} 次模拟，{{ (s.elapsed_ms / s.moves).toFixed(1) }} ms</span>
          </template>
        </template>
      </p>
      <p v-else-if="job.phase === 'arena'">已完成 {{ job.pairs_done }} 对</p>
      <p v-else-if="job.eval_skipped">已跳过评测，候选模型已保存，可手动选用。</p>
    </div>
    <p class="error" v-if="error || job?.error">{{ explain(error || job?.error || "") }}</p>
    <div class="row">
      <h4 id="versions"><b v-if="!modelOnly">3</b>选用模型</h4>
      <button id="add-model" :disabled="modelBusy" @click="modelFile?.click()">
        <Upload />导入模型
      </button>
    </div>
    <small v-if="modelOnly && upload != null" role="status">正在导入模型 {{ upload }}%</small>
    <small v-if="placement">选用模型后可在搜索设置中切换策略直出、PUCT 或 Gumbel AlphaZero。仅导入本棋种可信的 ONNX 文件。</small>
    <small v-else>
      策略模型和 NNUE 可各选一个版本，改选或取消后新开一局生效。
      仅导入可信的{{ names[variant] }} ONNX 或 CA-NNUE 文件（最大 512 MiB）。
    </small>
    <template v-if="info?.versions.length">
      <ModelFilters prefix="models" :counts="modelCounts"
        v-model:category="modelCategory" v-model:source="modelSource" />
      <div class="model-toolbar">
        <input id="models-query" type="search" v-model="modelQuery"
          aria-label="搜索模型" placeholder="搜索名称、编号、算法或备注" />
        <small role="status" v-if="filteredModels.length">
          {{ modelOffset + 1 }}–{{ modelOffset + pageModels.length }} / {{ filteredModels.length }}
        </small>
        <select v-if="filteredModels.length > 6 || modelPageSize !== 6" v-model="modelPageSize"
          aria-label="每页模型数" id="models-size">
          <option v-for="size in [6, 12, 24]" :key="size" :value="size">{{ size }} 个/页</option>
        </select>
        <div class="model-pager" v-if="modelPages > 1" role="navigation" aria-label="模型分页">
          <button id="models-prev" aria-label="上一页" :disabled="modelPage === 1" @click="modelPage--"><ChevronLeft /></button>
          <select id="models-page" aria-label="跳至模型页" v-model="modelPage">
            <option v-for="n in modelPages" :key="n" :value="n">{{ n }} / {{ modelPages }}</option>
          </select>
          <button id="models-next" aria-label="下一页" :disabled="modelPage === modelPages" @click="modelPage++"><ChevronRight /></button>
        </div>
      </div>
      <div v-if="!filteredModels.length" class="row">
        <small>没有符合条件的模型</small>
        <button id="models-reset" @click="resetModels">清除筛选</button>
      </div>
    </template>
    <small v-else-if="info">暂无模型，可导入模型或在训练完成后选用。</small>
    <div v-for="m in pageModels" :key="m.key" class="row version" :class="{ active: m.selected }" :data-kind="m.kind">
      <div>
        <strong :title="m.id">{{ m.display || m.name || m.id }}</strong>
        <small>{{ label(m) }}
          <template v-if="m.algorithm && !m.display"> · {{ routes[m.algorithm]?.name }}</template>
          <template v-if="!m.display && !m.imported && m.kind === 'policy'"> · 第 {{ m.key.split('-')[1] }} 轮</template>
          <template v-if="m.imported"> · 外部模型 · 仅推理</template>
          · {{ new Date(m.created * 1000).toLocaleString() }}
        </small>
        <small>
          <template v-if="m.kind === 'nnue'">
            {{ m.architecture ? nnueShape(m.architecture) : "512 → 32 → 1" }}
            <template v-if="m.architecture?.nnue_pikafish && nnueFeatures(m.architecture)">
              · {{ nnueFeatures(m.architecture) }}
            </template>
          </template>
          <template v-else-if="m.architecture">
            {{ m.architecture.model_channels }} 通道 · {{ m.architecture.model_blocks }} 块 · {{ !m.architecture.model_blocks ? "无残差块" : m.architecture.se_ratio ? "SE-ResNet" : "ResNet" }} · {{ policyHeads(m.architecture, true, m.validation?.outputs) }}
          </template>
          <template v-else-if="m.outputs">
            {{ m.outputs.includes("rgsc") ? "RGSC 遗憾值与排序 · " : "" }}{{ m.outputs.includes("rcas") ? "RCAS 预测头 · " : "" }}{{ m.outputs.includes("draw") ? "胜和负 WDL" : "标量价值" }}{{ m.outputs.includes("moves_left") ? " · 剩余步数" : "" }}
          </template>
          <template v-if="m.validation"> · 误差 {{ m.validation.max_error.toExponential(2) }}</template>
          <template v-if="m.validation?.int8_max_error != null"> · INT8 误差 {{ m.validation.int8_max_error.toExponential(2) }}</template>
        </small>
      </div>
      <span v-if="m.selected">
        <Check />已选用
        <button class="unselect-model" :disabled="pending" @click="request('unselect', { key: m.key })">
          取消选用
        </button>
        <button :disabled="pending" @click="emit('play', variant)">新开一局<ArrowRight /></button>
      </span>
      <button v-else :disabled="pending" class="use-model" @click="request('select', { key: m.key })">
        选用
      </button>
      <button class="test-model" :disabled="pending" @click="emit('test', { variant, key: m.key })">对局测试</button>
      <ModelExport :variant="variant" :model-key="m.key" :rpc="rpc"
        :can-export-moves="!modelOnly && !!m.architecture?.moves_left && !m.validation?.outputs?.includes('moves_left')" />
    </div>
  </div>
</template>

<style scoped>
#train-job, #versions { scroll-margin-top: 16px; }

.lab,
fieldset,
.summary {
  display: grid;
  gap: 13px;
  min-width: 0;
}
fieldset,
h4 {
  border: 0;
  padding: 0;
  margin: 0;
}
h4,
.tabs,
.flags,
.flags label,
.controls,
.version span,
.lab label.inline,
.drop {
  display: flex;
  align-items: center;
  gap: 8px;
}
h4 {
  font-size: 16px;
}
h4 b {
  display: grid;
  place-items: center;
  border-radius: 50%;
  background: #dceee5;
  color: #125b43;
  width: 24px;
  height: 24px;
  font-size: 13px;
}
.lab button {
  white-space: nowrap;
}
.lab #train-variant {
  width: 138px;
}
.tabs button {
  flex: 1;
}
.picked,
.picked:hover {
  background: var(--green);
  color: #fff;
}
.lab p,
.lab small,
.lab label,
.drop,
.metrics span {
  font-size: 13px;
  color: #58716a;
  line-height: 1.55;
}
.lab .flags input {
  width: 16px;
  height: 16px;
  accent-color: var(--green);
}
.lab label.inline {
  white-space: nowrap;
}
.lab label.inline input {
  width: 78px;
}
.lab .source-action {
  border: 0;
  padding: 5px 8px;
  font-size: 13px;
  color: var(--green);
}
.player-select {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 235px), 1fr));
  gap: 12px;
}
.player-select label { display: grid; gap: 5px; min-width: 0; }
.player-select select { min-width: 0; width: 100%; text-overflow: ellipsis; }
#px0-preset { color: var(--green); padding: 6px 10px; font-size: 13px; }
.policy-init { margin-top: 8px; }
.residual-controls {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px 12px;
  margin: 10px 0 5px;
}
.nnue-preview {
  background: #eff6f1;
  padding: 10px 14px;
  border-radius: 9px;
  font-size: 14px;
  font-variant-numeric: tabular-nums;
}
.nnue-preview strong, .pika-note { display: block; margin-top: 10px; }
.nnue-preview small { display: block; margin-top: 3px; }
.nnue-choice, .pika-sizes { display: flex; flex-wrap: wrap; gap: 6px; }
.nnue-choice button, .pika-sizes button { padding: 7px 10px; font-size: 13px; }
.nnue-choice button[aria-pressed="true"] { color: white; background: var(--green); }
.pika-sizes { margin: 0 0 12px; }
.pika-sizes button { flex: 1; color: var(--green); }
.source-panel,
.import-panel {
  display: grid;
  min-width: 0;
  gap: 9px;
}
.lab .import-range {
  display: flex;
  align-items: center;
  gap: 10px;
}
.lab #import-limit {
  width: auto;
}
.lab .drop {
  flex-direction: column;
  padding: 16px 10px;
  gap: 5px;
  color: var(--green);
  background: #f9faf8;
  border: 1px dashed #86ac98;
  white-space: normal;
}
.drop > * {
  pointer-events: none;
}
.lab .drop.dragging,
.lab .drop:hover:not(:disabled) {
  border-color: var(--green);
  background: #edf6f0;
}
.lab #train-source {
  min-width: 0;
  text-overflow: ellipsis;
}
.lab fieldset > p {
  margin: 0;
}
.lab .row small {
  overflow-wrap: anywhere;
}
.dataset {
  display: flex;
  gap: 12px;
  align-items: center;
  flex-wrap: wrap;
  font-size: 13px;
}
.dataset details[open] {
  width: 100%;
}
summary {
  cursor: pointer;
  color: #236145;
}
.advanced > summary {
  display: none;
}
.advanced:not([open]) {
  display: none;
}
.route-panel {
  display: grid;
  gap: 9px;
  border-radius: 12px;
  padding: 13px 14px;
  background: #eff6f1;
}
.route-tabs {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(144px, 1fr));
  gap: 5px;
}
.route-tabs button { padding: 9px 5px; font-size: 13px; justify-content: center; }
#route-trajectory { grid-column: 1 / -1; font-weight: 600; }
.route-tabs [aria-pressed="true"] { background: var(--green); color: white; }
.lab .param-tip {
  position: sticky;
  top: 0;
  z-index: 2;
  padding: 8px 12px;
  background: #eff6f1;
  color: #215840;
  border-radius: 8px;
}
.advanced[open] {
  display: grid;
  gap: 12px;
}
.section {
  border: 1px solid var(--border);
  padding: 10px 12px;
  border-radius: 9px;
  min-width: 0;
}
.section summary {
  font-weight: 600;
}
.section summary small {
  float: right;
  font-weight: 400;
}
.section p {
  margin: 6px 0 10px;
}
.section .flags {
  flex-wrap: wrap;
  gap: 8px 16px;
}
.section .flags label {
  margin-top: 10px;
}
.lab .section .fields {
  grid-template-columns: repeat(auto-fit, minmax(158px, 1fr));
}
.lab .section .pika-fields {
  grid-template-columns: repeat(auto-fit, minmax(142px, 1fr));
}
.lab textarea {
  display: block;
  width: 100%;
  padding: 8px;
  border-radius: 6px;
  border: 1px solid var(--border);
  resize: vertical;
}
.lab input:invalid {
  border-color: #ab382e;
}
.fields {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
}
.launch,
.version {
  border-top: 1px solid var(--border);
  padding-top: 12px;
}
.summary {
  background: #eff6f1;
  padding: 14px 16px;
  border-radius: 12px;
}
.metrics {
  display: flex;
  justify-content: space-between;
}
.metrics b {
  display: block;
  color: #164635;
  font-size: 17px;
  font-variant-numeric: tabular-nums;
}
.model-toolbar, .model-pager {
  display: flex;
  gap: 6px;
  align-items: center;
  flex-wrap: wrap;
  font-variant-numeric: tabular-nums;
}
.model-toolbar input { flex: 1 1 200px; min-width: 0; }
.model-toolbar select { width: auto; }
.model-toolbar button, .model-toolbar select, .model-toolbar input, .version :deep(button) {
  font-size: 13px;
  padding: 7px 9px;
}
.version {
  flex-wrap: wrap;
  gap: 8px;
  overflow-wrap: anywhere;
}
.version > div:first-child { flex: 1 1 280px; min-width: 0; }
.version.active > div:first-child { flex-basis: 100%; }
.version.active span { margin-right: auto; }
.version small {
  display: block;
  margin-top: 4px;
}
.version span {
  flex-wrap: wrap;
  color: var(--green);
}
.lab .error {
  color: #ab382e;
  overflow-wrap: anywhere;
}
progress {
  width: 100%;
  accent-color: var(--green);
}
</style>
