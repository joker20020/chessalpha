<script setup lang="ts">
import { nextTick, computed, onMounted, onUnmounted, ref, watch } from "vue"
import {
  Play,
  Square,
  RotateCcw,
  Check,
  Upload,
  Database,
  SlidersHorizontal,
  ArrowRight,
} from "lucide-vue-next"
import DataManager from "./DataManager.vue"
import Presets from "./Presets.vue"
import type { Variant } from "./model"

type Model = {
  name?: string
  key: string
  kind: "policy" | "nnue"
  id: string
  validation?: { max_error: number }
  imported?: boolean
  architecture?: Record<string, number>
  created: number
}
type Data = {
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
}
type Job = {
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
  loss?: number
  epoch?: number
  valid_rate?: number
  truncated_rate?: number
  policy_id?: string
  device?: string
  pairs_done?: number
  dataset?: string
  dataset_name?: string
  invalid?: number
  duplicates?: number
  processed?: number
  seen?: number
  steps?: number
  update_target?: number
  replay_rows?: number
  warmup_samples?: number
  warming_up?: boolean
  lr?: number
  promoted?: boolean
  arena?: { wins: number; draws: number; losses: number; truncated: number; ci: number[] }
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
  previous?: object
  selected: Record<string, string>
  datasets: Data[]
}
const props = defineProps<{
  history?: boolean
  variant: Variant
  rpc: <T>(action: string, params: object) => Promise<T>
}>()
const emit = defineEmits<{ view: [boolean]; preview: [record: object]; play: [v: Variant] }>()
const variant = ref(props.variant)
const names = { xiangqi: "中国象棋", chess: "国际象棋" }
const tasks = { nnue: "局面评估", policy: "策略与价值", generate: "只生成棋谱", rounds: "自博弈训练" }
const help = {
  nnue: "推荐入门。用棋谱训练 NNUE，让引擎判断哪一方占优。",
  policy: "学习下一步走法和胜负。实战棋谱模仿棋手，自博弈数据学习搜索的访问比例。",
  generate: "让 AI 自己下棋，保存对局与搜索分布。完成后可选择「策略与价值」训练。",
  rounds: "每轮依次下棋、训练策略网络、校验导出并交换先后手评测。无需准备棋谱。",
}
const phases: Record<string, string> = {
  warmup: "回放预热",
  queued: "排队中",
  init: "初始化",
  import: "检查走法与去重",
  generate: "自博弈",
  train: "正在训练",
  annotate: "准备训练样本",
  export: "导出校验",
  arena: "配对评测",
  complete: "已完成",
  done: "已完成",
  failed: "失败",
  cancelled: "已停止",
}
const kind = ref<keyof typeof tasks>("nnue")
const info = ref<Status>()
const job = computed(() => info.value?.job)
const device = ref("auto"),
  candidate = ref(""),
  error = ref(""),
  pending = ref(false)
const source = ref(""),
  upload = ref<number | null>(null),
  file = ref<HTMLInputElement>()
const modelFile = ref<HTMLInputElement>()
const importLimit = ref(0)
const generating = computed(() => ["generate", "rounds"].includes(kind.value))
const evaluating = computed(() => ["rounds", "policy"].includes(kind.value))
const percent = (n?: number) => (n == null ? "—" : (n * 100).toFixed(1) + "%")
const datasets = computed(
  () => info.value?.datasets.filter((d) => kind.value !== "policy" || !d.shard) ?? [],
)
const selected = computed(() => datasets.value.find((d) => d.id === source.value))
type Form = Record<string, number | boolean | string>
type Field = {
  group: string
  modes: string[]
  label: string
  min?: number
  max?: number
  integer?: boolean
}
type Schema = {
  quick: Record<string, Form>
  fields: Record<string, Field>
  defaults: Record<string, Form>
}
const schema = ref<Schema>()
const forms = ref<Record<string, Form>>({})
const formKey = computed(() => variant.value + "/" + kind.value)
const fields = computed(() => forms.value[formKey.value] ?? {})
const initialPolicy = computed(() =>
  info.value?.versions.find((m) => m.key === (candidate.value || info.value?.selected.policy)),
)
const inherit = computed(() => evaluating.value && !!initialPolicy.value && !fields.value.fresh_policy)
const network = computed(() =>
  inherit.value ? initialPolicy.value?.architecture ?? schema.value?.defaults.policy : fields.value,
)
const updates = computed(() => (evaluating.value ? Number(fields.value.updates_per_round) : 0))
const starts = ref<Record<string, string>>({})
const notes: Record<string, string> = {
  策略网络结构:
    "续训自动沿用原网络结构。勾选从头训练后可修改结构，初始模型仍可生成棋谱，后续轮次可继续使用新候选。",
  更新与回放:
    "每轮更新次数大于 0 时替代训练遍数，数据用完后重新打乱。自博弈先按轮数筛选，再保留最新局面。未达到回放预热数量时只生成数据。",
  优化器: "训练批大小按局面计。学习率从每轮第一次更新起线性升至目标值，预热设为 0 可直接使用目标值。",
  检查点:
    "更新间隔与遍数间隔任一满足就保存。正常结束和训练中手动停止时也会保存。保留总数覆盖本任务所有轮次，含最新一次。",
  "NNUE 标注": "只用胜负需有已知结果。教师深度大于 0 时可混合搜索评估与胜负标签。",
  并行与批推理:
    "并发局数 × 每树线程不能超过搜索线程总数。批推理只用于有策略网络的搜索，自动上限为 8。评测还会按评测线程数限制组批。",
  "MCTS 搜索": "虚访问与虚损失帮助并行线程探索不同分支。根噪声和温度仅用于自博弈。",
  "B 战术融合": "在满足触发条件的叶节点做短程搜索。节点预算用尽后使用策略网络估值。",
  "Alpha-Beta 搜索": "控制教师标注或战术搜索。关闭置换表、静态搜索或 LMR 时，对应细项不生效。",
  "D 根节点复核": "只在评测中对双方同时启用。自博弈始终按访问分布选招，不做根节点改判。",
  评测与晋级: "每对评测交换先后手。至少 100 对且通过置信区间与战术检查才可自动晋级。",
}
const ids: Record<string, string> = { eval_plies: "eval-plies", active: "train-active" }
const manager = ref(!!props.history),
  replayKey = ref("")
watch(manager, (value) => emit("view", value))
function switchHistory(v: Variant) {
  variant.value = v
  change()
}
const advanced = ref<HTMLDetailsElement>()
function applyPreset(data: { fields: Form; device: string; starts?: string }) {
  forms.value[formKey.value] = { ...schema.value!.defaults[kind.value], ...data.fields }
  device.value = data.device
  starts.value[formKey.value] = data.starts ?? ""
}
function resetForm(quick = false) {
  if (!schema.value) return
  forms.value[formKey.value] = { ...(quick ? schema.value.quick : schema.value.defaults)[kind.value] }
  device.value = "auto"
  candidate.value = ""
  if (kind.value === "nnue" && selected.value?.known) fields.value.depth = 0
  starts.value[formKey.value] = ""
}
const applicable = computed(() =>
  Object.entries(schema.value?.fields ?? {}).filter(
    ([key, spec]) =>
      spec.modes.includes(kind.value) &&
      !(inherit.value && spec.group === "策略网络结构" && key !== "fresh_policy") &&
      !(
        kind.value === "nnue" &&
        selected.value?.shard &&
        (spec.group === "Alpha-Beta 搜索" || ["threads", "valid", "depth", "use_teacher"].includes(key))
      ),
  ),
)
const groups = computed(() => {
  const sections: Record<string, Record<string, Field>> = {}
  for (const [key, spec] of applicable.value) {
    if (spec.group === "基本参数") continue
    ;(sections[spec.group] ??= {})[key] = spec
  }
  return sections
})
const problem = computed(() => {
  const f = fields.value
  if (!schema.value) return "正在加载参数…"
  if (inherit.value && initialPolicy.value?.imported)
    return "外部 ONNX 仅支持推理。请在「高级设置与预设 → 策略网络结构」勾选从头训练，或切换初始策略。"
  for (const [k, s] of applicable.value) {
    if (s.min == null) continue
    const n = f[k]
    if (
      typeof n !== "number" ||
      !Number.isFinite(n) ||
      n < s.min ||
      n > s.max! ||
      (s.integer && !Number.isInteger(n))
    )
      return s.label + " 需填写 " + s.min + " 至 " + s.max + (s.integer ? " 的整数" : " 的数值")
  }
  if (generating.value) {
    if (+f.active > Math.min(+f.games, +f.threads))
      return "请在「并行与批推理」中调低并发局数，不能超过每轮局数或搜索线程数。"
    if (+f.active * +f.workers_per_tree > +f.threads) return "并发局数 × 每树线程超过搜索线程总数。"
  }
  if (kind.value === "rounds") {
    const max = +f.games * +f.plies * Math.min(+f.rounds, +f.replay_rounds || +f.rounds)
    if (+f.warmup_samples > Math.min(max, +f.replay_capacity || max))
      return "回放预热数量超过回放容量或计划能生成的最多局面数。"
  }
  if (evaluating.value && !f.policy_weight && !f.value_weight) return "策略和价值损失权重不能同时为零。"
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
    if (schema.value && kind.value === "nnue") fields.value.depth = selected.value?.known ? 0 : 2
  },
)
async function loadParameters() {
  try {
    schema.value = await props.rpc<Schema>("training.parameters", { variant: variant.value })
    resetForm()
  } catch (e) {
    error.value = String(e)
  }
}
const locked = computed(
  () => pending.value || info.value?.busy || info.value?.installing ||
    info.value?.component === "missing" || upload.value != null,
)
const ready = computed(() =>
  generating.value
    ? !!(fields.value.bootstrap || candidate.value || info.value?.selected.policy)
    : !!selected.value ||
      (kind.value === "policy" && source.value === "history" && !!replayKey.value) ||
      ["true", "false"].includes(source.value) ||
      !!(info.value?.replay && source.value === "replay"),
)
const taskName = computed(() =>
  job.value?.kind === "import" ? "棋谱导入" : tasks[job.value?.kind as keyof typeof tasks],
)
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
    .replace("empty source", "本地棋谱库还没有该棋种的可用对局，请先保存一盘棋或添加数据集。")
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
      data.job?.kind === "import" &&
      data.job.state === "done" &&
      data.datasets.some((d) => d.id === data.job?.uid) &&
      (initial || waiting === data.job.uid)
    ) {
      source.value = data.job.uid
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
  candidate.value = ""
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
async function refreshManager() {
  await request()
  if (candidate.value && !info.value?.versions.some((m) => m.key === candidate.value))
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
  if (action === "select") {
    await request("select", { key })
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
  kind.value = type as keyof typeof tasks
  await nextTick()
  if (typeof options.dataset === "string" && datasets.value.some((d) => d.id === options.dataset))
    source.value = options.dataset
  if (
    typeof options.candidate === "string" &&
    info.value?.versions.some((m) => m.key === options.candidate)
  )
    candidate.value = options.candidate
  else candidate.value = ""
  await nextTick()
  const fields: Form = {}
  for (const [key, value] of Object.entries(options)) {
    if (schema.value?.fields[key] && (typeof value === "number" || typeof value === "boolean"))
      fields[key] = value
  }
  applyPreset({
    fields,
    device: String(options.device ?? "auto"),
    starts: Array.isArray(options.starts) ? options.starts.join("\n") : "",
  })
  if (advanced.value) advanced.value.open = true
  error.value = ""
}
function start() {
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
      candidate: kind.value === "nnue" ? null : candidate.value || null,
      amp: evaluating.value && device.value !== "cpu" && !!fields.value.amp,
    },
  })
}
async function add(f?: File) {
  if (!f || locked.value) return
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
      const result = await call<{ uid?: string }>("finish", { token, limit: importLimit.value })
      waiting = result.uid ?? ""
    }
  } catch (e) {
    error.value = String(e)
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
  <DataManager
    v-if="manager"
    :key="variant"
    @variant="switchHistory"
    :variant="variant"
    :locked="!!locked || !info"
    :rpc="rpc"
    @back="manager = false"
    @refresh="refreshManager"
    @preview="emit('preview', $event)"
    @resume="resumeJob"
    @use="fromLibrary"
    @reuse="reuse"
  />
  <div class="lab" v-else>
    <div class="row" v-if="info && info.component !== 'dev'">
      <small v-if="info.installing">请在安装窗口中完成操作。</small>
      <small v-else-if="info.component === 'missing'">训练和导入数据集需要 CPU 或 CUDA 组件。请选择随安装包提供的 ZIP 文件。</small>
      <small v-else>已安装 {{ info.component.toUpperCase() }} 训练组件</small>
      <button id="train-install" :disabled="info.busy || pending || info.installing || upload != null"
        @click="request('install')">{{ info.component === 'missing' ? '安装训练组件' : '更换训练组件' }}</button>
    </div>
    <div class="row">
      <h4><b>1</b> 选择训练目标</h4>
      <button id="data-manager" :disabled="pending || upload != null" @click="manager = true">
        <Database />训练记录与数据管理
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
    <fieldset :disabled="locked">
      <div class="tabs">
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
      <p>{{ help[kind] }}</p>
      <h4><b>2</b>{{ generating ? "设置自博弈" : "选择训练数据" }}</h4>
      <template v-if="!generating">
        <div class="row">
          <select id="train-source" v-model="source" aria-label="训练数据">
            <option disabled value="">添加棋谱或先生成自博弈数据</option>
            <option v-for="d in datasets" :key="d.id" :value="d.id">
              {{ d.name }} · {{ d.games.toLocaleString() }} 局
            </option>
            <option v-if="kind === 'nnue'" value="true">本地已保存棋谱</option>
            <option v-if="kind === 'nnue'" value="false">内置 6 个示例局面 · 仅体验</option>
            <option v-if="kind === 'policy' && replayKey" value="history">
              历史自博弈 · {{ replayKey.slice(0, 8) }} 第 {{ replayKey.split("-")[1] }} 轮
            </option>
            <option v-if="kind === 'policy' && info?.replay" value="replay">最近一批自博弈</option>
          </select>
          <button id="add-dataset" @click="file?.click()"><Upload />添加数据集</button>
          <input
            ref="file"
            hidden
            type="file"
            id="dataset-file"
            accept=".pgn,.pgns,.gz,.bz2,.zst,.json,.jsonl,.db,.sqlite3,.cashard"
            @change="add(file?.files?.[0])"
          />
        </div>
        <div class="drop" @dragover.prevent @drop.prevent="add($event.dataTransfer?.files[0])">
          <Database /><span
            >可拖入
            {{
              variant === "xiangqi" ? "ICCS 坐标 PGN / PGNS" : "标准 PGN / PGN.ZST（SAN）"
            }}、JSONL、JSON、项目 SQLite 或 NNUE .cashard</span
          >
          <select aria-label="导入范围" v-model="importLimit">
            <option :value="0">导入全部</option>
            <option :value="128">先试 128 局</option>
            <option :value="1000">前 1000 局</option>
          </select>
        </div>
        <div v-if="selected" class="dataset">
          <strong>{{ selected.rows.toLocaleString() }} 个样本</strong>
          <span
            >有效 {{ selected.games.toLocaleString() }} 局 · 重复 {{ selected.duplicates }} · 跳过
            {{ selected.invalid }} · 残局 {{ selected.endings }}</span
          >
          <details v-if="selected.errors.length">
            <summary>查看跳过原因</summary>
            <p v-for="e in selected.errors" :key="e">{{ explain(e) }}</p>
          </details>
          <p v-if="selected.games > 1000">完整数据集训练可能较久。首次体验可选 128 局入门数据。</p>
        </div>
        <small v-else-if="source === 'true'"
          >使用棋谱库中本棋种当前保存的主线，请先保存至少一局。</small
        >
        <small v-else-if="source === 'false'">可以直接开始体验。正式训练请添加自己的棋谱。</small>
        <small v-else-if="source === 'history'">使用所选历史轮次的自博弈分片。</small>
        <small v-else-if="source === 'replay'">使用最近完成的自博弈批次，按实际搜索比例学习。</small>
      </template>
      <div class="fields" v-else>
        <label
          >自博弈轮数<input id="train-rounds" v-model.number="fields.rounds" type="number" min="1"
        /></label>
        <label
          >每轮局数<input id="train-games" v-model.number="fields.games" type="number" min="1"
        /></label>
        <label
          >每步模拟<input id="train-sims" v-model.number="fields.simulations" type="number" min="1"
        /></label>
        <label
          >每局半回合上限<input id="train-plies" v-model.number="fields.plies" type="number" min="1"
        /></label>
      </div>
      <small v-if="generating"
        >常规参数适合持续训练，可能耗时数小时。初次试跑可在「高级设置与预设」选择快速测试。</small
      >
      <div class="flags" v-if="generating">
        <label
          ><input
            id="train-bootstrap"
            type="checkbox"
            v-model="fields.bootstrap"
          />无权重时允许从零启动</label
        >
        <label v-if="kind === 'rounds'"
          ><input type="checkbox" v-model="fields.follow_candidate" />下轮使用上一轮实验模型</label
        >
      </div>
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
      <details ref="advanced" class="advanced">
        <summary>更多参数</summary>
        <small v-if="evaluating && network && !(inherit && initialPolicy?.imported)" id="network-summary">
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
          :data="{
            fields: inherit ? { ...fields, ...initialPolicy?.architecture } : fields,
            device,
            starts: starts[formKey],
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
        <details
          v-for="(group, name) in groups"
          :key="name"
          class="section"
          :open="name === '更新与回放'"
        >
          <summary>
            {{ name }} <small>{{ Object.keys(group).length }} 项</small>
          </summary>
          <p>{{ notes[name] }}</p>
          <div class="fields">
            <template v-for="(spec, key) in group" :key="key">
              <label v-if="spec.min != null" :title="key + ' · ' + spec.min + ' – ' + spec.max">
                {{ spec.label }}
                <input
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
              <label v-if="spec.min == null" :title="key"
                ><input :id="'param-' + key" type="checkbox" v-model="fields[key]" />{{
                  spec.label
                }}</label
              >
            </template>
          </div>
        </details>
        <label v-if="kind !== 'nnue'"
          >初始策略<select v-model="candidate">
            <option value="">当前版本{{ info?.selected.policy ? "" : "（暂无策略权重）" }}</option>
            <option
              v-for="m in info?.versions.filter((m) => m.kind === 'policy')"
              :key="m.key"
              :value="m.key"
            >
              {{ m.name || m.id }}{{ m.imported ? "（仅推理）" : "" }}
            </option>
          </select></label
        >
        <div class="flags" v-if="evaluating && device !== 'cpu'">
          <label><input type="checkbox" v-model="fields.amp" />CUDA 混合精度</label>
        </div>
        <small v-if="evaluating">每对评测交换先后手。少于 100 对时只保存候选模型，需手动选用。</small>
      </details>
      <small v-if="problem" class="error">{{ problem }}</small>
      <small v-else-if="kind === 'rounds'"
        >计划 {{ +fields.games * +fields.rounds }} 局 · 每轮
        {{ updates ? updates + " 次更新" : fields.epochs + " 遍" }} · 训练批 {{ fields.batch }} ·
        回放预热 {{ fields.warmup_samples }} 个局面</small
      >
    </fieldset>
    <div class="row launch">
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
          <Square />{{ info.stopping ? "停止中" : "停止" + names[info.active!] }}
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
            :disabled="locked || !info || !ready || !!problem"
            @click="start"
          >
            <Play />{{ kind === "generate" ? "开始自博弈" : "开始训练" }}
          </button>
        </template>
      </div>
    </div>
    <div v-if="job" id="train-job" :data-state="job.state" class="summary">
      <div class="row">
        <strong>{{ taskName }} · {{ phases[job.state === "running" ? job.phase : job.state] }}</strong>
        <span v-if="job.round"
          >{{ job.rounds! > 1 ? "第 " + job.round + " / " + job.rounds + " 轮" : "" }}　{{
            job.device?.toUpperCase()
          }}
          {{ job.epoch ? " · 第 " + job.epoch + " 遍" : "" }}</span
        >
      </div>
      <progress
        v-if="job.state === 'running'"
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
      <small v-if="job.dataset_name">{{ job.dataset_name }}</small>
      <small v-if="job.replay_rows != null"
        >经验回放 {{ job.replay_rows }} 个局面<span v-if="job.warming_up">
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
          <span
            >价值有效率<b>{{ percent(job.valid_rate) }}</b></span
          >
          <span v-if="job.truncated_rate != null"
            >截断率<b>{{ percent(job.truncated_rate) }}</b></span
          >
          <span
            >损失<b>{{ job.loss?.toFixed(4) ?? "—" }}</b></span
          >
        </template>
      </div>
      <small v-if="job.policy_id">生成模型 {{ job.policy_id }}</small>
      <p v-if="job.arena">
        评测 {{ job.arena.wins }} 胜 {{ job.arena.draws }} 和 {{ job.arena.losses }} 负 ·
        {{ job.arena.truncated }} 截断　95% 区间 {{ job.arena.ci.map(percent).join(" – ") }} ·
        {{ job.promoted ? "已晋级" : "未晋级" }}
      </p>
      <p v-else-if="job.phase === 'arena'">已完成 {{ job.pairs_done }} 对</p>
    </div>
    <p class="error" v-if="error || job?.error">{{ explain(error || job?.error || "") }}</p>
    <div class="row">
      <h4><b>3</b>选用模型</h4>
      <button id="add-model" :disabled="locked" @click="modelFile?.click()">
        <Upload />导入模型
      </button>
      <input
        ref="modelFile"
        hidden
        type="file"
        id="model-file"
        accept=".onnx,.nnue"
        @change="add(modelFile?.files?.[0])"
      />
      <button id="train-rollback" :disabled="!info?.previous || pending" @click="request('rollback')">
        <RotateCcw />回滚
      </button>
    </div>
    <small>
      请导入可信的{{ names[variant] }} ONNX 策略模型或 CA-NNUE 模型（最大 512 MiB）。选用后新开一局生效。
    </small>
    <div v-for="m in info?.versions" :key="m.key" class="row version">
      <div>
        <strong>{{ label(m) }}</strong
        >　{{ new Date(m.created * 1000).toLocaleString()
        }}<small>{{ m.name || m.id }}
          <template v-if="m.imported"> · 外部模型 · 仅推理</template>
          <template v-if="m.architecture">
            · {{ m.architecture.model_channels }} 通道 · {{ m.architecture.model_blocks }} 块
          </template>
          <template v-if="m.validation"> · 误差 {{ m.validation.max_error.toExponential(2) }}</template>
        </small>
      </div>
      <span v-if="info?.selected[m.kind] === m.key"
        ><Check />已选用 <button @click="emit('play', variant)">新开一局<ArrowRight /></button
      ></span>
      <button v-else :disabled="pending" class="use-model" @click="request('select', { key: m.key })">
        选用
      </button>
    </div>
  </div>
</template>

<style scoped>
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
.drop {
  border: 1px dashed #b8cfc4;
  border-radius: 9px;
  padding: 9px 12px;
}
.drop span {
  flex: 1;
}
.lab .drop select {
  width: 125px;
  min-width: 0;
}
.lab #train-source {
  min-width: 0;
  flex: 1;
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
.version small {
  display: block;
  margin-top: 4px;
}
.version span {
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
