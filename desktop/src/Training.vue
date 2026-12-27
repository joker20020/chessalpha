<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, watch } from "vue"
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
import type { Variant } from "./model"

type Model = {
  key: string
  kind: "policy" | "nnue"
  id: string
  validation: { max_error: number }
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
  promoted?: boolean
  arena?: { wins: number; draws: number; losses: number; truncated: number; ci: number[] }
}
type Status = {
  job?: Job
  active?: Variant
  busy: boolean
  stopping: boolean
  versions: Model[]
  replay?: string
  previous?: object
  selected: Record<string, string>
  datasets: Data[]
}
const props = defineProps<{
  variant: Variant
  rpc: <T>(action: string, params: object) => Promise<T>
}>()
const emit = defineEmits<{ play: [v: Variant] }>()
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
const fields = ref({
  rounds: 2,
  games: 4,
  active: 2,
  threads: 4,
  simulations: 64,
  plies: 160,
  epochs: 1,
  batch: 64,
  pairs: 1,
  eval_ms: 50,
  eval_plies: 160,
})
const bootstrap = ref(false),
  follow = ref(false),
  amp = ref(false)
const device = ref("auto"),
  candidate = ref(""),
  error = ref(""),
  pending = ref(false)
const source = ref(""),
  upload = ref<number | null>(null),
  file = ref<HTMLInputElement>()
const importLimit = ref(0),
  depth = ref(0)
const generating = computed(() => ["generate", "rounds"].includes(kind.value))
const evaluating = computed(() => ["rounds", "policy"].includes(kind.value))
const percent = (n?: number) => (n == null ? "—" : (n * 100).toFixed(1) + "%")
const datasets = computed(
  () => info.value?.datasets.filter((d) => kind.value !== "policy" || !d.shard) ?? [],
)
const selected = computed(() => datasets.value.find((d) => d.id === source.value))
const locked = computed(() => pending.value || info.value?.busy || upload.value != null)
const ready = computed(() =>
  generating.value
    ? !!(bootstrap.value || candidate.value || info.value?.selected.policy)
    : !!selected.value ||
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
  const sample = datasets.value.find((d) => d.limit === 128)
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
    if (initial) recommend()
    if (
      data.job?.kind === "import" &&
      data.job.state === "done" &&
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
function start() {
  const dataset = generating.value ? null : (selected.value?.id ?? null)
  request("start", {
    kind: kind.value,
    records: kind.value === "nnue" && source.value === "true",
    options: {
      ...fields.value,
      depth: dataset && selected.value?.known ? depth.value : 2,
      dataset,
      device: device.value,
      candidate: kind.value === "nnue" ? null : candidate.value || null,
      bootstrap: bootstrap.value,
      follow_candidate: kind.value === "rounds" && follow.value,
      amp: amp.value,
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
    if (alive)
      waiting = (await call<{ uid: string }>("finish", { token, limit: importLimit.value })).uid
  } catch (e) {
    error.value = String(e)
  } finally {
    upload.value = null
    if (file.value) file.value.value = ""
    if (alive) request()
  }
}
onMounted(() => {
  request()
  timer = window.setInterval(() => request(), 600)
})
onUnmounted(() => {
  alive = false
  window.clearInterval(timer)
})
</script>

<template>
  <div class="lab">
    <div class="row">
      <h4><b>1</b> 选择训练目标</h4>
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
        <small v-else-if="source === 'replay'">使用最近完成的自博弈批次，按实际搜索比例学习。</small>
      </template>
      <div class="fields" v-else>
        <label v-if="kind === 'rounds'"
          >训练轮数<input id="train-rounds" v-model.number="fields.rounds" type="number" min="1"
        /></label>
        <label
          >每轮局数<input id="train-games" v-model.number="fields.games" type="number" min="1"
        /></label>
        <label
          >每步模拟<input id="train-sims" v-model.number="fields.simulations" type="number" min="1"
        /></label>
        <label
          >每局步限<input id="train-plies" v-model.number="fields.plies" type="number" min="1"
        /></label>
      </div>
      <div class="flags" v-if="generating">
        <label
          ><input id="train-bootstrap" type="checkbox" v-model="bootstrap" />无权重时允许从零启动</label
        >
        <label v-if="kind === 'rounds'"
          ><input type="checkbox" v-model="follow" />下轮使用上一轮实验模型</label
        >
      </div>
      <small v-if="generating && !candidate && !info?.selected.policy && !bootstrap"
        >还没有策略模型。首次自博弈请勾选上方「无权重时允许从零启动」。</small
      >
      <div class="row">
        <label v-if="kind !== 'generate'" class="inline"
          >设备<select id="train-device" v-model="device">
            <option value="auto">自动选择</option>
            <option value="cpu">CPU</option>
            <option value="cuda">CUDA</option>
          </select></label
        >
        <label v-if="kind !== 'generate'" class="inline"
          >训练遍数<input type="number" v-model.number="fields.epochs" min="1"
        /></label>
        <button
          id="advanced"
          @click="
            ($refs.advanced as HTMLDetailsElement).open = !($refs.advanced as HTMLDetailsElement).open
          "
        >
          <SlidersHorizontal />高级设置
        </button>
      </div>
      <details ref="advanced" class="advanced">
        <summary>更多参数</summary>
        <div class="fields">
          <label v-if="kind !== 'generate'"
            >批大小<input type="number" min="1" v-model.number="fields.batch"
          /></label>
          <label v-if="kind === 'nnue' && selected?.known && !selected.shard"
            >评估标注<select v-model="depth">
              <option :value="0">仅胜负</option>
              <option :value="1">浅搜 1 层</option>
              <option :value="2">浅搜 2 层</option>
            </select></label
          >
          <template v-if="generating">
            <label
              >并发局数<input id="train-active" type="number" v-model.number="fields.active" min="1"
            /></label>
            <label
              >搜索线程<input type="number" v-model.number="fields.threads" min="1" max="32"
            /></label>
          </template>
          <template v-if="evaluating">
            <label
              >评测对数<input type="number" min="1" max="400" v-model.number="fields.pairs"
            /></label>
            <label>每步毫秒<input type="number" min="10" v-model.number="fields.eval_ms" /></label>
            <label
              >评测步限<input id="eval-plies" type="number" min="1" v-model.number="fields.eval_plies"
            /></label>
          </template>
        </div>
        <label v-if="kind !== 'nnue'"
          >初始策略<select v-model="candidate">
            <option value="">当前版本{{ info?.selected.policy ? "" : "（暂无策略权重）" }}</option>
            <option
              v-for="m in info?.versions.filter((m) => m.kind === 'policy')"
              :key="m.key"
              :value="m.key"
            >
              {{ m.id }}
            </option>
          </select></label
        >
        <div class="flags" v-if="evaluating && device !== 'cpu'">
          <label><input type="checkbox" v-model="amp" />CUDA 混合精度</label>
        </div>
        <small v-if="evaluating">每对评测交换先后手。少于 100 对时只保存候选模型，需手动选用。</small>
      </details>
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
          <button id="train-start" class="picked" :disabled="locked || !info || !ready" @click="start">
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
                ? job.seen
                : undefined
        "
        :max="job.phase === 'train' ? job.rows : job.target"
      />
      <small v-if="job.dataset_name">{{ job.dataset_name }}</small>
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
      <button id="train-rollback" :disabled="!info?.previous || pending" @click="request('rollback')">
        <RotateCcw />回滚
      </button>
    </div>
    <small v-if="!info?.versions.length"
      >完成训练后，已通过校验的模型会列在这里。当前对局不受影响。</small
    >
    <div v-for="m in info?.versions" :key="m.key" class="row version">
      <div>
        <strong>{{ label(m) }}</strong
        >　{{ new Date(m.created * 1000).toLocaleString()
        }}<small>{{ m.id }} · 误差 {{ m.validation.max_error.toExponential(2) }}</small>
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
