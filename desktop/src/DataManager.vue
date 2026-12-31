<script setup lang="ts">
import { computed, ref, onMounted, watch } from "vue"
import { ChevronLeft, RefreshCw, Trash2, RotateCcw, Pencil, ChevronRight, Upload, Download } from "lucide-vue-next"
import { routes, type Route } from "./routes"
import ModelExport from "./ModelExport.vue"
import ModelFilters from "./ModelFilters.vue"
import { useModelFilters } from "./modelFilters"
import DatasetBuilder from "./DatasetBuilder.vue"
import DatasetValidation from "./DatasetValidation.vue"
import StorageCleanup from "./StorageCleanup.vue"
import type { MatchTarget, NetworkShape, Variant } from "./model"

import { intersection, variants } from "./model"
const tabs = { job: "训练记录", dataset: "数据集", validation: "算法验证", model: "模型", trash: "回收站", storage: "存储清理" }
type Category = keyof typeof tabs
type Item = {
  category: Category
  id?: string
  display?: string
  alias?: string
  group?: string
  imported?: boolean
  architecture?: NetworkShape
  algorithm?: Route
  can_export_moves?: boolean
  key: string
  name: string
  note: string
  created: number
  trash: boolean
  kind?: string
  state?: string
  selected?: boolean
  shared?: boolean
  shard?: boolean
  teacher_depth?: number
  teacher?: string
  loss?: number
  round?: number
  rounds?: number
  games?: number
  rows?: number
}
type Round = {
  round: number
  checkpoints: number
  candidate?: string
  model_pruned?: boolean
  replay: boolean
  rows?: number
  train_rows?: number
  replay_rows?: number
  loss?: number
  steps?: number
  valid_loss?: number
  warming_up?: boolean
  eval_skipped?: boolean
  arena?: { wins: number; draws: number; losses: number; truncated: number }
}
type RoundPage = {
  rounds: Round[]
  round_count: number
  round_page: number
  round_pages: number
  through: number | null
}
type Info = Partial<RoundPage> & {
  bytes: number
  blocked?: string
  data: {
    error?: string
    elapsed?: number
    dataset_name?: string
    valid_rate?: number
    model_id?: string
    known?: number
    teacher?: string
    train_rows?: number
    valid_rows?: number
    duplicates?: number
    invalid?: number
    id?: string
  }
  options?: Record<string, unknown>
}
const props = defineProps<{
  variant: Variant
  locked: boolean
  modelBusy: boolean
  upload: number | null
  uploadError: string
  job?: {
    kind: string; uid: string; state: string; phase: string; error?: string; target?: number
    games?: number; processed?: number; dataset_name?: string; rows?: number; duplicates?: number
    truncated?: number; cached?: number
  }
  stopping?: boolean
  gpuAvailable: boolean
  modelOnly: boolean
  openPlay?: boolean
  datasetsFirst?: boolean
  rpc: <T>(action: string, p: object) => Promise<T>
}>()
const emit = defineEmits<{
  variant: [Variant]
  section: ["data" | "history"]
  back: []
  refresh: [clearedReplay?: boolean | string[]]
  importModel: []
  preview: [object]
  test: [MatchTarget]
  resume: [string]
  use: [string, string]
  reuse: [string, Record<string, unknown>]
  startData: [string, object]
  stop: []
}>()
const builder = ref<"play" | "label">()
const source = ref("")
const dataJob = computed(() => props.job && ["nnue_play", "label"].includes(props.job.kind) ? props.job : undefined)
const datasets = computed(() => items.value.filter(i => i.category === "dataset" && !i.trash))
function validateDataset(key = "") {
  choose("validation")
  source.value = key
}
function build(mode: "play" | "label", key = "") {
  back()
  source.value = key
  builder.value = mode
}
watch(() => [dataJob.value?.uid, dataJob.value?.state].join("/"), async () => {
  if (!dataJob.value) return
  if (["queued", "running", "done"].includes(dataJob.value.state)) builder.value = undefined
  if (dataJob.value.state === "done") {
    if (tab.value === "dataset") {
      query.value = ""
      page.value = 0
    }
    await run(refresh)
  }
})
const items = ref<Item[]>([]),
  tab = ref<Category>(props.openPlay || props.datasetsFirst ? dataTab() : "job"),
  item = ref<Item>(),
  detail = ref<Info>()
const itemLocked = computed(() => item.value?.category === "model" ? props.modelBusy : props.locked)
const query = ref(""),
  filter = ref(""),
  note = ref(""),
  name = ref(""),
  editing = ref(false),
  confirm = ref(false),
  page = ref(0),
  index = ref(1)
const error = ref(""),
  busy = ref(false)
const kinds: Record<string, string> = {
  nnue: "局面评估",
  policy: "策略与价值",
  rounds: "自博弈训练",
  trajectory: "单轨迹成对策略改进",
  generate: "生成棋谱",
  nnue_play: "NNUE 自博弈",
  label: "生成教师评分",
  import: "棋谱导入",
}
const states: Record<string, string> = {
  done: "已完成",
  queued: "排队中",
  running: "运行中",
  cancelled: "已停止",
  failed: "失败",
}
function desc(i: Item) {
  return [
    i.kind ? kinds[i.kind] : tabs[i.category],
    i.algorithm && routes[i.algorithm]?.name,
    i.imported && "外部导入",
    i.state && states[i.state],
    i.shared && "共享",
    i.teacher_depth && !i.name.includes("深度 ") ? (i.teacher === "classical-v1" ? "基础评估" : "NNUE") + " · 深度 " + i.teacher_depth : "",
    i.selected && "已选用",
    i.round && "第 " + i.round + " / " + i.rounds + " 轮",
    i.games && i.games + " 局",
    i.rows && i.rows.toLocaleString() + " 个样本",
    i.loss != null && "损失 " + i.loss.toFixed(4),
  ]
    .filter(Boolean)
    .join(" · ")
}
const { category: modelCategory, source: modelSource, counts: modelCounts, rows: filteredModels, reset: resetModels } =
  useModelFilters(computed(() => items.value.filter(i => i.category === "model" && !i.trash)), query)
const rows = computed(() => tab.value === "model" ? filteredModels.value :
  items.value.filter(
    (i) =>
      (tab.value === "trash" ? i.trash : i.category === tab.value && !i.trash) &&
      (!filter.value || filter.value === i.state) &&
      [i.name, i.key, i.note, desc(i)]
        .join(" ")
        .toLowerCase()
        .includes(query.value.trim().toLowerCase()),
  ),
)
const pageRows = computed(() => rows.value.slice(page.value * 12, page.value * 12 + 12))
const batchLabels = { trash: "移入回收站", purge: "永久删除", restore: "恢复", note: "追加备注", export: "导出模型" }
type BatchOp = keyof typeof batchLabels
type BatchResult = {
  succeeded: number
  failures: { category: Category; key: string; error: string }[]
  directory?: string
}
const token = (i: Pick<Item, "category" | "key">) => i.category + "." + i.key
const checked = ref(new Set<string>())
const chosen = computed(() => rows.value.filter(i => checked.value.has(token(i))))
const pageCount = computed(() => pageRows.value.filter(i => checked.value.has(token(i))).length)
const batchOp = ref<BatchOp>()
const batchNote = ref("")
const batchProgress = ref("")
type BatchReport = { op: BatchOp; count: number; errors: string[]; directory?: string; unknown?: number }
const outcome = ref<BatchReport>()
const deleteLocked = computed(() => props.modelBusy || (props.locked && chosen.value.some(i => i.category !== "model")))
function clearBatch() {
  checked.value.clear()
  batchOp.value = outcome.value = undefined
  batchNote.value = ""
}
watch([query, tab, filter, modelCategory, modelSource], () => {
  page.value = 0
  clearBatch()
})
function togglePage() {
  const clear = pageCount.value === pageRows.value.length
  for (const i of pageRows.value) {
    if (clear) checked.value.delete(token(i))
    else checked.value.add(token(i))
  }
}
function startBatch(op: BatchOp) {
  outcome.value = undefined
  if (op === "export" || op === "restore") applyBatch(op)
  else batchOp.value = op
}
function applyBatch(op: BatchOp) {
  const targets = chosen.value
  if (!targets.length || ((op === "trash" || op === "purge") && deleteLocked.value)) return
  run(async () => {
    const report: BatchReport = { op, count: 0, errors: [] }
    const failures = new Set<string>()
    const removedJobs: string[] = []
    // Bound IPC payloads even when all pages of a long history are selected.
    const limit = op === "export" ? 4 : 50
    try {
      for (let offset = 0; offset < targets.length; offset += limit) {
        batchProgress.value = batchLabels[op] + " · " + offset + " / " + targets.length
        const group = targets.slice(offset, offset + limit)
        const result = await props.rpc<BatchResult>("training.batch", {
          variant: props.variant, op, items: group.map(({ key, category }) => ({ key, category })),
          confirm: batchOp.value === op, note: batchNote.value,
        })
        report.count += result.succeeded
        if (result.directory) report.directory = result.directory
        for (const failure of result.failures) {
          const target = group.find(i => token(i) === token(failure))
          failures.add(token(failure))
          report.errors.push(tabs[failure.category] + " · " + (target?.display ?? target?.name ?? failure.key) + " · " + failure.error)
        }
        if (op === "trash" || op === "purge") {
          for (const i of group) {
            if (i.category === "job" && !failures.has(token(i))) removedJobs.push(i.key)
          }
        }
      }
    } catch (e) {
      report.unknown = targets.length - report.count - failures.size
      throw e
    } finally {
      batchProgress.value = ""
      clearBatch()
      try {
        if (op !== "export") {
          emit("refresh", removedJobs)
          await refresh()
        }
        checked.value = new Set(rows.value.map(token).filter(t => failures.has(t)))
      } finally {
        outcome.value = report
      }
    }
  })
}
function back() {
  builder.value = undefined
  item.value = detail.value = undefined
  confirm.value = editing.value = false
  error.value = ""
}
function dataTab() {
  return intersection(props.variant) ? "model" : "dataset"
}
const visibleTabs = computed(() => {
  const keys = Object.keys(tabs) as Category[]
  return intersection(props.variant) ? keys.filter(t => (props.variant === "go" || t !== "dataset") && t !== "validation") : keys
})
watch(() => props.datasetsFirst, data => {
  if (!data || tab.value === "job") choose(data ? dataTab() : "job")
})
function choose(t: Category) {
  source.value = ""
  back()
  clearBatch()
  filter.value = ""
  resetModels()
  tab.value = t
  emit("section", t === "job" ? "history" : "data")
}
async function run(f: () => Promise<void>) {
  if (busy.value) return
  error.value = ""
  busy.value = true
  try {
    await f()
  } catch (e) {
    error.value = String(e)
  } finally {
    busy.value = false
  }
}
const params = () => ({ variant: props.variant, key: item.value?.key, category: item.value?.category })
const roundTable = ref<HTMLElement>()
function showRounds(page: number) {
  run(async () => {
    const current = detail.value
    if (!current) return
    const result = await props.rpc<RoundPage>("training.rounds", {
      ...params(), page, through: current.through,
    })
    Object.assign(current, result)
    roundTable.value?.scrollTo(0, 0)
  })
}
async function refresh() {
  items.value = await props.rpc<Item[]>("training.inventory", { variant: props.variant })
  clearBatch()
  page.value = Math.max(0, Math.min(page.value, Math.ceil(rows.value.length / 12) - 1))
}
function open(i: Item, deleting = false) {
  run(async () => {
    batchOp.value = undefined
    const result = await props.rpc<Info>("training.detail", {
      variant: props.variant,
      key: i.key,
      category: i.category,
    })
    item.value = i
    detail.value = result
    confirm.value = deleting
    note.value = i.note
    name.value = i.alias ?? i.name
    index.value = 1
  })
}
function manage(op: string) {
  run(async () => {
    await props.rpc("training.manage", {
      ...params(),
      op,
      name: name.value,
      note: note.value,
      confirm: confirm.value,
      release: op === "trash" && item.value?.selected === true,
    })
    emit("refresh", item.value?.category === "job" && (op === "trash" || op === "purge") ? [item.value.key] : [])
    back()
    await refresh()
  })
}
function preview() {
  run(async () => {
    emit("preview", await props.rpc<object>("training.preview", { ...params(), index: index.value }))
  })
}
function size(n: number) {
  return n >= 1048576 ? (n / 1048576).toFixed(1) + " MiB" : Math.ceil(n / 1024) + " KiB"
}
onMounted(() => run(async () => {
  await refresh()
  if (props.openPlay) build("play")
}))
</script>

<template>
  <div class="manager">
    <div class="row">
      <button id="return-training" :disabled="busy" @click="emit('back')"><ChevronLeft />训练与模型</button>
      <select
        id="history-variant"
        :value="variant"
        :disabled="busy || upload != null"
        aria-label="记录棋种"
        @change="emit('variant', ($event.target as HTMLSelectElement).value as Variant)"
      >
        <option v-for="(name, key) in variants" :value="key" :key="key">{{ name }}</option>
      </select>
      <button v-if="tab !== 'storage'" id="manage-refresh" @click="run(refresh)" :disabled="busy || !!item"><RefreshCw />刷新</button>
    </div>
    <div class="tools8">
      <button
        v-for="id in visibleTabs"
        :key="id"
        :id="'manage-' + id"
        :disabled="busy"
        :class="{ on: tab === id }"
        @click="choose(id)"
      >
        {{ tabs[id] }}<template v-if="id !== 'storage' && id !== 'validation'"> ·
          {{ items.filter((i) => (id === "trash" ? i.trash : !i.trash && i.category === id)).length }}
        </template>
      </button>
    </div>
    <small v-if="error" class="error">{{ error }}</small>
    <small v-if="tab === 'dataset' && uploadError" class="error">{{ uploadError }}</small>
    <DatasetValidation v-if="tab === 'validation'" :datasets="datasets" :variant="variant"
      :rpc="rpc" :source="source" :gpu-available="gpuAvailable" :models="items.filter(i => i.category === 'model' && !i.trash)" />
    <StorageCleanup v-else-if="tab === 'storage'" :variant="variant" :rpc="rpc"
      :locked="modelBusy || busy" @cleaned="emit('refresh', $event); run(refresh)" />
    <DatasetBuilder v-else-if="builder" :playing="builder === 'play'" :source="source"
      :models="items.filter(i => i.category === 'model' && !i.trash)" :datasets="datasets"
      :locked="locked || busy" @back="back" @start="(kind, options) => emit('startData', kind, options)" />
    <template v-else-if="!item">
      <ModelFilters v-if="tab === 'model'" prefix="catalog" :counts="modelCounts" :disabled="busy"
        v-model:category="modelCategory" v-model:source="modelSource" />
      <div class="line">
        <input
          type="search"
          aria-label="搜索记录"
          :placeholder="tab === 'model' ? '搜索名称、编号、算法或备注' : '搜索名称、备注、编号或任务类型'"
          :disabled="busy"
          v-model="query"
        />
        <button v-if="tab === 'model'" id="manage-import-model" :disabled="busy || modelBusy"
          @click="emit('importModel')"><Upload />导入模型</button>
        <template v-if="tab === 'dataset' && !intersection(variant)">
          <button id="data-import" :disabled="locked || busy" @click="emit('use','import','')"><Upload/>导入数据</button>
          <button id="data-validation" :disabled="busy || !datasets.length" @click="validateDataset()">算法验证</button>
          <button id="data-play" :disabled="locked || busy" @click="build('play')">NNUE 自博弈</button>
          <button id="data-label" class="on" :disabled="locked || busy || !datasets.length"
            @click="build('label')">生成教师评分</button>
        </template>
        <select v-if="tab === 'job'" v-model="filter" aria-label="任务状态" :disabled="busy">
          <option value="">全部状态</option>
          <option v-for="(text, k) in states" :key="k" :value="k">{{ text }}</option>
        </select>
      </div>
      <small v-if="tab === 'dataset' && modelOnly">请在训练页安装训练组件后生成数据。</small>
      <div v-if="tab === 'dataset' && dataJob" id="data-job" :data-state="dataJob.state" class="info8">
        <div class="row">
          <strong>{{ kinds[dataJob.kind] }} · {{ dataJob.phase === 'pack' && dataJob.state === 'running' ? '整理局面' : states[dataJob.state] }}</strong>
          <button v-if="['running','queued'].includes(dataJob.state)" :disabled="stopping" @click="emit('stop')">{{ stopping ? '正在停止' : '停止' }}</button>
          <button v-else-if="['failed','cancelled'].includes(dataJob.state)" :disabled="locked" @click="emit('resume', dataJob.uid)">恢复任务</button>
          <button v-else-if="datasets.some(d => d.key === dataJob?.uid)" id="data-train" :disabled="locked" @click="emit('use', 'nnue', dataJob.uid)">训练 NNUE</button>
        </div>
        <template v-if="dataJob.state === 'running' && dataJob.target">
          <progress :max="dataJob.target" :value="(dataJob.phase === 'generate' ? dataJob.games : dataJob.processed) ?? 0" />
          <small>{{ (dataJob.phase === 'generate' ? dataJob.games : dataJob.processed) ?? 0 }} / {{ dataJob.target }} 局 · 复用 {{ dataJob.cached ?? 0 }} 局</small>
        </template>
        <small v-if="dataJob.state === 'done'">{{ dataJob.dataset_name }} · {{ dataJob.games }} 局 · {{ dataJob.rows?.toLocaleString() }} 个局面
          <template v-if="dataJob.kind === 'nnue_play'"> · 截断 {{ dataJob.truncated }} 局 · 去重 {{ dataJob.duplicates }} 局</template>
        </small>
        <small v-if="dataJob.error" class="error">{{ dataJob.error }}</small>
      </div>
      <small v-if="upload != null">正在导入模型 {{ upload }}%</small>
      <small v-else-if="tab === 'model' && uploadError" class="error">{{ uploadError }}</small>
      <small v-if="tab === 'trash'">移入回收站的文件仍占磁盘空间。永久删除前请核对内容。</small>
      <div v-if="!rows.length && !busy && tab === 'model' && (query || modelCategory !== 'all' || modelSource !== 'all')" class="row">
        <small>没有符合条件的模型</small>
        <button @click="resetModels">清除筛选</button>
      </div>
      <div class="no-data" v-else-if="!busy && !rows.length && !query && !filter && (tab === 'dataset' || tab === 'model')">
        <strong>{{ tab === "dataset" ? "还没有数据集" : "还没有模型" }}</strong>
        <small>{{ tab === "dataset" ? (variant === "go" ? "请先按项目说明准备围棋预训练棋谱。" : "导入已有棋谱，或用 NNUE 自博弈生成数据。") : "可导入已有模型，也可在「训练与模型」中训练新版本。" }}</small>
      </div>
      <small v-else-if="!rows.length">{{
        busy ? "正在加载…" : "当前棋种没有匹配记录，可切换棋种或清除筛选。"
      }}</small>
      <small v-else-if="tab === 'job'">点击记录查看每轮结果、复用参数、恢复任务或移入回收站。</small>
      <small v-else-if="tab === 'model'">删除的模型先移入回收站，可在回收站恢复或永久删除。</small>
      <div v-if="rows.length" class="batch-bar">
        <div v-if="batchProgress" role="status">{{ batchProgress }}</div>
        <div v-else-if="batchOp" id="batch-prompt">
          <strong>{{ batchLabels[batchOp] }} · 已选 {{ chosen.length }} 项</strong>
          <template v-if="batchOp === 'note'">
            <textarea id="batch-text" v-model="batchNote" rows="2" maxlength="500"
              aria-label="追加备注" placeholder="保留原备注，另起一行追加。合计不超过 500 字。" />
          </template>
          <small v-else-if="batchOp === 'purge'" class="error">将永久删除所选文件，此操作无法撤销。训练记录包含各轮棋谱、检查点和报告。</small>
          <small v-else>文件仍会保留，可从回收站恢复。共享示例、已选用模型和未完成任务依赖的项目会跳过。</small>
          <details>
            <summary>核对所选项目</summary>
            <div class="batch-list"><small v-for="i in chosen" :key="token(i)">{{ tabs[i.category] }} · {{ i.display || i.name }} · {{ i.key }}</small></div>
          </details>
          <div class="line">
            <button id="batch-cancel" @click="batchOp = undefined">取消</button>
            <button id="batch-confirm" :class="batchOp === 'note' ? 'on' : 'error'"
              :disabled="busy || (batchOp === 'note' ? !batchNote.trim() : deleteLocked)"
              @click="applyBatch(batchOp)">确认{{ batchLabels[batchOp] }}</button>
          </div>
        </div>
        <div v-else class="line">
          <label><input type="checkbox" id="batch-page" :checked="pageCount === pageRows.length"
            :indeterminate="pageCount > 0 && pageCount < pageRows.length" :disabled="busy" @change="togglePage" />本页全选</label>
          <button v-if="rows.length > 12 && chosen.length !== rows.length" id="batch-all"
            :disabled="busy" @click="checked = new Set(rows.map(token))">全选匹配的 {{ rows.length }} 项</button>
          <template v-if="chosen.length">
            <strong id="batch-count">已选 {{ chosen.length }} 项</strong>
            <button :disabled="busy" @click="clearBatch">清空选择</button>
            <button v-if="tab === 'model'" id="batch-export" :disabled="busy" @click="startBatch('export')"><Download />批量导出</button>
            <button v-if="tab === 'trash'" id="batch-restore" :disabled="busy" @click="startBatch('restore')"><RotateCcw />批量恢复</button>
            <button v-else id="batch-note" :disabled="busy" @click="startBatch('note')"><Pencil />追加备注</button>
            <button v-if="tab === 'trash'" id="batch-purge" class="error" :disabled="busy || deleteLocked" @click="startBatch('purge')"><Trash2 />永久删除</button>
            <button v-else id="batch-trash" class="error" :disabled="busy || deleteLocked" @click="startBatch('trash')"><Trash2 />移入回收站</button>
            <small v-if="deleteLocked">当前无法清理，请先结束训练、导入或安装任务。</small>
          </template>
          <small v-else>勾选记录可批量操作</small>
        </div>
      </div>
      <div v-if="outcome" id="batch-result" class="info8" role="status">
        <strong>{{ batchLabels[outcome.op] }} · 成功 {{ outcome.count }} 项 · 未处理 {{ outcome.errors.length }} 项</strong>
        <small v-if="outcome.unknown" class="error">批量操作中断，另有 {{ outcome.unknown }} 项结果未确认，请刷新核对。</small>
        <div v-if="outcome.errors.length" class="batch-list">
          <small v-for="(message, n) in outcome.errors" :key="n" class="error">{{ message }}</small>
        </div>
        <div v-if="outcome.directory" class="line">
          <small>{{ outcome.directory }}</small>
          <button :disabled="busy" @click="run(async () => { await rpc('training.open_exports', { variant }) })">打开文件夹</button>
        </div>
      </div>
      <div
        class="entry-row"
        v-for="i in pageRows"
        :key="token(i)"
        :class="{ marked: checked.has(token(i)) }"
      >
        <input type="checkbox" class="batch-check" v-model="checked" :value="token(i)"
          :disabled="busy || !!batchOp" :aria-label="'选择' + tabs[i.category] + ' ' + (i.display || i.name)" />
        <button class="entry" :disabled="busy" @click="open(i)">
          <span>
            <b>{{ i.display || i.name }}</b>
            <small>{{ desc(i) }}</small>
            <small v-if="i.note">{{ i.note }}</small>
          </span>
          <small>{{ new Date(i.created * 1000).toLocaleString() }}</small>
          <b class="manage-link">详情与管理</b><ChevronRight />
        </button>
        <button v-if="tab === 'model'" class="delete-model error" :disabled="busy"
          :aria-label="'删除模型 ' + (i.display || i.name)" @click="open(i, true)">
          <Trash2 />删除
        </button>
      </div>
      <div class="row" v-if="rows.length > 12">
        <button :disabled="!page" @click="page--">上一页</button>{{ page + 1 }} /
        {{ Math.ceil(rows.length / 12)
        }}<button id="manage-next" :disabled="(page + 1) * 12 >= rows.length" @click="page++">下一页</button>
      </div>
    </template>
    <template v-else-if="detail">
      <div class="row">
        <button id="manage-back" @click="back" :disabled="busy"><ChevronLeft />列表</button
        ><small>{{ size(detail.bytes) }} · {{ item.key }}</small>
      </div>
      <div class="info8">
        <strong>{{ item.display || item.name }}</strong>
        <small>{{ desc(item) }} · {{ new Date(item.created * 1000).toLocaleString() }}</small>
        <small v-if="item.note">{{ item.note }}</small>
        <p v-if="detail.data.error" class="error">{{ detail.data.error }}</p>
        <small v-if="item.category === 'job'"
          >{{ detail.data.dataset_name }}　用时 {{ detail.data.elapsed ?? 0 }} 秒
          <template v-if="detail.data.valid_rate != null">
            · 有效价值标签 {{ (detail.data.valid_rate * 100).toFixed(1) }}%</template
          ></small
        >
        <small v-if="item.shard">
          {{ detail.data.teacher ? '教师模型 ' + detail.data.teacher : '仅胜负和' }}
          <template v-if="detail.data.train_rows"> · 训练 {{ detail.data.train_rows }} · 验证 {{ detail.data.valid_rows }}</template>
        </small>
        <small v-else-if="item.category === 'dataset'"
          >有结果的样本 {{ detail.data.known }} · 重复 {{ detail.data.duplicates }} 局 · 跳过
          {{ detail.data.invalid }} 局</small
        >
      </div>
      <div v-if="editing" class="info8">
        <input id="manage-name" maxlength="100" v-model="name" aria-label="名称"
          :placeholder="item.category === 'model' ? '自定义名称，留空使用自动名称' : '名称'" />
        <small v-if="item.category === 'model'">自定义名称会显示在所有模型选择框中。清空名称和备注后，该版本将失去这两项自动清理保护。</small>
        <textarea
          v-model="note"
          maxlength="500"
          placeholder="备注"
          rows="2"
        />
        <div class="line">
          <button @click="editing = false">取消</button
          ><button id="manage-save" class="on" :disabled="(item.category !== 'model' && !name.trim()) || busy" @click="manage('edit')">
            保存修改
          </button>
        </div>
      </div>
      <div v-else-if="confirm && !item.trash" class="info8" id="model-trash-confirm">
        <strong>将「{{ item.display || item.name }}」移入回收站？</strong>
        <small v-if="detail.blocked" class="error">{{ detail.blocked }}</small>
        <small v-else-if="itemLocked">当前面板忙碌，请稍后再试。</small>
        <template v-else>
          <small v-if="item.selected">将同时取消选用此模型。当前对局不受影响，新开一局生效。</small>
          <small>模型文件仍会保留。恢复后需要重新选用。</small>
        </template>
        <div class="line">
          <button id="cancel-model-trash" :disabled="busy" @click="confirm = false">取消</button>
          <button id="confirm-model-trash" class="error" :disabled="busy || itemLocked || !!detail.blocked"
            @click="manage('trash')"><Trash2 />确认移入回收站</button>
        </div>
      </div>
      <div v-else-if="confirm" class="info8">
        <p class="error">永久删除「{{ item.display || item.name }}」及其文件？此操作无法撤销。</p>
        <small v-if="item.category === 'job'"
          >将一并删除各轮自博弈棋谱、检查点和评测报告。独立数据集和导出的模型会保留。</small
        >
        <div class="line">
          <button @click="confirm = false">取消</button
          ><button class="error" :disabled="busy || itemLocked" @click="manage('purge')">
            确认永久删除
          </button>
        </div>
      </div>
      <div v-else-if="item.trash" class="line">
        <button class="restore-item" @click="manage('restore')" :disabled="busy">
          <RotateCcw />恢复
        </button>
        <button class="error" :disabled="busy || itemLocked" @click="confirm = true">永久删除</button>
      </div>
      <div v-else class="line">
        <button id="manage-edit" :disabled="busy" @click="editing = true"><Pencil />名称与备注</button>
        <button
          v-if="!item.shared"
          id="manage-trash-item"
          :disabled="busy || (locked && item.category !== 'model')"
          @click="item.category === 'model' ? confirm = true : manage('trash')"
        >
          <Trash2 />{{ item.category === 'model' ? '删除模型' : '移入回收站' }}
        </button>
        <button
          class="on"
          v-if="item.state === 'failed' || item.state === 'cancelled'"
          :disabled="locked"
          @click="emit('resume', item.key)"
        >
          恢复任务
        </button>
        <button
          v-if="detail.options && !['import','nnue_play','label'].includes(item.kind!)"
          :disabled="locked"
          @click="emit('reuse', item.kind!, detail.options)"
        >
          复用参数
        </button>
        <button v-if="item.category === 'dataset' && !intersection(variant)" id="detail-validation"
          @click="validateDataset(item.key)">用此数据集验证算法</button>
        <button v-if="item.category === 'dataset' && !intersection(variant)" id="detail-label"
          :disabled="locked" @click="build('label', item.key)">生成教师评分</button>
        <button
          v-if="item.category === 'dataset' && !intersection(variant)"
          :disabled="locked"
          @click="emit('use', 'nnue', item.key)"
        >
          训练 NNUE
        </button>
        <button
          v-if="item.category === 'dataset' && !item.shard"
          :disabled="locked"
          @click="emit('use', 'policy', item.key)"
        >
          {{ variant === 'go' ? '棋谱预训练' : '训练策略' }}
        </button>
        <button
          v-if="item.category === 'model'" id="manage-model-selection"
          :disabled="busy || upload != null"
          @click="emit('use', item.selected ? 'unselect' : 'select', item.key)"
        >
          {{ item.selected ? '取消选用' : '选用模型' }}
        </button>
        <button v-if="item.category === 'model'" id="manage-test-model" :disabled="busy"
          @click="emit('test', { variant, key: item.key })">对局测试</button>
        <ModelExport v-if="item.category === 'model'" :key="item.key"
          :variant="variant" :model-key="item.key" :rpc="rpc" :can-export-moves="!modelOnly && item.can_export_moves" />
      </div>
      <div class="line" v-if="item.category === 'dataset' && !item.trash">
        第<input class="index" type="number" v-model.number="index" min="1" :max="item.games" />局
        <button id="open-sample" :disabled="busy" @click="preview">打开复盘</button
        ><small>会替换当前棋盘，请先保存。</small>
      </div>
      <div v-if="detail.round_page && detail.round_pages && detail.round_pages > 1" class="line round-pages">
        <small>共 {{ detail.round_count }} 轮 · 最新在前</small>
        <button id="round-prev" :disabled="busy || detail.round_page === 1" @click="showRounds(detail.round_page - 1)">
          <ChevronLeft />上一页
        </button>
        <select id="round-page" aria-label="轮次页码" :disabled="busy" :value="detail.round_page"
          @change="showRounds(Number(($event.target as HTMLSelectElement).value))">
          <option v-for="n in detail.round_pages" :key="n" :value="n">第 {{ n }} / {{ detail.round_pages }} 页</option>
        </select>
        <button id="round-next" :disabled="busy || detail.round_page === detail.round_pages" @click="showRounds(detail.round_page + 1)">
          下一页<ChevronRight />
        </button>
      </div>
      <div v-if="detail.rounds?.length" ref="roundTable" class="wrap8">
        <table>
          <thead>
            <tr>
              <th>轮次</th>
              <th>样本 / 回放</th>
              <th>更新</th>
              <th>损失 / 验证</th>
              <th>胜和负</th>
              <th>检查点</th>
              <th v-if="item.kind === 'rounds' || item.kind === 'trajectory'">候选模型</th>
              <th></th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="r in detail.rounds" :key="r.round">
              <td>{{ r.round }}</td>
              <td>{{ r.rows ?? r.train_rows ?? "—" }} / {{ r.replay_rows ?? "—" }}</td>
              <td>{{ r.warming_up ? "预热" : (r.steps ?? "—") }}</td>
              <td>{{ r.loss?.toFixed(4) ?? "—" }} / {{ r.valid_loss?.toFixed(4) ?? "—" }}</td>
              <td>
                <template v-if="r.arena">
                  {{ [r.arena.wins, r.arena.draws, r.arena.losses].join("/") }}
                  <small v-if="r.arena.truncated">截断 {{ r.arena.truncated }}</small>
                </template>
                <template v-else>{{ r.eval_skipped ? "跳过评测" : "—" }}</template>
              </td>
              <td>{{ r.checkpoints }}
                <button v-if="r.checkpoints && !item.trash && !modelOnly" class="test-round-checkpoint"
                  @click="emit('test', {variant, job: item.key, round: r.round})">测试</button>
              </td>
              <td v-if="item.kind === 'rounds' || item.kind === 'trajectory'">
                <button v-if="r.candidate && !r.model_pruned && !item.trash" class="test-candidate"
                  @click="emit('test', {variant, key: r.candidate})">对局测试</button>
                <template v-else>{{ r.model_pruned ? "已清理" : r.candidate ? "已生成" : "—" }}</template>
              </td>
              <td>
                <button
                  v-if="r.replay && !item.trash"
                  :disabled="locked"
                  @click="emit('use', 'replay', item.key + '-' + r.round)"
                >
                  用此轮训练
                </button>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
      <details>
        <summary>{{ detail.round_pages && detail.round_pages > 1 ? "查看任务参数与本页轮次指标" : "查看完整参数与指标" }}</summary>
        <pre>{{ JSON.stringify(detail, null, 2) }}</pre>
      </details>
    </template>
  </div>
</template>
<style scoped>
.no-data { display: grid; justify-items: center; gap: 6px; padding: 44px 12px; text-align: center; }
.manager .tools8 + .line > input[type=search] { min-width: 190px; }

.manager,
.info8 {
  display: grid;
  min-width: 0;
  gap: 12px;
  overflow-wrap: anywhere;
}
.tools8,
.line,
.entry-row,
.entry {
  display: flex;
  gap: 8px;
  align-items: center;
}
.line {
  flex-wrap: wrap;
}
.batch-bar {
  position: sticky;
  top: 0;
  z-index: 1;
  background: #f1f6f3;
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 10px;
  font-size: 13px;
}
.batch-bar label { display: inline-flex; align-items: center; cursor: pointer; }
.manager input[type="checkbox"] { width: 16px; height: 16px; flex: none; margin: 0 3px; accent-color: var(--green); }
.batch-bar button { padding: 6px 9px; }
.marked .entry { box-shadow: inset 0 0 0 1px var(--green); background: #f1f6f3; }
#batch-prompt { display: grid; gap: 8px; }
.batch-list { max-height: 136px; overflow: auto; }
#batch-result strong { font-size: 13px; }
.manager button {
  font-size: 13px;
  padding: 8px 11px;
  white-space: nowrap;
}
.tools8 button,
.entry span,
.line input {
  flex: 1;
  min-width: 0;
}
.manager select {
  width: 132px;
}
.manager .index {
  max-width: 95px;
}
.manager .on,
.manager .on:hover {
  background: var(--green);
  color: white;
}
.manager .entry {
  flex: 1;
  min-width: 0;
  overflow-wrap: anywhere;
  text-align: left;
  width: 100%;
  padding: 12px 14px;
  white-space: normal;
}
.manager small {
  display: block;
  color: #59726b;
  font-size: 12px;
  line-height: 1.6;
}
.entry .manage-link {
  font-size: 12px;
  color: var(--green);
  white-space: nowrap;
  margin: 0;
}
.entry b {
  display: block;
  margin-bottom: 4px;
}
.manager .error {
  color: #ac3f30;
}
.info8 {
  border-radius: 10px;
  background: #f1f6f3;
  padding: 14px;
}
.info8 progress { width: 100%; accent-color: var(--green) }
.round-pages small { margin-right: auto; }
.wrap8 {
  max-height: 310px;
  overflow: auto;
}
table {
  width: 100%;
  font-size: 12px;
  border-collapse: collapse;
  text-align: left;
}
th,
td {
  padding: 8px 5px;
  border-bottom: 1px solid var(--border);
}
summary {
  cursor: pointer;
  color: var(--green);
}
pre {
  max-height: 290px;
  overflow: auto;
  background: #f5f6f5;
  white-space: pre-wrap;
  padding: 10px;
  font-size: 12px;
}
</style>
