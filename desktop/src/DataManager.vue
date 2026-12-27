<script setup lang="ts">
import { computed, ref, onMounted, watch } from "vue"
import { ChevronLeft, RefreshCw, Trash2, RotateCcw, Pencil, ChevronRight } from "lucide-vue-next"
import type { Variant } from "./model"

const tabs = { job: "训练记录", dataset: "数据集", model: "模型", trash: "回收站" }
type Category = keyof typeof tabs
type Item = {
  category: Category
  key: string
  name: string
  note: string
  created: number
  trash: boolean
  kind?: string
  state?: string
  selected?: boolean
  previous?: boolean
  shared?: boolean
  shard?: boolean
  loss?: number
  round?: number
  rounds?: number
  games?: number
  rows?: number
}
type Round = {
  round: number
  checkpoints: number
  replay: boolean
  rows?: number
  train_rows?: number
  replay_rows?: number
  loss?: number
  steps?: number
  valid_loss?: number
  warming_up?: boolean
  arena?: { wins: number; draws: number; losses: number; truncated: number }
}
type Info = {
  bytes: number
  data: {
    error?: string
    elapsed?: number
    dataset_name?: string
    valid_rate?: number
    model_id?: string
    known?: number
    duplicates?: number
    invalid?: number
    id?: string
  }
  rounds?: Round[]
  options?: Record<string, unknown>
}
const props = defineProps<{
  variant: Variant
  locked: boolean
  rpc: <T>(action: string, p: object) => Promise<T>
}>()
const emit = defineEmits<{
  variant: [Variant]
  back: []
  refresh: []
  preview: [object]
  resume: [string]
  use: [string, string]
  reuse: [string, Record<string, unknown>]
}>()
const items = ref<Item[]>([]),
  tab = ref<Category>("job"),
  item = ref<Item>(),
  detail = ref<Info>()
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
  generate: "生成棋谱",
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
    i.state && states[i.state],
    i.shared && "共享",
    i.selected && "已选用",
    i.previous && !i.selected && "可回滚",
    i.round && "第 " + i.round + " / " + i.rounds + " 轮",
    i.games && i.games + " 局",
    i.rows && i.rows.toLocaleString() + " 个样本",
    i.loss != null && "损失 " + i.loss.toFixed(4),
  ]
    .filter(Boolean)
    .join(" · ")
}
const rows = computed(() =>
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
watch([query, tab, filter], () => (page.value = 0))
function back() {
  item.value = detail.value = undefined
  confirm.value = editing.value = false
  error.value = ""
}
function choose(t: Category) {
  back()
  filter.value = query.value = ""
  tab.value = t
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
async function refresh() {
  items.value = await props.rpc<Item[]>("training.inventory", { variant: props.variant })
  page.value = Math.max(0, Math.min(page.value, Math.ceil(rows.value.length / 12) - 1))
}
function open(i: Item) {
  run(async () => {
    const result = await props.rpc<Info>("training.detail", {
      variant: props.variant,
      key: i.key,
      category: i.category,
    })
    item.value = i
    detail.value = result
    note.value = i.note
    name.value = i.name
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
    })
    emit("refresh")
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
onMounted(() => run(refresh))
</script>

<template>
  <div class="manager">
    <div class="row">
      <button id="return-training" @click="emit('back')"><ChevronLeft />返回训练</button>
      <select
        id="history-variant"
        :value="variant"
        :disabled="busy"
        aria-label="记录棋种"
        @change="emit('variant', ($event.target as HTMLSelectElement).value as Variant)"
      >
        <option value="xiangqi">中国象棋</option>
        <option value="chess">国际象棋</option>
      </select>
      <button @click="run(refresh)" :disabled="busy || !!item"><RefreshCw />刷新</button>
    </div>
    <div class="tools8">
      <button
        v-for="(name, id) in tabs"
        :key="id"
        :id="'manage-' + id"
        :disabled="busy"
        :class="{ on: tab === id }"
        @click="choose(id)"
      >
        {{ name }} ·
        {{ items.filter((i) => (id === "trash" ? i.trash : !i.trash && i.category === id)).length }}
      </button>
    </div>
    <small v-if="error" class="error">{{ error }}</small>
    <template v-if="!item">
      <div class="line">
        <input
          type="search"
          aria-label="搜索记录"
          placeholder="搜索名称、备注、编号或任务类型"
          v-model="query"
        />
        <select v-if="tab === 'job'" v-model="filter" aria-label="任务状态">
          <option value="">全部状态</option>
          <option v-for="(text, k) in states" :key="k" :value="k">{{ text }}</option>
        </select>
      </div>
      <small v-if="tab === 'trash'">移入回收站的文件仍占磁盘空间。永久删除前请核对内容。</small>
      <small v-if="!rows.length">{{
        busy ? "正在加载…" : "当前棋种没有匹配记录，可切换棋种或清除筛选。"
      }}</small>
      <small v-else-if="tab === 'job'">点击记录查看每轮结果、复用参数、恢复任务或移入回收站。</small>
      <button
        class="entry"
        v-for="i in rows.slice(page * 12, page * 12 + 12)"
        :key="i.category + i.key"
        :disabled="busy"
        @click="open(i)"
      >
        <span
          ><b>{{ i.name }}</b
          ><small>{{ desc(i) }}</small
          ><small v-if="i.note">{{ i.note }}</small></span
        >
        <small>{{ new Date(i.created * 1000).toLocaleString() }}</small
        ><b class="manage-link">详情与管理</b><ChevronRight />
      </button>
      <div class="row" v-if="rows.length > 12">
        <button :disabled="!page" @click="page--">上一页</button>{{ page + 1 }} /
        {{ Math.ceil(rows.length / 12)
        }}<button :disabled="(page + 1) * 12 >= rows.length" @click="page++">下一页</button>
      </div>
    </template>
    <template v-else-if="detail">
      <div class="row">
        <button id="manage-back" @click="back" :disabled="busy"><ChevronLeft />列表</button
        ><small>{{ size(detail.bytes) }} · {{ item.key }}</small>
      </div>
      <div class="info8">
        <strong>{{ item.name }}</strong>
        <small>{{ desc(item) }} · {{ new Date(item.created * 1000).toLocaleString() }}</small>
        <small v-if="item.note">{{ item.note }}</small>
        <p v-if="detail.data.error" class="error">{{ detail.data.error }}</p>
        <small v-if="item.category === 'job'"
          >{{ detail.data.dataset_name }}　用时 {{ detail.data.elapsed ?? 0 }} 秒
          <template v-if="detail.data.valid_rate != null">
            · 有效价值标签 {{ (detail.data.valid_rate * 100).toFixed(1) }}%</template
          ></small
        >
        <small v-if="item.category === 'dataset'"
          >有结果的样本 {{ detail.data.known }} · 重复 {{ detail.data.duplicates }} 局 · 跳过
          {{ detail.data.invalid }} 局</small
        >
      </div>
      <div v-if="editing" class="info8">
        <input id="manage-name" maxlength="100" v-model="name" aria-label="名称" /><textarea
          v-model="note"
          maxlength="500"
          placeholder="备注"
          rows="2"
        />
        <div class="line">
          <button @click="editing = false">取消</button
          ><button id="manage-save" class="on" :disabled="!name.trim() || busy" @click="manage('edit')">
            保存修改
          </button>
        </div>
      </div>
      <div v-else-if="confirm" class="info8">
        <p class="error">永久删除「{{ item.name }}」及其文件？此操作无法撤销。</p>
        <small v-if="item.category === 'job'"
          >将一并删除各轮自博弈棋谱、检查点和评测报告。独立数据集和导出的模型会保留。</small
        >
        <div class="line">
          <button @click="confirm = false">取消</button
          ><button class="error" :disabled="busy || locked" @click="manage('purge')">
            确认永久删除
          </button>
        </div>
      </div>
      <div v-else-if="item.trash" class="line">
        <button class="restore-item" @click="manage('restore')" :disabled="busy">
          <RotateCcw />恢复
        </button>
        <button class="error" :disabled="busy || locked" @click="confirm = true">永久删除</button>
      </div>
      <div v-else class="line">
        <button id="manage-edit" :disabled="busy" @click="editing = true"><Pencil />名称与备注</button>
        <button
          v-if="!item.shared && !item.selected && !item.previous"
          id="manage-trash-item"
          :disabled="locked || busy"
          @click="manage('trash')"
        >
          <Trash2 />移入回收站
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
          v-if="detail.options && item.kind !== 'import'"
          :disabled="locked"
          @click="emit('reuse', item.kind!, detail.options)"
        >
          复用参数
        </button>
        <button
          v-if="item.category === 'dataset'"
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
          训练策略
        </button>
        <button
          v-if="item.category === 'model' && !item.selected"
          :disabled="locked"
          @click="emit('use', 'select', item.key)"
        >
          选用模型
        </button>
      </div>
      <div class="line" v-if="item.category === 'dataset' && !item.shard && !item.trash">
        第<input class="index" type="number" v-model.number="index" min="1" :max="item.games" />局
        <button id="open-sample" :disabled="busy" @click="preview">打开复盘</button
        ><small>会替换当前棋盘，请先保存。</small>
      </div>
      <div v-if="detail.rounds?.length" class="wrap8">
        <table>
          <thead>
            <tr>
              <th>轮次</th>
              <th>样本 / 回放</th>
              <th>更新</th>
              <th>损失 / 验证</th>
              <th>胜和负</th>
              <th>检查点</th>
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
                {{ r.arena ? [r.arena.wins, r.arena.draws, r.arena.losses].join("/") : "—"
                }}<small v-if="r.arena?.truncated">截断 {{ r.arena.truncated }}</small>
              </td>
              <td>{{ r.checkpoints }}</td>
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
        <summary>查看完整参数与指标</summary>
        <pre>{{ JSON.stringify(detail, null, 2) }}</pre>
      </details>
    </template>
  </div>
</template>
<style scoped>
.manager,
.info8 {
  display: grid;
  min-width: 0;
  gap: 12px;
  overflow-wrap: anywhere;
}
.tools8,
.line,
.entry {
  display: flex;
  gap: 8px;
  align-items: center;
}
.line {
  flex-wrap: wrap;
}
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
