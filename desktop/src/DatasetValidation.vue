<script setup lang="ts">
import ModelSelect from "./ModelSelect.vue"
import { computed, onMounted, onUnmounted, ref, watch } from "vue"
import { Play, Square, Trash2 } from "lucide-vue-next"
import type { Variant } from "./model"
import { rcasDefaults, rcasFields, helpText, minimax, dualModes, routes, type Route } from "./routes"

type Entry = { key: string; name: string; shard?: boolean; selected?: boolean; kind?: string; teacher_depth?: number }
type Algorithm = Route | "ab" | "direct"
type Row = {
  rcas?: { deep: number; changed: number; incomplete: number }
  rcas_guidance?: number; rcas_depth?: number; rcas_gap?: number; rcas_margin?: number; rcas_nodes?: number
  algorithm: Algorithm; model: string | null; name: string; budget: number; model_id: string
  positions: number; hits: number; moves: number; known: number; labeled: number; incomplete: number
  agreement: number | null; result_rmse: number | null; teacher_mae: number | null
  mean_ms: number | null; mean_requests: number | null; dual_mode?: string
}
type Report = {
  id: string
  state: string; phase: string; error?: string; created: number; completed: number; target: number
  available: number; games: number; sample_id: string; excluded: number; teacher_depth: number
  teacher?: string; results: Row[]; elapsed?: number
  config: { name: string; dataset: string; scope: string; seed: number; time_ms: number; threads: number; inference_gpu: number }
}
const props = defineProps<{
  gpuAvailable: boolean; datasets: Entry[]; models: Entry[]; variant: Variant; source: string
  rpc: <T>(action: string, p: object) => Promise<T>
}>()
const algorithms = [...Object.keys(routes), "ab", "direct"] as Algorithm[]
const label = (k: Algorithm) => k === "direct" ? "策略直出" : k === "ab" ? "Alpha-Beta" : routes[k].short
const unit = (k: Algorithm) => k === "direct" ? "次预测" : k === "ab" ? "层" : minimax(k) ? "扩展" : "模拟"
const rcas = ref({ ...rcasDefaults })
const players = ref(algorithms.map(algorithm => ({
  algorithm, on: algorithm in routes, budget: algorithm === "direct" ? 1 : algorithm === "ab" ? 3 : routes[algorithm].budget,
  model: algorithm === "ab" ? "" : "shared",
})))
const enabled = computed(() => players.value.filter(p => p.on))
const dataset = ref(props.source || props.datasets.find(d => d.teacher_depth)?.key || props.datasets[0]?.key || "")
const current = computed(() => props.datasets.find(d => d.key === dataset.value))
const scope = ref("valid")
watch(current, d => { scope.value = d?.shard ? "valid" : "sample" }, { immediate: true })
const available = ref<Entry[]>([])
const models = (ab: boolean) => available.value.filter(m => m.kind === (ab ? "nnue" : "policy"))
const shared = ref(props.models.find(m => m.kind === "policy" && m.selected)?.key ?? "")
const needsPolicy = computed(() => enabled.value.some(p =>
  p.algorithm === "direct" && !(p.model === "shared" ? shared.value : p.model)))
const limit = ref(100), seed = ref(42), threads = ref(2), time = ref(0), dual = ref("parallel")
const gpu = ref(-1)
const hasPolicy = computed(() => enabled.value.some(p =>
  p.algorithm !== "ab" && (p.model === "shared" ? shared.value : p.model)))
const busy = ref(true), error = ref(""), currentJob = ref<Report>()
const history = ref<Report[]>([]), selected = ref(-1)
const removal = ref<"delete" | "clear">()
const notice = ref("")
const active = computed(() => ["running", "stopping"].includes(currentJob.value?.state ?? ""))
const report = computed(() => selected.value >= 0 ? history.value[selected.value] : currentJob.value)
const phases: Record<string, string> = { prepare: "校验数据并抽样", models: "加载模型", search: "逐局面搜索", complete: "验证完成" }
const stateLabel = (r: Report) => ({ stopping: "正在停止", stopped: "已停止", failed: "验证失败" } as Record<string, string>)[r.state] || phases[r.phase]
const fmt = (v: number | null, digits = 3) => v == null ? "—" : v.toFixed(digits)
const date = (v: number) => new Date(v * 1000).toLocaleString()
const sameModel = computed(() => enabled.value.some(p => p.model === "shared"))
const call = <T,>(action: string, p = {}) => props.rpc<T>("validation." + action, { variant: props.variant, ...p })
let timer: number | undefined
let alive = true
async function sync(action: string, params = {}) {
  window.clearTimeout(timer)
  try {
    const job = await call<Report>(action, params)
    if (!alive) return
    currentJob.value = job.state === "idle" ? undefined : job
    if (!active.value) {
      history.value = await call<Report[]>("history")
      selected.value = !currentJob.value || job.state === "done" ? 0 : -1
    } else {
      selected.value = -1
      timer = window.setTimeout(() => sync("status"), 500)
    }
  } catch (e) {
    error.value = String(e)
    if (active.value && alive) timer = window.setTimeout(() => sync("status"), 1200)
  } finally {
    busy.value = false
  }
}
async function refreshModels() {
  try {
    available.value = await props.rpc<Entry[]>("match.models", { variant: props.variant, checkpoints: true })
    if (shared.value && !models(false).some(m => m.key === shared.value)) {
      shared.value = ""
      error.value = "原共用模型已失效，请重新选择模型。"
    }
  } catch (e) { error.value = String(e) }
}
onMounted(async () => {
  await refreshModels()
  if (alive) await sync("status")
})
onUnmounted(() => { alive = false; window.clearTimeout(timer) })
async function removeHistory() {
  const action = removal.value
  if (!action || busy.value || active.value) return
  const target = history.value[selected.value]
  if (action === "delete" && !target) return
  busy.value = true
  error.value = notice.value = ""
  try {
    const params = action === "delete" ? { id: target.id } : { ids: history.value.map(r => r.id) }
    history.value = await call<Report[]>(action, { ...params, confirm: true })
    if (currentJob.value?.state === "done") currentJob.value = undefined
    selected.value = Math.min(selected.value, history.value.length - 1)
    notice.value = action === "delete" ? "已删除所选验证结果。" : "已清空当前棋种的验证历史。"
  } catch (e) {
    error.value = String(e)
    if (alive) await sync("status")
  } finally {
    removal.value = undefined
    busy.value = false
  }
}
function start() {
  if (active.value || busy.value || removal.value || needsPolicy.value || !enabled.value.length || !current.value) return
  error.value = notice.value = ""
  busy.value = true
  void sync("start", {
    dataset: dataset.value, scope: scope.value, limit: limit.value, seed: seed.value,
    threads: threads.value, time_ms: time.value, inference_gpu: hasPolicy.value ? gpu.value : -1,
    players: enabled.value.map(p => ({
      algorithm: p.algorithm, budget: p.budget, model: (p.model === "shared" ? shared.value : p.model) || null,
      ...(p.algorithm === "rcas" ? rcas.value : {}),
      ...(p.algorithm === "athenan_plus" ? { dual_mode: dual.value } : {}),
    })),
  })
}
</script>

<template>
  <div class="validation">
    <form @submit.prevent="start" v-if="datasets.length">
      <fieldset :disabled="active || busy">
        <div class="head">
          <strong>同局面对照</strong>
          <button type="button" @click="refreshModels">刷新模型与检查点</button>
        </div>
        <label>验证数据集
          <select id="validation-dataset" v-model="dataset" required>
            <option v-for="d in datasets" :key="d.key" :value="d.key">{{ d.name }}</option>
          </select>
        </label>
        <label v-if="current?.shard">取样范围
          <select id="validation-scope" v-model="scope">
            <option value="valid">仅预留验证集 · 沿用原始划分</option>
            <option value="sample">全库抽样 · 包含训练局面</option>
          </select>
        </label>
        <small v-if="scope === 'sample'" class="caution">这些局面可能参与过训练。抽样结果仅用于横向比较。</small>
        <small v-else>只抽取标记为验证且未被过滤的局面。请确认所选模型没有通过其他数据源学过这些棋谱。</small>
        <div class="params">
          <label title="超过可用数量时使用所有可用局面">局面上限<input id="validation-limit" type="number" required min="1" max="100000" v-model.number="limit" /></label>
          <label title="相同数据、范围、数量和种子将抽到相同局面">抽样种子<input type="number" required min="0" max="2147483647" v-model.number="seed" /></label>
          <label title="每条路线可用的搜索线程，路线依次运行">搜索线程<input type="number" required min="1" max="8" v-model.number="threads" /></label>
          <label title="0 只用各自搜索预算，正数为所有路线额外施加相同时间上限">每步毫秒 · 0 不限<input type="number" required min="0" max="60000" v-model.number="time" /></label>
        </div>
        <label v-if="sameModel">共用策略价值模型
          <ModelSelect :models="models(false)" v-model="shared" id="validation-model">
            <option value="">基础评估 · 均匀先验</option>
          </ModelSelect>
        </label>
        <small>比较搜索时共用同一权重。比较训练效果时，给每条路线单独选模型。评测关闭探索噪声。</small>
        <small v-if="needsPolicy" class="caution">请为策略直出选择共用模型或单独指定策略模型。</small>
        <small v-else-if="!hasPolicy && enabled.some(p => p.algorithm !== 'ab')" class="caution">
          当前只使用基础评估，没有加载策略价值网络。验证模型效果时请先选择权重。
        </small>
        <label v-if="gpuAvailable && hasPolicy" class="device">
          <span>网络推理设备</span>
          <input id="validation-gpu" v-model.number="gpu" type="number" required min="-1" max="127" />
          <small>−1 使用 CPU，0 起为 GPU 编号。与训练共用显卡会影响耗时。</small>
        </label>
        <div class="routes">
          <div v-for="p in players" :key="p.algorithm" class="route" :class="{ off: !p.on }">
            <label class="pick"><input type="checkbox" v-model="p.on" :id="'validate-' + p.algorithm" />{{ label(p.algorithm) }}</label>
            <ModelSelect :models="models(p.algorithm === 'ab')" v-model="p.model" :disabled="!p.on" :aria-label="label(p.algorithm) + '模型'">
              <option v-if="p.algorithm !== 'ab'" value="shared">共用模型</option>
              <option v-if="p.algorithm !== 'direct'" value="">基础评估</option>
            </ModelSelect>
            <small v-if="p.algorithm === 'direct'">1 次预测 · 无搜索</small>
            <label v-else class="budget"><input type="number" min="1" :max="p.algorithm === 'ab' ? 32 : 1000000"
              :aria-label="label(p.algorithm) + '预算'" v-model.number="p.budget" :disabled="!p.on" required />{{ unit(p.algorithm) }}</label>
            <select v-if="p.algorithm === 'athenan_plus' && p.on" v-model="dual" class="dual" aria-label="增强版调度">
              <option v-for="(text, k) in dualModes" :key="k" :value="k">{{ text }}</option>
            </select>
          </div>
        </div>
        <details v-if="enabled.some(p => p.algorithm === 'rcas')">
            <summary>RCAS 参数 · {{ rcas.rcas_depth }} 层筛查</summary>
            <label v-for="f in rcasFields" :key="f.key" :title="helpText[f.key]">{{ f.name }}
              <input type="number" v-model.number="rcas[f.key]" :min="f.min" :max="f.max" :step="f.key === 'rcas_guidance' ? 'any' : 1" required />
            </label>
            <small>分差使用引擎评分。预测引导仅对 RCAS 模型生效，设为 0 可对照。</small>
          </details>
        <small>各路线每次扩展的开销不同。RCAS 仅在需要时深搜，跨算法请对照实际耗时。</small>
      </fieldset>
      <div class="head">
        <small>{{ enabled.length }} 条路线 · 同一批局面 · 不更新模型</small>
        <button type="button" v-if="active" id="validation-stop" :disabled="busy || currentJob?.state === 'stopping'"
          @click="busy = true; sync('stop')"><Square />停止验证</button>
        <button v-else class="primary" id="validation-start" :disabled="busy || !!removal || needsPolicy || !enabled.length || !current"><Play />开始验证</button>
      </div>
    </form>
    <p v-else>暂无数据集。请先导入棋谱或生成教师评分。</p>
    <small role="alert" v-if="error" class="error">{{ error }}</small>
    <small v-if="notice" role="status">{{ notice }}</small>
    <template v-if="history.length && !active">
      <div class="head">
        <label for="validation-history">验证历史 · {{ history.length }} / 10</label>
        <div v-if="!removal" class="history-actions">
          <button id="validation-delete" :disabled="busy || selected < 0" @click="removal = 'delete'; notice = ''">
            <Trash2 />删除当前结果
          </button>
          <button id="validation-clear" class="error" :disabled="busy" @click="removal = 'clear'; notice = ''">清空历史结果</button>
        </div>
      </div>
      <select id="validation-history" v-model.number="selected" :disabled="busy || !!removal">
        <option v-if="currentJob && currentJob.state !== 'done'" :value="-1">本次任务</option>
        <option v-for="(r,i) in history" :key="r.id" :value="i">{{ date(r.created) }} · {{ r.config.name }} · {{ r.target }} 局面</option>
      </select>
      <div v-if="removal" class="history-confirm" role="group" aria-label="确认清理验证历史">
        <strong v-if="removal === 'delete' && report">删除「{{ report.config.name }}」在 {{ date(report.created) }} 的验证结果？</strong>
        <strong v-else>清空{{ variant === 'xiangqi' ? '中国象棋' : '国际象棋' }}的全部 {{ history.length }} 条验证结果？</strong>
        <small>删除后无法恢复。数据集、模型和训练记录会保留。</small>
        <div class="history-actions">
          <button id="validation-cancel" :disabled="busy" @click="removal = undefined">取消</button>
          <button id="validation-confirm" :disabled="busy" @click="removeHistory">
            {{ removal === 'delete' ? '确认删除' : '确认清空' }}
          </button>
        </div>
      </div>
    </template>
    <small v-else-if="!active && !busy && !error" id="validation-empty">暂无已完成的验证结果，当前棋种最多保留最近 10 条。</small>
    <section v-if="report" id="validation-report" :data-state="report.state">
      <div class="head">
        <strong>{{ stateLabel(report) }}</strong>
        <span>{{ report.completed }} / {{ report.target ?? '—' }} 局面</span>
      </div>
      <progress v-if="active" :value="report.completed" :max="report.target || 1" />
      <small>{{ report.config.name }} · {{ report.config.scope === 'valid' ? '预留验证集' : '全库抽样' }} · {{ report.config.inference_gpu < 0 ? 'CPU' : 'GPU ' + report.config.inference_gpu }}</small>
      <small v-if="report.sample_id">{{ report.games }} 局棋谱 · 样本 {{ report.sample_id.slice(0,10) }} · 种子 {{ report.config.seed }} · {{ report.config.threads }} 线程 · {{ report.config.time_ms ? report.config.time_ms + " ms 上限" : "不限时" }}</small>
      <small v-if="report.teacher_depth">教师深度 {{ report.teacher_depth }} · {{ report.teacher === 'classical-v1' ? '基础评估' : report.teacher }}</small>
      <small v-if="report.error" class="error">{{ report.error }}</small>
      <small v-if="report.excluded" class="caution">有 {{ report.excluded }} 个局面未能在预算内完成全部路线，已从所有路线的指标中排除。</small>
      <div v-if="report.results.length" class="results">
        <table>
          <thead><tr><th>算法与预算</th><th>着法吻合 ↑</th><th>结果误差 ↓</th><th>教师误差 ↓</th><th>毫秒 / 步</th><th>估值 / 步</th></tr></thead>
          <tbody>
            <tr v-for="(r,i) in report.results" :key="i">
              <th>{{ label(r.algorithm) }}<small>{{ r.budget }} {{ unit(r.algorithm) }}</small>
                <small v-if="r.rcas">深搜 {{ r.rcas.deep }} / {{ r.positions }}</small>
              </th>
              <td>{{ r.agreement == null ? '—' : fmt(r.agreement * 100, 1) + '%' }}<small>{{ r.hits }} / {{ r.moves }}</small></td>
              <td>{{ fmt(r.result_rmse) }}</td><td>{{ fmt(r.teacher_mae) }}</td>
              <td>{{ fmt(r.mean_ms, 1) }}</td><td>{{ fmt(r.mean_requests, 1) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <small v-if="report.results.length">参与计分 {{ report.results[0].positions }} 个局面，含已知结果 {{ report.results[0].known }} 个、教师评分 {{ report.results[0].labeled }} 个。</small>
      <details>
        <summary>指标与实际模型</summary>
        <p>着法吻合率衡量首选着与棋谱的一致程度，不能直接换算成胜率。结果误差是根估值与胜和负结果的均方根误差，教师误差是与归一化教师分的平均绝对误差。缺少标签时显示横线。估值次数只统计策略价值网络。</p>
        <p v-for="(r,i) in report.results" :key="i">{{ label(r.algorithm) }} · {{ r.name }} · {{ r.model_id || '—' }} {{ r.dual_mode ? dualModes[r.dual_mode] : '' }} · 未完成 {{ r.incomplete }}
          <template v-if="r.rcas"> · 筛查 {{ r.rcas_depth }} 层，最多 {{ r.rcas_nodes }} 节点 · 触发 {{ r.rcas_gap }} 分 · 换招 {{ r.rcas_margin }} 分 · 引导 {{ r.rcas_guidance ?? 0 }} · 改选 {{ r.rcas.changed }} 次 · 筛查未完成 {{ r.rcas.incomplete }} 次</template>
        </p>
      </details>
    </section>
  </div>
</template>

<style scoped>
.validation, form, fieldset, section { display: grid; gap: 12px; min-width: 0; }
fieldset { margin: 0; border: 0; padding: 0; }
.head, .pick, .budget { display: flex; align-items: center; gap: 8px; }
.head { justify-content: space-between; flex-wrap: wrap; }
.history-actions { display: flex; gap: 8px; justify-content: flex-end; flex-wrap: wrap; }
.history-confirm { display: grid; gap: 6px; background: #fff5f2; border: 1px solid #eacdc6; padding: 12px; border-radius: 10px; overflow-wrap: anywhere; }
#validation-confirm { background: #a32e29; color: white; }
.validation label.device { display: grid; grid-template-columns: auto 70px 1fr; align-items: center; gap: 10px; }
.params { display: grid; grid-template-columns: repeat(auto-fit, minmax(108px, 1fr)); gap: 10px; }
.validation label, small, p { font-size: 13px; color: #50665f; line-height: 1.5; }
.validation label:not(.pick, .budget) { display: grid; gap: 4px; min-width: 0; }
.validation :is(input:not([type="checkbox"]), select) { width: 100%; min-width: 0; }
.routes { border-block: 1px solid var(--border); }
.route { display: grid; grid-template-columns: 118px minmax(80px, 1fr) 120px; gap: 8px; align-items: center; padding: 8px 0; }
.route + .route { border-top: 1px solid var(--border); }
.dual { grid-column: 2; }
.pick { font-weight: 600; }
.pick input { width: 16px; height: 16px; accent-color: var(--green); }
.budget { white-space: nowrap; }
.off :is(input[type="number"], select) { opacity: .55; }
section { background: #f0f7f3; padding: 14px; border-radius: 10px; overflow-wrap: anywhere; }
.results { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; text-align: right; white-space: nowrap; font-size: 13px; font-variant-numeric: tabular-nums; }
th, td { padding: 8px 7px; border-bottom: 1px solid #d2e0d8; }
th:first-child { text-align: left; }
td small, th small { display: block; font-size: 12px; font-weight: 400; }
progress { width: 100%; accent-color: var(--green); }
.caution { color: #8c551a; }
.error { color: #a32e29; }
</style>
