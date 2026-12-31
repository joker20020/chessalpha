<script setup lang="ts">
import InferenceSettings from "./InferenceSettings.vue"
import ModelSelect from "./ModelSelect.vue"
import { computed, onMounted, ref } from "vue"
import { routes, minimax, dualModes, relevant, helpText, type Route } from "./routes"
import { Check, RotateCcw, SlidersHorizontal } from "lucide-vue-next"
import { intersection, type NetworkShape, type Config, type Snapshot } from "./model"

type Field = {
  modes: string[]
  group: string
  label: string
  default: number | boolean | string
  min?: number
  max?: number
  integer?: boolean
}
type Model = { architecture?: NetworkShape; outputs?: string[]; kind: string; key: string; name: string }
const props = defineProps<{
  game: Snapshot
  busy: boolean
  rpc: <T>(action: string, params: object) => Promise<T>
}>()
const emit = defineEmits<{ apply: [config: Config, nnue?: string, policy?: string] }>()
const fields = ref<Record<string, Field>>({})
const models = ref<Model[]>([])
const ready = ref(false)
const error = ref("")
const expanded = ref(false)
const config = ref<Config>({ mode: "auto", bootstrap: false, simulations: 256, ...props.game.config })
const variant = props.game.variant
const policies = ref<Model[]>([])
const initialPolicy = props.game.versions[variant]?.policy ??
  (props.game.policy_variants.includes(variant) ? "external" : "")
const policy = ref(initialPolicy)
const hasPolicy = computed(() => !!policy.value)
const outputs = computed(() => policies.value.find(m => m.key === policy.value)?.outputs)
const initialNNUE = props.game.versions[variant]?.nnue ??
  (props.game.model_id === "classical-v1" ? "classical" : "external")
const nnue = ref(initialNNUE)
const engine = computed(() => config.value.mode === "auto" ? (hasPolicy.value ? "hybrid" : "ab") : config.value.mode!)
const route = computed(() => (engine.value === "puct" ? config.value.algorithm ?? "puct" : "puct") as Route)
const bootstrap = computed(() => config.value.mode !== "auto" && config.value.bootstrap)
const usesNNUE = computed(() => engine.value !== "puct" || bootstrap.value)
const defaults = () => Object.fromEntries(Object.entries(fields.value).map(([k, f]) => [k, f.default]))
function reset() {
  config.value = {
    ...defaults(), mode: "auto", threads: 4, time_ms: 1500, depth: 6, simulations: 256,
    lmr: true, bootstrap: false,
  }
  nnue.value = initialNNUE
  policy.value = initialPolicy
}
onMounted(async () => {
  try {
    const [schema, catalog] = await Promise.all([
      props.rpc<Record<string, Field>>("search.parameters", {}),
      props.rpc<Model[]>("match.models", { variant }),
    ])
    fields.value = schema
    models.value = catalog.filter(m => m.kind === "nnue")
    policies.value = catalog.filter(m => m.kind === "policy")
    config.value = { ...defaults(), ...config.value }
    ready.value = true
  } catch (e) { error.value = String(e) }
})
const requires: Record<string, string> = {
  tt_entries: "tt", q_depth: "quiescence", lmr_after: "lmr", lmr_depth: "lmr",
  lmr_reduction: "lmr", disagreement: "on_disagreement", verify_top: "root_verify",
  verify_margin: "root_verify", verify_reserve: "root_verify",
}
const groups = computed(() => {
  const result: Record<string, Record<string, Field>> = {}
  for (const [k, f] of Object.entries(fields.value)) {
    if (k === "algorithm" || k === "dual_mode" || !relevant(route.value, f.group, k, config.value.dual_mode)) continue
    if (k === "nnue_int8" && (!usesNNUE.value || nnue.value === "classical")) continue
    if (k === "moves_left_bonus" || k === "draw_bias") {
      if (!hasPolicy.value || bootstrap.value) continue
      if (outputs.value && !outputs.value.includes(k === "draw_bias" ? "draw" : "moves_left")) continue
    }
    if (!f.modes.includes(engine.value) || (requires[k] && !config.value[requires[k]])) continue
    if (engine.value === "hybrid" && !config.value.ab_nodes &&
        f.group !== "MCTS 搜索" && k !== "ab_nodes") continue
    ;(result[f.group] ??= {})[k] = f
  }
  return result
})
const hints: Record<string, string> = {
  "Alpha-Beta 搜索": "默认启用全部搜索优化。置换表按线程分配，增大条目数会增加内存占用。",
  "MCTS 搜索": "步数偏好让优势方争取快赢、劣势方延长抵抗。和棋偏好为正时更愿意接受和棋，为负时更愿意争胜。仅在模型有对应输出时生效。",
  "B 战术融合": "出现勾选的战术条件时，用短程 Alpha-Beta 搜索补充网络估值。",
  "D 根节点复核": "在每步限时内预留一部分预算复核候选着法。关闭后按访问次数选招。",
}
function outOfRange(value: unknown, f: Field) {
  return f.min != null && (typeof value !== "number" || !Number.isFinite(value) ||
    value < f.min || (f.max != null && value > f.max) || (f.integer && !Number.isInteger(value)))
}
const invalid = computed(() => {
  const c = config.value
  if (engine.value !== "ab" && !hasPolicy.value && !c.bootstrap) return "请选用策略模型或切换到无权重引导。"
  if (!Number.isInteger(c.time_ms) || c.time_ms < 1 || c.time_ms > 60000) return "每步限时需为 1–60000 毫秒。"
  if (engine.value !== "ab" && (!Number.isInteger(c.simulations) || c.simulations! < 1 || c.simulations! > 1000000))
    return "模拟上限需为 1–1000000 的整数。"
  for (const group of Object.values(groups.value)) {
    for (const [k, f] of Object.entries(group)) {
      if (outOfRange(c[k], f)) return f.label + (f.max == null ? " 需不小于 " + f.min : " 范围为 " + f.min + "–" + f.max)
    }
  }
  return ""
})
const stoneRoute = computed({
  get: () => config.value.mode === "puct" ? config.value.algorithm ?? "puct" : "auto",
  set: value => {
    config.value.mode = value === "auto" ? "auto" : "puct"
    config.value.algorithm = value === "auto" ? "puct" : value
    config.value.bootstrap = false
  },
})
const stoneFields = computed(() => stoneRoute.value === "gumbel"
  ? ["gumbel_candidates", "gumbel_scale"] : ["cpuct"])
const stoneSearch = computed(() => stoneRoute.value !== "auto")
const stoneInvalid = computed(() => {
  const c = config.value
  return stoneSearch.value && (!Number.isInteger(c.time_ms) || c.time_ms < 1 || c.time_ms > 60000 ||
    !Number.isInteger(c.simulations) || c.simulations! < 1 || c.simulations! > 1000000 ||
    stoneFields.value.some(k => fields.value[k] && outOfRange(c[k], fields.value[k])))
})
function apply() {
  if (!ready.value || invalid.value) return
  const next = { ...config.value }
  for (const [k, f] of Object.entries(fields.value)) {
    if (outOfRange(next[k], f)) next[k] = props.game.config[k] ?? f.default
  }
  if (!Number.isInteger(next.simulations) || next.simulations! < 1 || next.simulations! > 1000000)
    next.simulations = props.game.config.simulations ?? 256
  if (next.mode === "auto") next.bootstrap = false
  emit("apply", next, usesNNUE.value && nnue.value !== initialNNUE ? nnue.value : undefined,
    engine.value !== "ab" && !next.bootstrap && policy.value !== initialPolicy ? policy.value : undefined)
}
</script>

<template>
  <div v-if="intersection(variant)" class="search-form">
    <label>搜索方式
      <select id="search-route" v-model="stoneRoute" @change="config.simulations = 32">
        <option value="auto">{{ policy ? "策略直出" : "单步棋形评估" }}</option>
        <option value="puct">PUCT</option>
        <option value="gumbel">Gumbel AlphaZero</option>
      </select>
    </label>
    <label>策略与价值
      <ModelSelect id="search-policy" :models="policies" v-model="policy">
        <option value="">基础棋形评估</option>
        <option v-if="initialPolicy && !policies.some(m => m.key === initialPolicy)" :value="initialPolicy">
          已加载的策略模型
        </option>
      </ModelSelect>
    </label>
    <InferenceSettings v-if="policy" v-model:device="config.inference_gpu" v-model:batch="config.inference_batch" placement :serial="!stoneSearch" />
    <template v-if="stoneSearch && ready">
      <div class="grid">
        <label>每步模拟上限<input id="simulations" type="number" min="1" max="1000000" v-model.number="config.simulations"/></label>
        <label>每步限时（毫秒）<input id="limit" type="number" min="1" max="60000" v-model.number="config.time_ms"/></label>
        <label v-for="k in stoneFields" :key="k">{{ fields[k]!.label }}
          <input :id="'search-' + k" type="number" :step="fields[k]!.integer ? 1 : 'any'" :min="fields[k]!.min"
            :max="fields[k]!.max" v-model.number="config[k]" />
        </label>
      </div>
      <small>对弈和复盘共用此搜索设置。{{ policy ? "使用网络提供的策略与价值。" : "未选择网络，使用棋形引导搜索。" }}</small>
      <small v-if="stoneRoute === 'gumbel'">实战按序淘汰候选。RGSC 遗憾引导在自博弈训练中启用。</small>
      <p v-if="stoneInvalid" role="alert">请检查模拟次数、限时和搜索参数范围。</p>
    </template>
    <small v-else>{{ policy ? "策略直出选取概率最高的合法着法。" : "按棋形评估每个合法落点。" }}</small>
    <p v-if="error" role="alert">{{ error }}</p>
    <div class="row">
      <button @click="config = { ...defaults(), ...game.config }; policy = initialPolicy">撤销更改</button>
      <button id="apply-settings" class="primary" :disabled="busy || !ready || stoneInvalid"
        @click="emit('apply', config, undefined, policy === initialPolicy ? undefined : policy || 'pattern')">
        <Check/>应用到本局
      </button>
    </div>
  </div>
  <div v-else class="search-form">
    <div class="grid">
      <label>搜索方式
        <select id="engine" v-model="config.mode">
          <option value="auto">自动 · {{ hasPolicy ? "融合 MCTS" : "Alpha-Beta" }}</option>
          <option value="ab">Alpha-Beta</option>
          <option value="hybrid">融合 MCTS</option>
          <option value="puct">独立算法 · 五条路线</option>
        </select>
      </label>
      <label v-if="engine === 'puct'">算法路线
        <select id="search-route" v-model="config.algorithm" @change="config.simulations = routes[route].budget">
          <option v-for="(r, key) in routes" :key="key" :value="key">{{ r.name }}</option>
        </select>
      </label>
      <label v-if="route === 'athenan_plus'" :title="helpText.dual_mode">双树调度
        <select v-model="config.dual_mode">
          <option v-for="(name, key) in dualModes" :key="key" :value="key">{{ name }}</option>
        </select>
      </label>
      <label v-if="engine !== 'ab' && config.mode !== 'auto'">叶评估
        <select id="bootstrap" v-model="config.bootstrap">
          <option :value="false">{{ hasPolicy ? "ONNX 策略价值网络" : "未加载策略模型" }}</option>
          <option :value="true">无权重引导 · 均匀先验</option>
        </select>
      </label>
      <label v-if="config.mode !== 'ab' && !bootstrap">本局策略价值网络
        <ModelSelect :models="policies" id="search-policy" v-model="policy">
          <option v-if="!initialPolicy" value="">未加载策略模型</option>
          <option v-if="game.external_policy_variants.includes(variant)" value="external">外部 ONNX</option>
          <option v-if="game.versions[variant]?.policy && !policies.some(m => m.key === initialPolicy)"
            :value="initialPolicy">已加载的 ONNX</option>
        </ModelSelect>
      </label>
      <label v-if="usesNNUE">本局局面评估
        <ModelSelect :models="models" id="search-nnue" v-model="nnue">
          <option value="classical">基础评估</option>
          <option v-if="game.external_nnue_variants.includes(variant)" value="external">外部 NNUE</option>
          <option v-if="game.versions[variant]?.nnue && !models.some(m => m.key === initialNNUE)"
            :value="initialNNUE">已加载的 NNUE</option>
        </ModelSelect>
      </label>
    </div>
    <InferenceSettings v-if="engine !== 'ab' && hasPolicy && !bootstrap"
      v-model:device="config.inference_gpu" v-model:batch="config.inference_batch" />
    <small v-if="engine === 'puct'">{{ routes[route].hint }}</small>
    <small>切换模型仅影响当前对局。新开局使用「训练与模型」中选用的版本。</small>
    <div class="grid">
      <label>每步限时（毫秒）<input id="limit" type="number" min="1" max="60000" step="1" v-model.number="config.time_ms" /></label>
      <label v-if="engine !== 'ab'">{{ minimax(route) ? "每步扩展上限" : "每步模拟上限" }}
        <input id="simulations" type="number" min="1" max="1000000" v-model.number="config.simulations" />
      </label>
      <label v-if="engine === 'ab' || (engine === 'hybrid' && config.root_verify && config.ab_nodes)">
        {{ engine === "ab" ? "最大深度" : "根复核深度" }} · {{ config.depth }}
        <input id="search-depth" type="range" min="1" max="32" v-model.number="config.depth" />
      </label>
      <label>搜索线程 · {{ config.threads }}
        <input id="search-threads" type="range" min="1" max="8" v-model.number="config.threads" />
      </label>
    </div>
    <div class="row actions">
      <button id="search-advanced" :aria-expanded="expanded" @click="expanded = !expanded">
        <SlidersHorizontal />{{ expanded ? "收起高级参数" : "高级搜索参数" }}
      </button>
      <button id="search-reset" class="icon" @click="reset"><RotateCcw />恢复默认参数</button>
    </div>
    <template v-if="expanded">
      <section v-for="(group, title) in groups" :key="title">
        <strong>{{ title }}</strong>
        <small v-if="route === 'puct'">{{ hints[title] }}</small>
        <div class="flags">
          <template v-for="(f, k) in group" :key="k">
            <label v-if="f.min == null" :title="helpText[k]">
              <input :id="'search-' + k" type="checkbox" v-model="config[k]" />{{ f.label }}
            </label>
          </template>
        </div>
        <div class="grid">
          <template v-for="(f, k) in group" :key="k">
            <label v-if="f.min != null" :title="helpText[k]">{{ f.label }}
              <input :id="'search-' + k" type="number" :min="f.min" :max="f.max"
                :step="f.integer ? 1 : 'any'" v-model.number="config[k]" />
            </label>
          </template>
        </div>
      </section>
    </template>
    <div class="apply">
      <p v-if="error || invalid" role="alert">{{ error || invalid }}</p>
      <button id="apply-settings" class="primary" :disabled="busy || !ready || !!invalid" @click="apply">
        <Check />应用到下次搜索
      </button>
    </div>
  </div>
</template>

<style scoped>
.search-form, section { display: grid; gap: 13px; min-width: 0; }
.grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px 18px; }
.grid label, .grid select { min-width: 0; }
.grid input, .grid select { min-height: 37px; }
.grid input[type="range"] { padding: 0; margin: 0; }
.actions, section { border-top: 1px solid var(--border); padding-top: 14px; }
.flags { display: flex; flex-wrap: wrap; gap: 10px 18px; }
.flags:empty, .grid:empty { display: none; }
.flags label { display: flex; align-items: center; gap: 5px; color: #28483e; }
.flags input { width: 16px; height: 16px; margin: 0; }
small { line-height: 1.5; color: #536c64; }
.apply { position: sticky; bottom: -24px; background: white; padding: 10px 0; }
.apply p { margin-bottom: 8px; color: #a32d30; }
@media (max-width: 520px) { .grid { grid-template-columns: 1fr; } .actions { flex-wrap: wrap; } }
</style>
