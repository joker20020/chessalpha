<script setup lang="ts">
import { computed, ref } from "vue"
import { ChevronLeft, Play } from "lucide-vue-next"
import TeacherSelect from "./TeacherSelect.vue"

type Entry = { key: string; name: string; kind?: string; selected?: boolean; games?: number; shard?: boolean }
const props = defineProps<{
  playing: boolean
  source: string
  datasets: Entry[]
  models: Entry[]
  locked: boolean
}>()
const emit = defineEmits<{ back: []; start: [kind: string, options: object] }>()
const input = ref(props.source || props.datasets[0]?.key || "")
const dataset = computed(() => props.datasets.find(d => d.key === input.value))
const current = props.models.find(m => m.kind === "nnue" && m.selected)?.key
const teacher = ref(props.playing ? current ?? props.models.find(m => m.kind === "nnue")?.key ?? "" : "")
const fast = ref(false)
const depth = ref(props.playing ? 2 : 4)
const threads = ref(8), seed = ref(42), valid = ref(10)
const games = ref(32), plies = ref(256), limit = ref(1300)
const opening = ref(12), top = ref(5), margin = ref(60)
const starts = ref("")
const preserve = computed(() => !props.playing && dataset.value?.shard)
function start() {
  if (props.locked || (!props.playing && !dataset.value)) return
  const positions = starts.value.split(/\r?\n/).map(s => s.trim()).filter(Boolean)
  emit("start", props.playing ? "nnue_play" : "label", {
    teacher_key: teacher.value || null, depth: depth.value, threads: threads.value,
    nnue_int8: !!teacher.value && fast.value,
    ...(preserve.value ? {} : { seed: seed.value, valid: valid.value / 100 }),
    ...(props.playing ? {
      games: games.value, plies: plies.value, opening_plies: opening.value,
      top_moves: top.value, score_margin: margin.value, starts: positions.length ? positions : ["startpos"],
    } : { dataset: input.value, label_games: limit.value }),
  })
}
</script>

<template>
  <form id="dataset-builder" @submit.prevent="start">
    <div class="row">
      <button type="button" @click="emit('back')"><ChevronLeft />数据集列表</button>
      <strong>{{ playing ? 'NNUE 自博弈' : '生成教师评分' }}</strong>
    </div>
    <fieldset :disabled="locked">
      <label v-if="!playing">原始数据集
        <select id="label-source" v-model="input" required>
          <option v-for="d in datasets" :key="d.key" :value="d.key">{{ d.name }} · {{ d.key.slice(0, 6) }}</option>
        </select>
      </label>
      <TeacherSelect id="data-teacher" :models="models" :selected="current" v-model="teacher">
        {{ playing ? '双方评估模型' : '教师模型' }}
      </TeacherSelect>
      <label v-if="teacher" class="precision"><input id="data-int8" type="checkbox" v-model="fast" />NNUE 隐藏层 INT8 推理（关闭使用 FP32）</label>
      <small v-if="!models.some(m => m.kind === 'nnue')">当前棋种暂无 NNUE。可先用基础评估，或在「模型」页导入 NNUE。</small>
      <small>{{ playing ? '双方使用同一评估器进行 Alpha-Beta 搜索，保留每个局面的最佳分。没有 NNUE 时可从基础评估开始。'
        : '用所选模型重新搜索局面。模型仅用于本次评分，不改变对局设置。' }}</small>
      <div class="params">
        <label>搜索深度<input required id="data-depth" type="number" min="1" max="64" v-model.number="depth" /></label>
        <label>并行线程<input required id="data-threads" type="number" min="1" max="32" v-model.number="threads" /></label>
        <template v-if="playing">
          <label>对局数<input required id="data-games" type="number" min="1" max="100000" v-model.number="games" /></label>
          <label>每局最多步数<input required id="data-plies" type="number" min="1" max="2048" v-model.number="plies" /></label>
        </template>
        <label v-else>标注局数上限 · 0 全部<input required id="data-limit" type="number" min="0" max="200000" v-model.number="limit" /></label>
        <template v-if="!preserve">
          <label>验证集比例 (%)<input required id="data-valid" type="number" min="0" max="99.99" step="0.01" v-model.number="valid" /></label>
          <label>随机种子<input required type="number" min="0" max="2147483647" v-model.number="seed" /></label>
        </template>
      </div>
      <details v-if="playing">
        <summary>开局多样性与起始局面</summary>
        <div class="params">
          <label>开局采样步数<input required type="number" min="0" max="2048" v-model.number="opening" /></label>
          <label>候选着法数<input required type="number" min="1" max="64" v-model.number="top" /></label>
          <label>与最佳着法最大分差<input required type="number" min="0" max="2000" v-model.number="margin" /></label>
        </div>
        <small>开局在分差范围内随机选招，此后走最佳着法。重复棋局只保留一份。</small>
        <label>起始 FEN · 每行一个，轮流使用<textarea rows="2" v-model="starts" placeholder="留空使用标准开局" /></label>
      </details>
      <small v-if="preserve">沿用原分片的训练集与验证集划分。</small>
      <small v-if="!playing">本次最多处理 {{ Math.min(dataset?.games ?? 0, limit || Infinity).toLocaleString() }} 局。搜索越深，用时越长。</small>
    </fieldset>
    <div class="row footer">
      <small>另存为可直接训练的 NNUE 数据集，保留原数据。完成后可在列表中选择训练。</small>
      <button class="primary" id="data-start" :disabled="locked || (!playing && !dataset)">
        <Play />{{ playing ? "开始自博弈" : "开始评分" }}
      </button>
    </div>
  </form>
</template>

<style scoped>
form, fieldset, label { display: grid; min-width: 0; gap: 12px }
fieldset { background: #f3f7f4; border: 1px solid var(--border); border-radius: 12px; padding: 16px; margin: 0 }
.params { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px }
label { font-size: 13px; gap: 6px }
.precision { display: flex; align-items: center }
.precision input { width: auto }
select, input, textarea { min-width: 0; background: white; width: 100% }
details[open] > * + * { margin-top: 10px }
summary { color: var(--green); cursor: pointer; font-size: 13px }
small { color: #59726b; line-height: 1.6 }
button { white-space: nowrap }
.footer { gap: 24px }
</style>
