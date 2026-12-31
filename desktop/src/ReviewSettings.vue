<script setup lang="ts">
import ModelSelect from "./ModelSelect.vue"
import { computed, onMounted, ref } from "vue"
import { Check, RotateCcw } from "lucide-vue-next"
import { type NetworkShape, type Snapshot } from "./model"

type Model = { architecture?: NetworkShape; kind: string; key: string; name: string }
const props = defineProps<{
  game: Snapshot
  busy: boolean
  rpc: <T>(action: string, params: object) => Promise<T>
}>()
const emit = defineEmits<{ apply: [depth: number, nnue: string, fast: boolean] }>()
const { variant, review_config } = props.game
const depth = ref(review_config.depth)
const nnue = ref(review_config.nnue)
const fast = ref(review_config.nnue_int8 ?? true)
const models = ref<Model[]>([])
const ready = ref(false)
const error = ref("")
const valid = computed(() => Number.isInteger(depth.value) && depth.value >= 1 && depth.value <= 32)
const missing = computed(() => ready.value && !["follow", "classical", "external"].includes(nnue.value) &&
  !models.value.some(m => m.key === nnue.value))
onMounted(async () => {
  try {
    const catalog = await props.rpc<Model[]>("match.models", { variant })
    models.value = catalog.filter(m => m.kind === "nnue")
  } catch (e) {
    error.value = String(e)
  } finally {
    ready.value = true
  }
})
function reset() {
  depth.value = 3
  nnue.value = "follow"
  fast.value = true
}
</script>

<template>
  <div class="review-form">
    <p>{{ variant === "chess" ? "国际象棋" : "中国象棋" }} · Alpha-Beta 默认跟随对局模型与推理精度。手动指定的模型只用于本棋种的 Alpha-Beta 复盘。</p>
    <label>复盘模型
      <ModelSelect :models="models" id="review-nnue" v-model="nnue" :disabled="!ready">
        <option value="follow">跟随对局 · {{ game.model_id === "classical-v1" ? "基础评估" : game.model_id }}</option>
        <option value="classical">基础评估</option>
        <option v-if="game.external_nnue_variants.includes(variant)" value="external">外部 NNUE</option>
        <option v-if="missing" disabled :value="nnue">原模型不可用，请重新选择</option>
      </ModelSelect>
    </label>
    <label v-if="nnue !== 'classical' && nnue !== 'follow'"><input id="review-int8" type="checkbox" v-model="fast" /> 复盘使用 NNUE 隐藏层 INT8 推理</label>
    <p v-if="error" class="error">{{ error }}</p>
    <p v-else-if="ready && !models.length && !game.external_nnue_variants.includes(variant)">
      可在「训练与模型」导入或训练本棋种的 NNUE。
    </p>
    <label>Alpha-Beta 复盘深度（1–32 层）
      <input id="review-depth" v-model.number="depth" type="number" min="1" max="32" step="1" required />
    </label>
    <div class="depths">
      <button v-for="n in [2, 3, 4, 6]" :key="n" :aria-pressed="depth === n"
        @click="depth = n">{{ n }} 层</button>
    </div>
    <p v-if="!valid" class="error">请填写 1 到 32 之间的整数。</p>
    <p v-else>逐手搜完指定深度后再评级。{{ depth >= 6 ? "当前深度可能耗时很长，可随时调低深度重新计算。" : "深度越大，等待时间越长。" }}</p>
    <div class="row">
      <button id="review-reset" @click="reset"><RotateCcw />恢复默认</button>
      <button class="primary" id="apply-review" :disabled="busy || !valid || !ready || missing"
        @click="emit('apply', depth, nnue, fast)"><Check />{{ game.tree.length > 1 ? "应用并重新复盘" : "应用设置" }}</button>
    </div>
  </div>
</template>

<style scoped>
.review-form { display: grid; gap: 13px; min-width: 0; }
.review-form p { line-height: 1.6; }
.review-form label { min-width: 0; }
.review-form select { text-overflow: ellipsis; }
.depths { display: flex; gap: 8px; }
.depths button { flex: 1; padding: 6px; font-size: 13px; }
.depths button[aria-pressed="true"] { color: var(--green); background: #edf6f0; border-color: #7da691; }
.error { color: #ab382e; }
</style>
