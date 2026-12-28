<script setup lang="ts">
import { computed } from "vue"
import type { Snapshot } from "./model"
const props = defineProps<{ data: NonNullable<Snapshot["nnue"]>; fast: boolean }>()
const scores = computed(() => props.fast ? props.data.breakdown.int8 : props.data.breakdown.fp32)
const signed = (n: number) => (n > 0 ? "+" : "") + n.toFixed(1)
</script>

<template>
  <details id="nnue-details">
    <summary>Pikafish 风格 · 第 {{ data.breakdown.head }}/{{ data.architecture.nnue_heads }} 头 · {{ fast ? "INT8" : "FP32" }}</summary>
    <div><span>行棋方静态分</span><b>{{ signed(fast ? data.int8_score : data.score) }}</b></div>
    <div>网络主干 <span>{{ signed(scores.network) }}</span></div>
    <div v-if="data.architecture.nnue_skip">分差跳连 <span>{{ signed(scores.skip) }}</span></div>
    <div v-if="data.architecture.nnue_psqt">子力位置 PSQT <span>{{ signed(scores.psqt) }}</span></div>
    <div v-if="data.architecture.nnue_threats">攻防关系 <span>{{ data.breakdown.relations }} 条</span></div>
    <small>按当前局面直接估分，未计入后续搜索。{{ fast ? data.int8_backend : "FP32" }}</small>
  </details>
</template>

<style scoped>
details { font-size: 12px; color: #476059; margin: 8px 0; line-height: 1.7; }
summary { color: var(--green); cursor: pointer; }
div { display: flex; justify-content: space-between; font-variant-numeric: tabular-nums; }
div:first-of-type { margin-top: 5px; border-top: 1px solid var(--border); padding-top: 4px; }
</style>
