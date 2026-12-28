<script setup lang="ts">
import type { Prediction } from "./model"
defineProps<{ prediction: Prediction; label: string }>()
</script>

<template>
  <div v-if="prediction.wdl || prediction.moves_left != null" class="network-prediction">
    <div class="line">
      <strong>{{ label }}</strong>
      <span v-if="prediction.moves_left != null" title="含当前着法，双方每走一次计一步。预测值会随局面变化。">
        预计剩余 {{ Math.max(1, Math.round(prediction.moves_left)) }} 步
      </span>
    </div>
    <template v-if="prediction.wdl">
      <div class="bar" aria-hidden="true">
        <i v-for="(p, i) in prediction.wdl" :key="i" :style="{ flex: p }"></i>
      </div>
      <div class="line">
        <span v-for="(p, i) in prediction.wdl" :key="i">{{ ['胜','和','负'][i] }} {{ (100 * p).toFixed(1) }}%</span>
      </div>
    </template>
    <details v-if="prediction.searched" class="searched">
      <summary>查看搜索后的估计</summary>
      <div v-if="prediction.searched.wdl" class="line">
        <span v-for="(p, i) in prediction.searched.wdl" :key="i">{{ ['胜','和','负'][i] }} {{ (100 * p).toFixed(1) }}%</span>
      </div>
      <div v-if="prediction.searched.moves_left != null">
        预计剩余 {{ Math.max(1, Math.round(prediction.searched.moves_left)) }} 步
      </div>
      <small>按实际模拟次数取平均。混入 Alpha-Beta 评分时可能缺少和棋概率。</small>
    </details>
  </div>
</template>

<style scoped>
.network-prediction { margin: 9px 0; color: #476059; font-size: 12px; line-height: 1.6; font-variant-numeric: tabular-nums; }
.line, .bar { display: flex; justify-content: space-between; flex-wrap: wrap; gap: 4px; }
.bar { height: 6px; gap: 0; border-radius: 3px; overflow: hidden; margin: 4px 0; }
.bar i { background: #19745e; }
.bar i:nth-child(2) { background: #c7d3ce; }
.bar i:nth-child(3) { background: #bc664d; }
.searched { margin-top: 4px; }
summary { cursor: pointer; color: var(--green); }
</style>
