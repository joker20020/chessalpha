<script setup lang="ts">
const device = defineModel<number>("device", { default: -1 })
const batch = defineModel<number>("batch", { default: 0 })
defineProps<{ serial?: boolean; placement?: boolean }>()
</script>

<template>
  <div class="inference-settings">
    <div class="row">
      <label>策略推理
        <select id="inference-device" :value="device < 0 ? 'cpu' : 'gpu'"
          @change="device = ($event.target as HTMLSelectElement).value === 'cpu' ? -1 : 0">
          <option value="cpu">CPU</option>
          <option value="gpu">GPU · CUDA</option>
        </select>
      </label>
      <label v-if="device >= 0">显卡编号
        <input id="inference-gpu" v-model.number="device" type="number" min="0" max="127" required />
      </label>
      <label v-if="device >= 0 && !serial">批量上限 · 0 自动
        <input id="inference-batch" v-model.number="batch" type="number" min="0" max="64" required />
      </label>
    </div>
    <small v-if="device >= 0">需要 CUDA 训练组件。{{ serial ? "此路线单次评估一个局面。" : placement ? "自动批量每次最多评估 8 个不同叶子局面。" : "PUCT 和 Gumbel 的批量受搜索线程数限制，建议使用 4–8 线程。" }}</small>
  </div>
</template>

<style scoped>
.inference-settings { display: grid; gap: 5px; }
.row { display: flex; flex-wrap: wrap; gap: 10px; }
.row label { flex: 1 1 105px; min-width: 0; }
.row input, .row select { width: 100%; }
</style>
