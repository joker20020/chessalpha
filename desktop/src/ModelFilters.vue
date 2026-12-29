<script setup lang="ts">
import { categories, type ModelCategory, type ModelSource } from "./modelFilters"

defineProps<{
  prefix: string
  counts: Record<ModelCategory, number>
  disabled?: boolean
}>()
const category = defineModel<ModelCategory>("category", { required: true })
const source = defineModel<ModelSource>("source", { required: true })
</script>

<template>
  <div class="model-filters">
    <div role="group" aria-label="模型分类">
      <button v-for="(title, key) in categories" :key="key" :id="prefix + '-' + key"
        type="button" :disabled="disabled" :aria-pressed="category === key" @click="category = key">
        {{ title }} <b>{{ counts[key] }}</b>
      </button>
    </div>
    <select :id="prefix + '-source'" v-model="source" aria-label="模型来源" :disabled="disabled">
      <option value="all">全部来源</option>
      <option value="trained">本地训练</option>
      <option value="imported">外部导入</option>
    </select>
  </div>
</template>

<style scoped>
.model-filters, .model-filters > div {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
}
.model-filters { justify-content: space-between; }
.model-filters button, .model-filters select {
  width: auto;
  font-size: 13px;
  padding: 8px 10px;
}
.model-filters button[aria-pressed="true"] { background: var(--green); color: white; }
.model-filters b { font-variant-numeric: tabular-nums; opacity: .82; }
</style>
