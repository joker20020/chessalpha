<script setup lang="ts">
import { nnueLabel, type NetworkShape } from "./model"
defineProps<{
  models: { architecture?: NetworkShape; key: string; id?: string; name?: string; kind?: string; trash?: boolean }[]
  selected?: string | null
  id: string
}>()
const teacher = defineModel<string>({ required: true })
</script>

<template>
  <label class="teacher">
    <slot>教师模型</slot>
    <select :id="id" v-model="teacher">
      <option value="">基础评估 · 无需权重</option>
      <option v-for="m in models.filter(m => m.kind === 'nnue' && !m.trash)"
        :key="m.key" :value="m.key">
        {{ nnueLabel(m) }} · {{ m.name || m.id }} · {{ m.key.slice(0, 6) }}-{{ m.key.split('-')[1] }}{{ m.key === selected ? '（当前选用）' : '' }}
      </option>
    </select>
  </label>
</template>

<style scoped>
.teacher { display: grid; gap: 6px; font-size: 13px; min-width: 0 }
.teacher select { width: 100%; min-width: 0 }
</style>
