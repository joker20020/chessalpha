<script setup lang="ts">
import ModelSelect from "./ModelSelect.vue"
defineProps<{
  models: { key: string; id?: string; name?: string; kind?: string; trash?: boolean }[]
  selected?: string | null
  id: string
}>()
const teacher = defineModel<string>({ required: true })
</script>

<template>
  <label class="teacher">
    <slot>教师模型</slot>
    <ModelSelect :models="models.filter(m => m.kind === 'nnue' && !m.trash)" :selected="selected" :id="id" v-model="teacher">
      <option value="">基础评估 · 无需权重</option>
    </ModelSelect>
  </label>
</template>

<style scoped>
.teacher { display: grid; gap: 6px; font-size: 13px; min-width: 0 }
</style>
