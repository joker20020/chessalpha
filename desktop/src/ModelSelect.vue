<script setup lang="ts" generic="T extends string | null">
import { computed } from "vue"

defineOptions({ inheritAttrs: false })
type Model = {
  key: string
  id?: string
  display?: string
  name?: string
  group?: string
  note?: string
  created?: number
  imported?: boolean
  selected?: boolean
  outputs?: string[]
  validation?: { outputs?: string[] }
}
const props = defineProps<{
  models: Model[]
  selected?: string | null
  follow?: string
}>()
const value = defineModel<T>({ required: true })
const shortDate = new Intl.DateTimeFormat("zh-CN", {
  month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit",
})
const fullDate = new Intl.DateTimeFormat("zh-CN", { dateStyle: "short", timeStyle: "medium" })
const groups = computed(() => {
  const result = new Map<string, Model[]>()
  for (const m of props.models) {
    const key = m.group || "本地模型"
    if (!result.has(key)) result.set(key, [])
    result.get(key)!.push(m)
  }
  return result
})
const current = computed(() => props.models.find(m =>
  m.key === (value.value === props.follow ? props.selected : value.value)))

function title(m: Model) {
  const outputs = m.outputs ?? m.validation?.outputs
  return [
    m.display || m.name || m.id || m.key,
    outputs?.includes("rcas") && "RCAS 预测头",
    outputs?.includes("rgsc") && "RGSC 遗憾值与排序",
    outputs?.includes("draw") && "WDL",
    outputs?.includes("action_wdl") && "逐着胜和负",
    outputs?.includes("moves_left") && "剩余步数",
    m.imported && "外部导入 · 仅推理",
  ].filter(Boolean).join(" · ")
}
function detail(m: Model) {
  return [title(m), m.created && fullDate.format(m.created * 1000)].filter(Boolean).join(" · ")
}
function option(m: Model) {
  const date = m.created && !m.key.startsWith("pt:") && shortDate.format(m.created * 1000)
  return [m.selected || props.selected === m.key ? "✓ 已选用" : "", title(m), date].filter(Boolean).join(" · ")
}
</script>

<template>
  <span class="model-select">
    <select v-bind="$attrs" v-model="value" :title="current && [detail(current), current.note, current.id, current.key].filter(Boolean).join('\n')">
      <slot />
      <optgroup v-for="[label, items] in groups" :key="label" :label="label">
        <option v-for="m in items" :key="m.key" :value="m.key" :title="[detail(m), m.note].filter(Boolean).join('\n')">
          {{ option(m) }}
        </option>
      </optgroup>
    </select>
    <small v-if="current">{{ detail(current) }}</small>
  </span>
</template>

<style scoped>
.model-select { display: grid; gap: 4px; min-width: 0; grid-template-columns: minmax(0, 1fr); }
.model-select select { width: 100%; min-width: 0; text-overflow: ellipsis; min-height: 37px; }
.model-select small {
  font-size: 12px;
  font-weight: 400;
  line-height: 1.5;
  color: #48665c;
  overflow-wrap: anywhere;
  font-variant-numeric: tabular-nums;
}
</style>
