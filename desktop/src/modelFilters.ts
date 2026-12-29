import { computed, ref, type ComputedRef, type Ref } from "vue"
import { routes, type Route } from "./routes"
import { nnueLabel, type NetworkShape } from "./model"

export const categories = { all: "全部", policy: "策略与价值", nnue: "NNUE", selected: "已选用" }
export type ModelCategory = keyof typeof categories
export type ModelSource = "all" | "trained" | "imported"

type Entry = {
  key: string
  id?: string
  kind?: string
  name?: string
  display?: string
  group?: string
  note?: string
  algorithm?: Route
  selected?: boolean
  imported?: boolean
  architecture?: NetworkShape
}

export function useModelFilters<T extends Entry>(entries: ComputedRef<T[]>, query: Ref<string>) {
  const category = ref<ModelCategory>("all")
  const source = ref<ModelSource>("all")
  const matches = computed(() => {
    const term = query.value.trim().toLowerCase()
    return entries.value.filter(m => {
      if (source.value !== "all" && !!m.imported !== (source.value === "imported")) return false
      if (!term) return true
      const [job, round] = m.key.split("-")
      return [
        m.display, m.group, m.name, m.note, m.id, m.key, job.slice(0, 6) + "-" + round,
        m.kind, m.kind === "nnue" ? "局面评估 NNUE " + nnueLabel(m) : categories.policy,
        m.algorithm, m.algorithm && routes[m.algorithm]?.name,
        m.imported ? "外部导入" : "本地训练", m.selected ? categories.selected : "",
      ].join(" ").toLowerCase().includes(term)
    })
  })
  const counts = computed(() => ({
    all: matches.value.length,
    policy: matches.value.filter(m => m.kind === "policy").length,
    nnue: matches.value.filter(m => m.kind === "nnue").length,
    selected: matches.value.filter(m => m.selected).length,
  }))
  const rows = computed(() => {
    const choice = category.value
    if (choice === "all") return matches.value
    return matches.value.filter(m => choice === "selected" ? m.selected : m.kind === choice)
  })
  function reset() {
    category.value = source.value = "all"
    query.value = ""
  }
  return { category, source, counts, rows, reset }
}
