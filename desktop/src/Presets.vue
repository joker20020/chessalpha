<script setup lang="ts">
import { computed, onMounted, ref } from "vue"
import { Save, Trash2, Pencil, RotateCcw } from "lucide-vue-next"
import type { Variant } from "./model"
type Options = { fields: Record<string, string | boolean | number>; device: string; starts?: string }
type Preset = Options & { id: string; name: string }
const props = defineProps<{
  variant: Variant
  kind: string
  rpc: <T>(action: string, p: object) => Promise<T>
  invalid: boolean
  data: Options
}>()
const emit = defineEmits<{ apply: [data: Options]; reset: [quick: boolean] }>()
const items = ref<Preset[]>([]),
  selected = ref(""),
  name = ref(""),
  notice = ref(""),
  error = ref(""),
  busy = ref(false),
  confirm = ref("")
const current = computed(() => items.value.find((i) => i.id === selected.value))
async function update(op: string, data = props.data) {
  if (busy.value) return
  busy.value = true
  error.value = notice.value = ""
  try {
    const result = await props.rpc<Preset[]>("training.presets", {
      variant: props.variant,
      kind: props.kind,
      op,
      id: selected.value,
      name: name.value.trim(),
      confirm: confirm.value === op,
      data,
    })
    items.value = result
    if (op === "add" || op === "migrate" || !current.value) selected.value = result.at(-1)?.id ?? ""
    if (op !== "list")
      notice.value = (
        {
          add: "已另存为新预设",
          remove: "已删除预设",
          rename: "已重命名",
          replace: "已更新预设",
          migrate: "已保留旧版预设",
        } as Record<string, string>
      )[op]
    name.value = ""
  } catch (e) {
    error.value = String(e)
  } finally {
    busy.value = false
    confirm.value = ""
  }
}
function load() {
  if (!current.value) return
  emit("apply", current.value)
  confirm.value = error.value = ""
  notice.value = "已载入「" + current.value.name + "」。数据集和模型需单独选择。"
}
function reset(quick: boolean) {
  confirm.value = error.value = ""
  emit("reset", quick)
  notice.value = quick ? "已切换为快速测试参数" : "已恢复常规训练参数"
}
onMounted(async () => {
  const key = "chessalpha.training.v2/" + props.variant + "/" + props.kind
  let old
  try {
    old = JSON.parse(localStorage.getItem(key) ?? "null")
  } catch {}
  await update("list")
  if (old?.fields) {
    await update("migrate", old)
    if (!error.value)
      try {
        localStorage.removeItem(key)
      } catch {}
  }
})
</script>
<template>
  <div class="presets">
    <div class="line">
      <strong>我的预设 · {{ items.length }}</strong>
      <button id="quick-preset" @click="reset(true)">快速测试</button>
      <button @click="reset(false)"><RotateCcw />恢复常规参数</button>
    </div>
    <div class="line">
      <select
        id="preset-list"
        aria-label="选择预设"
        :disabled="busy || !items.length"
        v-model="selected"
        @change="confirm = notice = error = ''"
      >
        <option v-if="!items.length" value="">暂无预设</option>
        <option v-for="p in items" :value="p.id" :key="p.id">{{ p.name }}</option>
      </select>
      <button id="load-preset" :disabled="busy || !current" @click="load">载入</button>
      <button id="replace-preset" :disabled="busy || !current || invalid" @click="confirm = 'replace'">
        覆盖
      </button>
      <button id="delete-preset" :disabled="busy || !current" @click="confirm = 'remove'">
        <Trash2 />删除
      </button>
    </div>
    <div class="line">
      <input
        v-model="name"
        id="preset-name"
        maxlength="60"
        placeholder="填写新名称，例如 8 线程长训"
        @keydown.enter.prevent="name.trim() && !invalid && update('add')"
      />
      <button id="save-preset" :disabled="busy || invalid || !name.trim()" @click="update('add')">
        <Save />另存为新预设
      </button>
      <button id="rename-preset" :disabled="busy || !current || !name.trim()" @click="update('rename')">
        <Pencil />重命名
      </button>
    </div>
    <div class="line" v-if="confirm">
      <span>确认{{ confirm === "remove" ? "删除" : "用当前参数覆盖" }}「{{ current?.name }}」？</span>
      <button @click="confirm = ''">取消</button
      ><button id="preset-confirm" @click="update(confirm)" :disabled="busy">确认</button>
    </div>
    <small v-if="error || notice" :class="{ err: error }">{{ error || notice }}</small>
  </div>
</template>
<style scoped>
.presets {
  display: grid;
  gap: 9px;
  background: #f2f7f4;
  border-radius: 10px;
  padding: 12px;
}
.line {
  display: flex;
  gap: 8px;
  align-items: center;
  min-width: 0;
}
.line input,
.line select,
.line strong,
.line span {
  flex: 1;
  min-width: 0;
  overflow-wrap: anywhere;
}
.line button {
  font-size: 13px;
  padding: 7px 10px;
}
.presets .err {
  color: #9f3825;
}
</style>
