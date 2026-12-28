<script setup lang="ts">
import { ref } from "vue"
import { Download, FolderOpen } from "lucide-vue-next"
import type { Variant } from "./model"

const props = defineProps<{
  variant: Variant
  modelKey: string
  canExportMoves?: boolean
  rpc: <T>(action: string, params: object) => Promise<T>
}>()
const path = ref("")
const error = ref("")
const busy = ref(false)
async function run(open = false, includeMoves = false) {
  if (busy.value) return
  busy.value = true
  error.value = ""
  try {
    if (open) await props.rpc("training.open_exports", { variant: props.variant })
    else {
      const result = await props.rpc<{ path: string }>("training.export", {
        variant: props.variant, key: props.modelKey, include_moves_left: includeMoves,
      })
      path.value = result.path
    }
  } catch (e) {
    error.value = String(e)
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <button class="export-model" :disabled="busy" @click="run()">
    <Download />{{ busy ? "处理中…" : "导出模型" }}
  </button>
  <button v-if="canExportMoves" class="export-moves" :disabled="busy" @click="run(false, true)"
    title="从训练权重重新导出，可将新文件导入模型管理使用，原版本保留">
    <Download />导出含剩余步数的 ONNX
  </button>
  <div v-if="path" class="export-result" role="status">
    <div>已导出推理文件<div class="export-path">{{ path }}</div></div>
    <button :disabled="busy" @click="run(true)"><FolderOpen />打开文件夹</button>
  </div>
  <small v-if="error" class="error" role="alert">{{ error }}</small>
</template>

<style scoped>
.export-result {
  flex: 1 0 100%;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  font-size: 13px;
  color: var(--green);
}
.export-path {
  user-select: text;
  overflow-wrap: anywhere;
  color: #435d56;
  margin-top: 4px;
}
.export-result button { flex-shrink: 0; }
.error { color: #ac3f30; }
</style>
