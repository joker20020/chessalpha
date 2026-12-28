<script setup lang="ts">
import { computed, onMounted, ref, watch } from "vue"
import { CheckCircle2, HardDrive, RefreshCw, Trash2 } from "lucide-vue-next"
import type { Variant } from "./model"

const entries = {
  temporary: ["日志和中间文件", "已完成任务的运行日志、临时训练分片和已入库的自博弈副本。"],
  snapshots: ["历史快照", "删除已完成任务的分步快照，保留各轮最终检查点。"],
  checkpoints: ["最终检查点", "删除已完成任务的 train.pt，无法再从这些文件导出或续训。已发布模型保留。"],
  models: ["过期候选模型", "按已完成自博弈任务的保留设置永久删除旧版本。旧任务默认留最近 2 个、每 10 轮和最佳评测版本。已选用、命名或被引用的模型受保护。"],
  labels: ["教师评分缓存", "已生成的数据集保留。再次标注时需要重新搜索。"],
  replays: ["历史自博弈回放", "保留最近一批和未完成任务所需的回放。清理后无法再用旧轮次训练。"],
  trash: ["清空回收站", "永久删除回收站内可清理的模型、数据集和已完成任务，无法恢复。"],
}
type Group = keyof typeof entries
type Preview = {
  total: number
  protected: number
  tokens: Record<Group, string>
  groups: Record<Group, { bytes: number; count: number }>
}
type Result = { removed: number; failed: number }
const props = defineProps<{
  variant: Variant
  locked: boolean
  rpc: <T>(action: string, params: object) => Promise<T>
}>()
const emit = defineEmits<{ cleaned: [clearedReplay: boolean] }>()
const keys = Object.keys(entries) as Group[]
const view = ref<Preview>()
const selected = ref<Group[]>([])
const busy = ref(false)
const confirm = ref(false)
const error = ref("")
const result = ref<Result>()
const total = computed(() => selected.value.reduce((n, key) => n + (view.value?.groups[key].bytes ?? 0), 0))
const available = computed(() => keys.reduce((n, key) => n + (view.value?.groups[key].bytes ?? 0), 0))
const percent = computed(() => view.value?.total ? total.value / view.value.total * 100 : 0)
function size(bytes: number) {
  if (bytes < 1024) return bytes + " B"
  const power = Math.min(4, Math.floor(Math.log2(bytes) / 10))
  return (bytes / 1024 ** power).toFixed(1) + " " + ["B", "KiB", "MiB", "GiB", "TiB"][power]
}
async function refresh() {
  busy.value = true
  confirm.value = false
  error.value = ""
  try {
    const next = await props.rpc<Preview>("training.storage", { variant: props.variant })
    view.value = next
    selected.value = keys.filter(k => (k === "temporary" || k === "snapshots") && next.groups[k].count)
  } catch (e) {
    view.value = undefined
    error.value = String(e)
  } finally {
    busy.value = false
  }
}
async function clean() {
  if (!view.value || !confirm.value || !selected.value.length || props.locked || busy.value) return
  busy.value = true
  error.value = ""
  try {
    result.value = await props.rpc<Result>("training.cleanup", {
      variant: props.variant, groups: [...selected.value], tokens: { ...view.value.tokens }, confirm: true,
    })
    emit("cleaned", selected.value.includes("replays") || selected.value.includes("trash"))
    await refresh()
  } catch (e) {
    error.value = String(e)
    confirm.value = false
  } finally {
    busy.value = false
  }
}
watch(() => props.locked, () => { confirm.value = false })
onMounted(refresh)
</script>

<template>
  <section id="storage-cleanup">
    <div class="row">
      <h3><HardDrive />{{ variant === 'xiangqi' ? '中国象棋' : '国际象棋' }}存储清理</h3>
      <button :disabled="busy" @click="result = undefined; refresh()"><RefreshCw />重新扫描</button>
    </div>
    <p v-if="error" role="alert">{{ error }}</p>
    <p v-if="result" id="cleanup-result" role="status"><CheckCircle2 />已清理 {{ size(result.removed) }}
      <span v-if="result.failed"> · {{ result.failed }} 项未能清理，请关闭占用文件后重新扫描。</span>
    </p>
    <template v-if="view">
      <div class="usage">
        <div class="row">
          <span>本棋种训练文件 <b>{{ size(view.total) }}</b></span>
          <span>可清理 <b>{{ size(available) }}</b></span>
        </div>
        <div class="track"><div :style="{width: percent + '%'}" /></div>
        <small>保留棋谱库、在用模型、未回收的数据集和任务记录。{{ view.protected ? '已保护 ' + view.protected + ' 个未完成任务。' : '' }}</small>
      </div>
      <template v-if="!confirm">
        <div class="choices">
          <label v-for="key in keys" :key="key" :class="{ picked: selected.includes(key), emptyGroup: !view.groups[key].count }">
            <input type="checkbox" :id="'cleanup-' + key" v-model="selected" :value="key"
              :disabled="busy || !view.groups[key].count" @change="result = undefined" />
            <span>
              <b>{{ entries[key][0] }}</b>
              <small>{{ entries[key][1] }}</small>
            </span>
            <span class="amount">{{ size(view.groups[key].bytes) }}
              <small v-if="view.groups[key].count">{{ view.groups[key].count }} {{ key === "trash" ? "项" : key === "models" ? "个模型" : "个文件" }}</small>
            </span>
          </label>
        </div>
        <small v-if="locked">训练、导入或安装期间仅可查看，请在任务结束后重新扫描。</small>
        <div class="row">
          <span>预计释放 <strong id="cleanup-size">{{ size(total) }}</strong></span>
          <button id="cleanup-start" class="primary" :disabled="busy || locked || !selected.length"
            @click="confirm = true; result = undefined"><Trash2 />一键清理</button>
        </div>
      </template>
      <template v-else>
        <div class="warning" role="alert">
          <b>永久删除以下 {{ selected.length }} 类文件，预计释放 {{ size(total) }}？</b>
          <ul><li v-for="k in selected" :key="k">{{ entries[k][0] }} · {{ size(view.groups[k].bytes) }}</li></ul>
          <p>清理后无法撤销。{{ selected.includes("trash") ? "已勾选清空回收站，其中的模型和数据集也会永久删除。" : "未勾选的文件将保留。" }}</p>
        </div>
        <div class="row">
          <button id="cleanup-cancel" :disabled="busy" @click="confirm = false">取消</button>
          <button id="cleanup-confirm" :disabled="busy || locked" @click="clean">{{ busy ? "正在清理…" : "确认清理" }}</button>
        </div>
      </template>
    </template>
    <p v-else-if="busy" role="status">正在统计文件占用…</p>
  </section>
</template>

<style scoped>
section { display: grid; gap: 12px; font-size: 13px; font-variant-numeric: tabular-nums }
.usage { background: #eff6f1; border-radius: 10px; padding: 13px 16px }
.track { height: 7px; margin: 10px 0 7px; background: #d4e3dc; border-radius: 5px; overflow: hidden }
.track div { background: #23835f; height: 100%; transition: width .18s }
.choices { border: 1px solid var(--border); border-radius: 12px; overflow: hidden }
label { display: grid; grid-template-columns: 18px 1fr auto; align-items: center; padding: 10px 14px; gap: 12px; cursor: pointer }
label + label { border-top: 1px solid var(--border) }
.picked { background: #f3faf6 }
.emptyGroup { cursor: default; color: #71807b }
input { width: 16px; height: 16px; margin: 0 }
.amount { min-width: 80px; text-align: right; font-weight: 600 }
small { display: block; color: #61756e; margin-top: 3px; font: 12px/1.5 "Microsoft YaHei UI", sans-serif }
strong { font-size: 17px; color: var(--green) }
#cleanup-result { display: flex; align-items: center; gap: 7px; color: var(--green) }
.warning, [role=alert] { color: #983b2b; background: #fff4ef; border-radius: 10px; padding: 16px; line-height: 1.65 }
#cleanup-confirm { color: white; background: #a83928; border-color: #a83928 }
</style>
