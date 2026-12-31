<script setup lang="ts">
import { computed, ref, watch } from "vue"
import { Star, Trash2, Pencil, RotateCcw, ArrowRight, Search } from "lucide-vue-next"
import type { RecordItem } from "./model"
const props = defineProps<{
  records: RecordItem[]
  trash: boolean
  current: number | null
  busy: boolean
}>()
const emit = defineEmits<{ open: [number]; refresh: [boolean]; exchange: []; manage: [object] }>()
const query = ref(""),
  variant = ref(""),
  result = ref(""),
  fav = ref(false),
  page = ref(0)
const editing = ref<number>(),
  title = ref(""),
  note = ref(""),
  checked = ref<number[]>([]),
  confirm = ref<number[]>([])
import { variants } from "./model"
const outcomes: Record<string, string> = {
  "1-0": "先手胜",
  "0-1": "后手胜",
  "1/2-1/2": "和棋",
  "*": "未结束",
}
const found = computed(() =>
  props.records.filter(
    (r) =>
      (!variant.value || variant.value === r.variant) &&
      (!result.value || result.value === r.result) &&
      (!fav.value || r.favorite) &&
      (r.title + " " + r.note).toLowerCase().includes(query.value.trim().toLowerCase()),
  ),
)
const rows = computed(() => found.value.slice(page.value * 12, page.value * 12 + 12))
watch([query, variant, result, fav, () => props.trash], () => {
  page.value = 0
  checked.value = []
  confirm.value = []
  editing.value = undefined
})
watch(
  () => props.records,
  () => {
    page.value = Math.min(page.value, Math.max(0, Math.ceil(found.value.length / 12) - 1))
    checked.value = []
    confirm.value = []
    editing.value = undefined
  },
)
function edit(r: RecordItem) {
  editing.value = r.id
  title.value = r.title
  note.value = r.note
}
function manage(op: string, ids: number[]) {
  emit("manage", { op, ids, title: title.value, note: note.value, confirm: op === "purge" })
}
function toggle() {
  if (rows.value.every((r) => checked.value.includes(r.id)))
    checked.value = checked.value.filter((id) => !rows.value.some((r) => r.id === id))
  else checked.value = [...new Set([...checked.value, ...rows.value.map((r) => r.id)])]
}
</script>

<template>
  <section class="books">
    <div class="row">
      <div class="bar">
        <button :class="{ on: !trash }" @click="emit('refresh', false)">全部棋谱</button>
        <button id="library-trash" :class="{ on: trash }" @click="emit('refresh', true)">
          <Trash2 />回收站
        </button>
      </div>
      <button id="exchange" @click="emit('exchange')">导入 / 导出当前棋谱 JSON</button>
    </div>
    <div class="bar filters">
      <Search /><input v-model="query" type="search" id="record-query" placeholder="搜索名称或备注" />
      <select v-model="variant" aria-label="棋种">
        <option value="">全部棋种</option>
        <option v-for="(label, v) in variants" :key="v" :value="v">{{ label }}</option>
      </select>
      <select v-model="result" aria-label="结果">
        <option value="">全部结果</option>
        <option v-for="(label, v) in outcomes" :key="v" :value="v">{{ label }}</option>
      </select>
      <button :class="{ on: fav }" @click="fav = !fav"><Star />收藏</button>
    </div>
    <div v-if="confirm.length" class="warn">
      永久删除这 {{ confirm.length }} 份棋谱以及全部分支和分析？无法撤销。
      <button @click="confirm = []">取消</button
      ><button class="danger" @click="manage('purge', confirm)" :disabled="busy">确认删除</button>
    </div>
    <div v-else class="bar">
      <small>{{ found.length }} 份 · 已选 {{ checked.length }}</small
      ><button v-if="rows.length" @click="toggle">切换本页全选</button>
      <template v-if="checked.length && !busy">
        <button v-if="!trash" @click="manage('star', checked)">收藏</button>
        <button @click="manage(trash ? 'restore' : 'trash', checked)">
          {{ trash ? "恢复" : "移入回收站" }}
        </button>
        <button v-if="trash" class="danger" @click="confirm = [...checked]">永久删除</button></template
      >
    </div>
    <small v-if="trash">回收站内的棋谱不参与训练。恢复后可重新打开。</small>
    <div v-if="!rows.length" class="book-empty">
      <strong>{{ records.length ? "未找到匹配的棋谱" : trash ? "回收站为空" : "还没有保存的棋谱" }}</strong>
      <small v-if="!records.length && !trash">在棋盘的「着法记录」中点击「保存」，或导入棋谱 JSON。</small>
    </div>
    <article v-for="r in rows" :key="r.id">
      <div class="bar">
        <input type="checkbox" v-model="checked" :value="r.id" :aria-label="'选择 ' + r.title" />
        <button class="record" :disabled="trash" @click="emit('open', r.id)">
          <span
            ><b v-if="current === r.id">当前 · </b>{{ r.title
            }}<small
              >{{ variants[r.variant] }} · {{ r.nodes }} 个着法 · {{ outcomes[r.result] }} ·
              {{ r.updated }}</small
            >
            <small v-if="r.note">{{ r.note }}</small></span
          ><ArrowRight v-if="!trash" />
        </button>
        <button v-if="trash" class="restore-record" :disabled="busy" @click="manage('restore', [r.id])">
          <RotateCcw />恢复
        </button>
        <template v-else>
          <button
            class="star-record"
            :aria-pressed="!!r.favorite"
            :disabled="busy"
            title="收藏或取消收藏"
            @click="manage(r.favorite ? 'unstar' : 'star', [r.id])"
          >
            <Star :fill="r.favorite ? '#e5ac38' : 'none'" />
          </button>
          <button class="edit-record" :disabled="busy" title="名称与备注" @click="edit(r)">
            <Pencil />
          </button>
          <button
            class="trash-record"
            :disabled="busy"
            title="移入回收站"
            @click="manage('trash', [r.id])"
          >
            <Trash2 /></button
        ></template>
      </div>
      <div v-if="editing === r.id" class="edit">
        <input id="record-name" v-model="title" aria-label="名称" maxlength="80" /><textarea
          id="record-note"
          v-model="note"
          placeholder="记录开局、关键着法或复盘心得"
          maxlength="500"
        />
        <div class="bar">
          <button @click="editing = undefined">取消</button
          ><button
            id="record-edit-save"
            class="on"
            :disabled="!title.trim() || busy"
            @click="manage('edit', [r.id])"
          >
            保存修改
          </button>
        </div>
      </div>
    </article>
    <div class="row" v-if="found.length > 12">
      <button :disabled="!page" @click="page--">上一页</button>{{ page + 1 }} /
      {{ Math.ceil(found.length / 12)
      }}<button :disabled="(page + 1) * 12 >= found.length" @click="page++">下一页</button>
    </div>
  </section>
</template>
<style scoped>
.book-empty { display: grid; justify-items: center; gap: 7px; padding: 40px 0; }
@media (max-width: 800px) { .books .bar { flex-wrap: wrap; } .books .filters input { flex-basis: 150px; } }
.books,
.edit {
  display: grid;
  gap: 10px;
  min-width: 0;
}
.bar {
  display: flex;
  align-items: center;
  gap: 7px;
}
.books button {
  white-space: nowrap;
  font-size: 13px;
  padding: 7px 10px;
}
.books .record {
  flex: 1;
  min-width: 0;
  white-space: normal;
  border: 0;
  overflow-wrap: anywhere;
}
.record b {
  color: var(--green);
}
.books small {
  color: #60766c;
}
.filters input {
  min-width: 0;
  flex: 1;
}
.books select {
  width: auto;
}
.books input[type="checkbox"] {
  width: 16px;
  height: 16px;
  accent-color: var(--green);
}
.books article {
  border-top: 1px solid var(--border);
  padding-top: 7px;
}
.books .on,
.books .on:hover {
  background: var(--green);
  color: white;
}
.warn,
.edit {
  padding: 10px;
  background: #f1f6f3;
  border-radius: 9px;
}
.warn,
.danger {
  color: #a43b31;
}
</style>
