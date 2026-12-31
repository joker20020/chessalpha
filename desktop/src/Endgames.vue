<script setup lang="ts">
import { computed, onMounted, ref, watch } from "vue"
import { ArrowRight } from "lucide-vue-next"
import Board from "./Board.vue"
import { puzzles, type Ending } from "./endgames"
import { intersection, variants, sidesFor, type Snapshot, type Variant } from "./model"

const props = defineProps<{ game: Snapshot; rpc: <T>(action: string, params: object) => Promise<T> }>()
const emit = defineEmits<{ open: [v: Variant, e: Ending]; training: [] }>()
const v = ref<Variant>(props.game.variant)
const tab = ref("入门题库"),
  index = ref(0),
  fen = ref(""),
  error = ref("")
const sources = ref<{ id: string; name: string; endings: number }[]>([])
const key = ref(""),
  live = ref<Ending[]>([]),
  custom = ref<Ending>()
const entries = computed(() => (tab.value === "入门题库" ? puzzles[v.value] : live.value))
const current = computed(() => (tab.value === "自定义" ? custom.value : entries.value[index.value]))
const black = computed(() => current.value?.fen.split(" ")[1] === "b")
const preview = computed(() => ({
  ...props.game,
  variant: v.value,
  fen: current.value!.fen,
  legal_moves: [],
  last_move: "",
  in_check: false,
  turn: black.value ? ("b" as const) : ("w" as const),
}))
function chooseTab(name:string) {
  tab.value = name
  index.value = 0
  error.value = ""
}
async function load() {
  const variant = v.value
  error.value = ""
  live.value = []
  index.value = 0
  if (!key.value) return
  try {
    const dataset = key.value
    const list = await props.rpc<{ fen: string; number: number; ply: number; pieces: number }[]>(
      "training.endings",
      { variant, dataset },
    )
    if (dataset === key.value && variant === v.value)
      live.value = list.map((d) => ({
        fen: d.fen,
        title: "实战第 " + d.number + " 局",
        goal: "第 " + (d.ply + 1) + " 手起 · " + d.pieces + " 子",
      }))
  } catch (e) {
    error.value = String(e)
  }
}
async function change() {
  const variant = v.value
  index.value = 0
  custom.value = undefined
  fen.value = ""
  error.value = ""
  live.value = []
  key.value = ""
  sources.value = []
  if (intersection(variant)) {
    if (tab.value === "实战残局") chooseTab("入门题库")
    return
  }
  try {
    const s = await props.rpc<{ datasets: typeof sources.value }>("training.status", { variant })
    if (v.value !== variant) return
    sources.value = s.datasets.filter((d) => d.endings > 0)
    key.value = sources.value[0]?.id ?? ""
    await load()
  } catch (e) {
    error.value = String(e)
  }
}
async function check() {
  error.value = ""
  const start = fen.value.trim(),
    variant = v.value
  try {
    const pos = await props.rpc<Snapshot>("endgame.check", { variant, start })
    if (start === fen.value.trim() && variant === v.value)
      custom.value = { title: "自定义残局", goal: "自由练习", fen: pos.fen }
  } catch {
    error.value = "局面无效或已终局，请检查棋种和局面编码。"
  }
}
onMounted(change)
watch(v, change)
</script>

<template>
  <div class="endgames">
    <div class="row">
      <div class="switch">
        <button
          v-for="name in (intersection(v) ? ['入门题库', '自定义'] : ['入门题库', '实战残局', '自定义'])"
          :key="name"
          :class="{ active: tab === name }"
          @click="chooseTab(name)"
        >
          {{ name }}
        </button>
      </div>
      <select v-model="v" aria-label="残局棋种">
        <option v-for="(name, key) in variants" :key="key" :value="key">{{ name }}</option>
      </select>
    </div>
    <div class="columns">
      <div>
        <template v-if="tab === '自定义'">
          <label
            >起始局面 FEN<textarea
              id="ending-fen"
              v-model="fen"
              @input="custom = undefined"
              rows="5"
              placeholder="粘贴完整 FEN，含行棋方和计数器"
            ></textarea>
          </label>
          <button id="ending-check" :disabled="!fen" @click="check">验证并预览</button>
        </template>
        <template v-else>
          <template v-if="tab === '实战残局'">
            <select v-if="sources.length" v-model="key" @change="load" aria-label="残局来源">
              <option v-for="s in sources" :value="s.id" :key="s.id">{{ s.name }}</option>
            </select>
            <p v-else>还没有可用的实战残局。可先导入有完整着法的棋谱。</p>
            <button v-if="!sources.length" @click="emit('training')">添加数据集</button>
          </template>
          <div class="list">
            <button
              v-for="(e, i) in entries"
              :key="e.fen + i"
              class="challenge"
              :class="{ chosen: i === index }"
              @click="index = i"
            >
              <strong>{{ e.title }}</strong
              ><small>{{ e.goal }}</small>
            </button>
          </div>
        </template>
        <p v-if="error" class="error">{{ error }}</p>
        <p>
          {{
            tab === "入门题库"
              ? v === "go" ? "黑先。被围住的白子只剩一气，点击交叉点提子。" : v === "gomoku" ? "横、竖或斜线连成五子即胜。" : v === "xiangqi"
                ? "将死或困毙均可取胜，步数只计算你自己的落子。"
                : "将死对方的王即可过关。注意逼和，步数只计算你自己的落子。"
              : "你执先行方，AI 陪练至终局。实战局面未必有必胜解，FEN 不含此前的重复记录。"
          }}
        </p>
      </div>
      <div class="preview">
        <template v-if="current">
          <Board :game="preview" :locked="true" :flipped="black" />
          <strong>你执{{ sidesFor(v)[Number(black)] }} · {{ current.goal }}</strong>
          <button class="primary" id="start-ending" @click="emit('open', v, current)">
            开始练习<ArrowRight />
          </button>
        </template>
        <span v-else>选择局面后在这里预览</span>
      </div>
    </div>
    <small>开始练习会替换当前棋盘，请先保存需要保留的棋谱。</small>
  </div>
</template>
<style scoped>
.endgames,
.list,
.preview,
.challenge {
  display: grid;
  gap: 12px;
}
.columns {
  display: grid;
  grid-template-columns: 1fr 300px;
  gap: 28px;
}
.columns > div {
  min-width: 0;
}
.switch {
  display: flex;
  gap: 6px;
}
.endgames .row select {
  width: 155px;
}
.active,
.active:hover {
  background: var(--green);
  color: white;
}
.list {
  max-height: 290px;
  overflow: auto;
  gap: 8px;
  margin: 10px 0;
}
.challenge {
  text-align: left;
  justify-content: stretch;
  gap: 4px;
}
.chosen {
  background: #eaf5ed;
  border-color: var(--green);
}
.preview {
  justify-items: center;
  align-content: center;
  background: #f2f5ef;
  border-radius: 14px;
  padding: 15px;
  min-height: 350px;
  --size: 246px;
}
.preview .board {
  pointer-events: none;
}
p,
small {
  font-size: 13px;
  color: var(--muted);
  line-height: 1.65;
}
p {
  margin: 12px 0;
}
.error {
  color: #ab382e;
}
</style>
