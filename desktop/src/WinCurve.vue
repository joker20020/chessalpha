<script setup lang="ts">
import { computed, ref, watch } from "vue"
import { ChartNoAxesCombined } from "lucide-vue-next"
import type { MoveReview } from "./model"

const props = defineProps<{
  rows: MoveReview[]
  length: number
  cursor: number
  side: string
  label: string
  failed: boolean
}>()
const emit = defineEmits<{ jump: [ply: number] }>()
const hover = ref<number>()
watch(() => [props.cursor, props.length], () => { hover.value = undefined })
const focus = computed(() => hover.value ?? props.cursor)
const values = computed(() => props.rows.length
  ? [props.rows[0]!.before, ...props.rows.map(row => row.win)] : [])
const value = computed(() => values.value[focus.value])
const delta = computed(() => {
  const previous = values.value[focus.value - 1]
  if (previous === undefined || value.value === undefined) return undefined
  const d = value.value - previous
  return d
})
const x = (i: number) => i * 100 / props.length
const points = computed(() => values.value.map((v, i) => x(i) + "," + (100 - v)).join(" "))
function index(event: MouseEvent) {
  const box = (event.currentTarget as HTMLElement).getBoundingClientRect()
  const ratio = Math.min(1, Math.max(0, (event.clientX - box.left) / box.width))
  return Math.round(ratio * props.length)
}
function jump(ply: number) {
  if (ply !== props.cursor && ply >= 0 && ply <= props.length) emit("jump", ply)
}
</script>

<template>
  <div class="win-curve">
    <div class="caption" :title="label + ' · Alpha-Beta 按局面分估算胜率，和棋计 50%。变化量单位为百分点。'">
      <ChartNoAxesCombined />{{ side }}估算胜率
      <strong>{{ value === undefined ? "—" : value.toFixed(1) + "%" }}</strong>
      <span v-if="delta !== undefined" class="delta" :class="{ down: delta < 0 }">{{
        delta ? (delta > 0 ? "+" : "") + delta.toFixed(1) + " 个百分点" : "持平"
      }}</span>
      <span class="step">{{ failed ? "评估失败" : value === undefined ? `复盘 ${rows.length}/${length}` : focus ? '第 ' + focus + ' 手' : '开局' }}</span>
    </div>
    <div class="plot" tabindex="0" role="slider" :aria-label="side + '估算胜率，左右键回看着法'"
      :aria-valuenow="cursor" :aria-valuemin="0" :aria-valuemax="length"
      @mousemove="hover = index($event)" @mouseleave="hover = undefined"
      @click="jump(index($event))" @keydown.left.prevent="jump(cursor - 1)"
      @keydown.right.prevent="jump(cursor + 1)" @keydown.home.prevent="jump(0)"
      @keydown.end.prevent="jump(length)">
      <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
        <defs>
          <linearGradient id="win-fill" x2="0" y2="1">
            <stop stop-color="#389a71" stop-opacity=".24" />
            <stop offset="1" stop-color="#389a71" stop-opacity=".03" />
          </linearGradient>
        </defs>
        <line x2="100" y1="50" y2="50" stroke="#b4c8bf" stroke-dasharray="3 4" />
        <template v-if="points">
          <polygon :points="'0,100 ' + points + ' ' + x(rows.length) + ',100'" fill="url(#win-fill)" />
          <polyline :points="points" stroke="#187253" stroke-width="2" stroke-linejoin="round" fill="none" />
        </template>
      </svg>
      <template v-for="(row, i) in rows" :key="i">
        <span v-if="row.grade === 'blunder'" class="blunder-dot"
          :style="{left: x(i + 1) + '%', top: (100 - row.win) + '%'}" />
      </template>
      <div class="guide" :style="{left: x(focus) + '%'}">
        <span v-if="value !== undefined" :style="{top: (100 - value) + '%'}"></span>
      </div>
    </div>
  </div>
</template>

<style scoped>
.win-curve {
  margin-top: 8px;
  font-size: 12px;
  font-variant-numeric: tabular-nums;
}
.caption {
  display: flex;
  align-items: center;
  gap: 6px;
  color: #425e54;
  white-space: nowrap;
}
.caption svg, strong { color: var(--green) }
strong { font-size: 15px }
.delta { color: var(--green) }
.down { color: #ad4030 }
.step { margin-left: auto; color: var(--muted) }
.plot {
  position: relative;
  height: clamp(36px, 6.5vh, 80px);
  margin: 8px 5px 3px 32px;
  cursor: crosshair;
  background: #f6f9f7;
  border-radius: 4px;
}
.plot::before {
  content: "50%";
  position: absolute;
  top: 50%;
  right: calc(100% + 6px);
  transform: translateY(-50%);
  font-size: 10px;
  color: var(--muted);
}
.plot svg { display: block; width: 100%; height: 100%; overflow: visible }
.plot svg * { vector-effect: non-scaling-stroke }
.blunder-dot {
  position: absolute;
  transform: translate(-50%, -50%);
  width: 7px;
  height: 7px;
  border-radius: 50%;
  border: 1px solid white;
  background: #ce483a;
}
.guide {
  position: absolute;
  top: 0;
  bottom: 0;
  width: 1px;
  background: #18725375;
  pointer-events: none;
}
.guide span {
  position: absolute;
  width: 10px;
  height: 10px;
  border: 2px solid white;
  border-radius: 50%;
  transform: translate(-50%, -50%);
  background: var(--green);
  box-shadow: 0 1px 3px #17312544;
}
@media (max-height: 800px) {
  .plot { height: 34px }
  .win-curve { margin-top: 4px }
}
</style>
