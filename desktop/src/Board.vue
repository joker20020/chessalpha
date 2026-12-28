<script setup lang="ts">
import { computed, ref, watch } from "vue"
import type { Snapshot } from "./model"

const props = defineProps<{
  game: Pick<Snapshot, "variant" | "fen" | "legal_moves" | "last_move"> & { version?: number }
  flipped: boolean
  locked: boolean
}>()
const emit = defineEmits<{ play: [string] }>()
const selected = ref("")
const promotions = ref<string[]>([])
const xq = computed(() => props.game.variant === "xiangqi")
const names: Record<string, string> = {
  K: "帅",
  A: "仕",
  B: "相",
  N: "马",
  C: "炮",
  R: "车",
  P: "兵",
  k: "将",
  a: "士",
  b: "象",
  n: "馬",
  c: "砲",
  r: "車",
  p: "卒",
}
const glyphs: Record<string, string> = { k: "♚", q: "♛", r: "♜", b: "♝", n: "♞", p: "♟" }
watch(
  () => [props.game.version, props.flipped],
  () => {
    selected.value = ""
    promotions.value = []
  },
)
const squares = computed(() => {
  const width = xq.value ? 9 : 8,
    height = xq.value ? 10 : 8,
    unit = xq.value ? 64 : 76
  return props.game.fen
    .split(" ")[0]!
    .split("/")
    .flatMap((row, y) =>
      [...row.replace(/[1-9]/g, (n) => " ".repeat(+n))].map((piece, x) => {
        const a = props.flipped ? width - 1 - x : x,
          b = props.flipped ? height - 1 - y : y
        return {
          name: String.fromCharCode(97 + x) + (height - y - (xq.value ? 1 : 0)),
          x: (xq.value ? 54 : 56) + a * unit,
          y: (xq.value ? 54 : 56) + b * unit,
          light: (x + y) % 2 === 0,
          white: piece === piece.toUpperCase(),
          piece: piece.trim(),
        }
      }),
    )
})
const targets = computed(() =>
  !selected.value
    ? []
    : props.game.legal_moves.filter((m) => m.startsWith(selected.value)).map((m) => m.slice(2, 4)),
)
const last = computed(() => [props.game.last_move.slice(0, 2), props.game.last_move.slice(2, 4)])
const marks = [
  [1, 2],
  [7, 2],
  [1, 7],
  [7, 7],
  ...[0, 2, 4, 6, 8].flatMap((x) => [
    [x, 3],
    [x, 6],
  ]),
]
function click(name: string) {
  if (props.locked) return
  if (targets.value.includes(name)) {
    const moves = props.game.legal_moves.filter((m) => m.startsWith(selected.value + name))
    if (moves.length > 1) promotions.value = moves
    else emit("play", moves[0]!)
    selected.value = ""
  } else
    selected.value =
      props.game.legal_moves.some((m) => m.startsWith(name)) && name !== selected.value ? name : ""
}
</script>

<template>
  <div class="board" :class="{ western: !xq }">
    <svg
      :viewBox="xq ? '0 0 620 684' : '0 0 644 644'"
      role="group"
      :aria-label="xq ? '中国象棋棋盘' : '国际象棋棋盘'"
    >
      <defs>
        <linearGradient id="wood" x1="0" y1="0" x2=".9" y2="1">
          <stop stop-color="#f1cf97" />
          <stop offset=".56" stop-color="#e9bd7e" />
          <stop offset="1" stop-color="#daaa6c" />
        </linearGradient>
        <radialGradient id="disk" cx=".33" cy=".2" r=".9">
          <stop stop-color="#fff0c9" />
          <stop offset=".84" stop-color="#f6d398" />
          <stop offset="1" stop-color="#d49e59" />
        </radialGradient>
        <pattern id="grain" width="140" height="53" patternUnits="userSpaceOnUse">
          <path
            v-for="i in 13"
            :key="i"
            :d="'M0 ' + i * 4 + ' q 35 ' + ((i % 5) - 2) + ' 70 0 t 70 0'"
            fill="none"
            stroke="#995d26"
            :opacity="(i % 3) * 0.045"
          />
        </pattern>
      </defs>
      <g v-if="xq">
        <rect width="620" height="684" rx="13" fill="url(#wood)" />
        <rect width="620" height="684" rx="13" fill="url(#grain)" />
        <g stroke="#85532e" fill="none" stroke-width="1.6">
          <rect x="48" y="48" width="524" height="588" stroke-width="3" />
          <path v-for="i in 10" :key="i" :d="'M54 ' + (54 + 64 * (i - 1)) + 'h512'" />
          <path v-for="i in 9" :key="'v' + i" :d="'M' + (54 + 64 * (i - 1)) + ' 54v256m0 64v256'" />
          <path
            d="M54 310v64 M566 310v64 M246 54l128 128 M374 54l-128 128 M246 502l128 128 M374 502l-128 128"
          />
          <g
            v-for="([x, y], i) in marks"
            :key="'m' + i"
            :transform="'translate(' + (54 + x * 64) + ' ' + (54 + y * 64) + ')'"
          >
            <path v-if="x > 0" d="M-5 -14V-5H-14M-5 14V5H-14" />
            <path v-if="x < 8" d="M5 -14V-5H14M5 14V5H14" />
          </g>
        </g>
        <g fill="#8a552d" class="river" text-anchor="middle">
          <text x="182" y="354">楚　河</text>
          <text x="438" y="354">漢　界</text>
        </g>
        <text
          v-for="i in 9"
          :key="'f' + i"
          :x="54 + 64 * (i - 1)"
          y="676"
          font-size="13"
          text-anchor="middle"
          fill="#744729"
        >
          {{ String.fromCharCode(flipped ? 106 - i : 96 + i) }}
        </text>
        <text v-for="i in 10" :key="'r' + i" x="10" :y="59 + 64 * (i - 1)" font-size="13" fill="#744729">
          {{ flipped ? i - 1 : 10 - i }}
        </text>
      </g>
      <g v-else>
        <rect width="644" height="644" rx="12" fill="#244b41" />
        <g v-for="c in squares" :key="c.name" fill="#f3eddd" font-size="13">
          <rect
            :x="c.x - 38"
            :y="c.y - 38"
            width="76"
            height="76"
            :fill="c.light ? '#ede5cf' : '#78a18a'"
          />
          <text v-if="c.x === 56" x="5" :y="c.y + 4">{{ c.name[1] }}</text>
          <text v-if="c.y === 588" :x="c.x - 4" y="640">{{ c.name[0] }}</text>
        </g>
      </g>
      <g
        v-for="s in squares"
        :key="s.name"
        :data-square="s.name"
        :transform="'translate(' + s.x + ' ' + s.y + ')'"
        :class="{ pick: !locked && (s.piece || targets.includes(s.name)) }"
        :aria-label="s.name + ' ' + s.piece"
        @click="click(s.name)"
      >
        <rect
          :x="xq ? -32 : -38"
          :y="xq ? -32 : -38"
          :width="xq ? 64 : 76"
          :height="xq ? 64 : 76"
          :fill="selected === s.name ? '#e2ae28aa' : last.includes(s.name) ? '#ffe65388' : 'transparent'"
          :rx="xq ? 7 : 0"
        />
        <g v-if="s.piece && xq" :color="s.white ? '#ac3225' : '#233a38'">
          <circle cy="3" r="28" fill="#774220" />
          <circle cy="1" r="27.8" fill="#c78f4c" stroke="#885c34" />
          <circle cy="-1" r="27" fill="url(#disk)" stroke="#ffe4ac" />
          <circle cy="-1" r="23.8" fill="none" stroke="currentColor" stroke-width="1.7" />
          <text text-anchor="middle" y="10" fill="currentColor" class="stone">{{ names[s.piece] }}</text>
        </g>
        <text
          v-else-if="s.piece"
          text-anchor="middle"
          y="21"
          font-family="Segoe UI Symbol, DejaVu Sans"
          font-size="63"
          :fill="s.white ? '#fffaf0' : '#183733'"
          stroke="#173631"
          :stroke-width="s.white ? 1.5 : 0.45"
        >
          {{ glyphs[s.piece.toLowerCase()] }}
        </text>
        <circle
          v-if="targets.includes(s.name)"
          :r="s.piece ? 30 : 9"
          :fill="s.piece ? 'none' : '#17634b'"
          stroke="#17634b"
          stroke-width="3"
          opacity=".8"
        />
        <circle v-if="selected === s.name" r="31" fill="none" stroke="#125744" stroke-width="3" />
      </g>
    </svg>
    <div v-if="promotions.length" class="promotion">
      <span>升变为</span
      ><button v-for="m in promotions" :key="m" @click="emit('play', m)">{{ glyphs[m[4]!] }}</button>
      <button @click="promotions = []">取消</button>
    </div>
  </div>
</template>
