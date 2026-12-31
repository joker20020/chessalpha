<script setup lang="ts">
import { computed, ref, useId, watch } from "vue"
import ChessPiece from "./ChessPiece.vue"
import { boardCells, stones as names } from "./position"
import { intersection, size, variants, type Snapshot } from "./model"

const props = defineProps<{
  game: Pick<Snapshot, "variant" | "fen" | "legal_moves" | "last_move" | "ply" | "turn" | "life"> &
    { version?: number; in_check?: boolean }
  flipped: boolean
  locked: boolean
  editSelection?: string
}>()
const emit = defineEmits<{ play: [string]; edit: [string]; erase: [string] }>()
const editing = computed(() => props.editSelection !== undefined)
const focusSquare = ref(props.game.variant === "xiangqi" ? "e0" : "e1")
const selected = ref("")
const animate = ref(false)
const promotions = ref<string[]>([])
const id = useId()
const xq = computed(() => props.game.variant === "xiangqi")
const placement = computed(() => intersection(props.game.variant))
const n = computed(() => size(props.game.variant))
const pitch = computed(() => 580 / (n.value - 1))
const stars = computed(() => {
  const last = n.value - 1, mid = last / 2
  const dots = [3, mid, last - 3]
  return dots.flatMap(x => dots.filter(y => n.value === 19 || (x === mid) === (y === mid))
    .map(y => ({ x: 32 + pitch.value * x, y: 32 + pitch.value * y })))
})
const glyphs: Record<string, string> = { k: "♚", q: "♛", r: "♜", b: "♝", n: "♞", p: "♟" }
watch(
  [() => props.game.version, () => props.flipped],
  () => {
    selected.value = ""
    promotions.value = []
  },
)
watch(() => props.game, (now, before) => {
  if (now.fen === before.fen && now.last_move === before.last_move) return
  // A rewind or a jump in the move list should not replay an unrelated move.
  animate.value = now.variant === before.variant && now.ply === before.ply + 1 &&
    before.legal_moves.includes(now.last_move)
})
watch(() => props.flipped, () => { animate.value = false })
const squares = computed(() => {
  const width = n.value,
    height = xq.value ? 10 : width,
    unit = placement.value ? pitch.value : xq.value ? 64 : 76
  return boardCells(props.game.variant, props.game.fen).map(({ name, piece, x, y }) => ({
    name, piece,
    x: (placement.value ? 32 : xq.value ? 54 : 56) + (props.flipped ? width - 1 - x : x) * unit,
    y: (placement.value ? 32 : xq.value ? 54 : 56) + (props.flipped ? height - 1 - y : y) * unit,
    light: (x + y) % 2 === 0,
    white: piece === piece.toUpperCase(),
  }))
})
const highlighted = computed(() => props.editSelection ?? selected.value)
const targets = computed(() =>
  !selected.value
    ? []
    : props.game.legal_moves.filter((m) => m.startsWith(selected.value)).map((m) => m.slice(2, 4)),
)
const trace = computed(() => {
  const move = props.game.last_move
  if (!move || placement.value) return
  const from = squares.value.find((s) => s.name === move.slice(0, 2))
  const to = squares.value.find((s) => s.name === move.slice(2, 4))
  if (!from || !to) return
  const dx = to.x - from.x, dy = to.y - from.y
  return {
    from, to,
    angle: Math.atan2(dy, dx) * 180 / Math.PI,
    length: Math.hypot(dx, dy) - (xq.value ? 34 : 36),
    offset: { "--dx": -dx + "px", "--dy": -dy + "px" },
  }
})
const pieces = computed(() => {
  const to = trace.value?.to
  const others = squares.value.filter((s) => s.piece && s !== to)
  if (to?.piece) others.push(to)
  return others
})
const checkedKing = computed(() =>
  props.game.in_check ? (props.game.turn === "w" ? "K" : "k") : null,
)
const movable = computed(() => new Set(props.game.legal_moves.map((move) => move.slice(0, 2))))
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
function arrow(event: KeyboardEvent, name: string) {
  if (!editing.value && !placement.value) return
  const width = n.value
  const delta: Record<string, number> = { ArrowUp: -width, ArrowDown: width, ArrowLeft: -1, ArrowRight: 1 }
  if (!(event.key in delta)) return
  event.preventDefault()
  const cells = squares.value
  const i = cells.findIndex(c => c.name === name)
  const next = cells[i + delta[event.key] * (props.flipped ? -1 : 1)]
  if (!next || (cells[i].x !== next.x && cells[i].y !== next.y)) return
  const svg = (event.currentTarget as SVGGElement).ownerSVGElement
  svg?.querySelector<SVGGElement>('[data-square="' + next.name + '"]')?.focus()
}
function erase(event: Event, name: string) {
  if (!editing.value || props.locked) return
  event.preventDefault()
  emit("erase", name)
}
function click(name: string) {
  if (props.locked) return
  if (editing.value) return emit("edit", name)
  if (placement.value) {
    if (props.game.legal_moves.includes(name)) emit("play", name)
    return
  }
  if (targets.value.includes(name)) {
    const moves = props.game.legal_moves.filter((m) => m.startsWith(selected.value + name))
    if (moves.length > 1) promotions.value = moves
    else emit("play", moves[0]!)
    selected.value = ""
  } else
    selected.value = movable.value.has(name) && name !== selected.value ? name : ""
}
</script>

<template>
  <div class="board" :class="{ western: !xq }">
    <svg
      :viewBox="xq ? '0 0 620 684' : '0 0 644 644'"
      role="group"
      :aria-label="variants[game.variant] + '棋盘'"
    >
      <defs>
        <linearGradient :id="id + '-jade'" x1="0" y1="0" x2=".75" y2="1">
          <stop stop-color="#eaf4f1" />
          <stop offset=".48" stop-color="#d8eae6" />
          <stop offset="1" stop-color="#c1ddd6" />
        </linearGradient>
        <radialGradient :id="id + '-disk'" cx=".38" cy=".28" r=".78">
          <stop stop-color="#fff" />
          <stop offset=".76" stop-color="#fafcfb" />
          <stop offset="1" stop-color="#d1e0dd" />
        </radialGradient>
        <radialGradient :id="id + '-black'" cx=".33" cy=".24" r=".76">
          <stop stop-color="#555961"/><stop offset=".65" stop-color="#1a1c21"/><stop offset="1" stop-color="#090a0e"/>
        </radialGradient>
        <linearGradient :id="id + '-wood'" x2=".35" y2="1">
          <stop stop-color="#f6dba0"/><stop offset=".48" stop-color="#edc784"/><stop offset="1" stop-color="#dba964"/>
        </linearGradient>
      </defs>
      <g v-if="placement">
        <rect width="644" height="644" rx="11" :fill="'url(#' + id + '-wood)'" />
        <rect x="1" y="1" width="642" height="642" rx="10" fill="none" stroke="#b68a50" stroke-width="2"/>
        <g v-for="i in n" :key="i" fill="#614022" font-size="12" text-anchor="middle">
          <path :d="'M32 '+(32+(i-1)*pitch)+'h580 M'+(32+(i-1)*pitch)+' 32v580'" stroke="#604323" stroke-width="1"/>
          <text :x="32+(i-1)*pitch" y="636">{{ String.fromCharCode(97+(flipped ? n-i : i-1)) }}</text>
          <text x="12" :y="36+(i-1)*pitch">{{ flipped ? i : n+1-i }}</text>
        </g>
        <circle v-for="(star,i) in stars" :key="'star'+i" :cx="star.x" :cy="star.y" r="3.6" fill="#49321d"/>
      </g>
      <g v-else-if="xq">
        <rect width="620" height="684" rx="15" fill="#1e4944" />
        <rect x="22" y="22" width="576" height="640" rx="5" :fill="'url(#' + id + '-jade)'" />
        <rect x="19" y="19" width="582" height="646" rx="7" stroke="#8cb4a9" fill="none" />
        <g transform="translate(54 310)" fill="#578f88">
          <path opacity=".12" d="M0 44L30 24L49 31L77 19L119 43L148 39L193 48L223 26L235 30L263 9L307 38L345 27L402 43L437 34L475 17L512 40V64H0Z" />
          <path opacity=".16" d="M0 30L28 40L48 38L92 53L147 49L178 57L227 45L250 48L279 32L302 42L320 40L372 56L448 46L464 49L512 29V64H0Z" />
          <path opacity=".2" d="M0 45Q36 42 83 61L178 64L326 52L347 56L390 61L512 47V64H0Z" />
        </g>
        <g stroke="#608a80" fill="none" stroke-width="1.5">
          <rect x="48" y="48" width="524" height="588" stroke="#3b6d63" stroke-width="2.5" />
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
        <g fill="#36695f" class="river" text-anchor="middle">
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
          fill="#d6ebe5"
        >
          {{ String.fromCharCode(flipped ? 106 - i : 96 + i) }}
        </text>
        <text v-for="i in 10" :key="'r' + i" x="6" :y="59 + 64 * (i - 1)" font-size="13" fill="#d6ebe5">
          {{ flipped ? i - 1 : 10 - i }}
        </text>
      </g>
      <g v-else>
        <rect width="644" height="644" rx="12" fill="#1e4944" />
        <g v-for="c in squares" :key="c.name" fill="#e3f1ee" font-size="13">
          <rect
            :x="c.x - 38"
            :y="c.y - 38"
            width="76"
            height="76"
            :fill="c.light ? '#e6f0ee' : '#7da69e'"
          />
          <text v-if="c.x === 56" x="5" :y="c.y + 4">{{ c.name[1] }}</text>
          <text v-if="c.y === 588" :x="c.x - 4" y="640">{{ c.name[0] }}</text>
        </g>
      </g>
      <g v-if="trace" class="move-path" :class="{ quiet: selected }" pointer-events="none"
        :transform="'translate(' + trace.from.x + ' ' + trace.from.y + ') rotate(' + trace.angle + ')'">
        <circle r="13" fill="#e6f4ff" stroke="white" stroke-width="6" />
        <circle r="13" fill="none" stroke="currentColor" stroke-width="3.5" />
        <path :d="'M14 0H' + (trace.length - 6)" stroke="#fff" stroke-width="6" />
        <path :d="'M14 0H' + (trace.length - 6)" stroke="currentColor" stroke-width="3.5" />
        <path :transform="'translate(' + trace.length + ' 0)'" d="M2 0L-10 -7V7Z"
          fill="currentColor" stroke="#fff" stroke-width="2.8" paint-order="stroke" stroke-linejoin="round" />
      </g>
      <g v-for="s in pieces" :key="s.name + s.piece"
        :transform="'translate(' + s.x + ' ' + s.y + ')'" pointer-events="none">
        <g :class="{ arrive: animate && s === trace?.to, lifted: s.name === highlighted }"
          :style="s === trace?.to ? trace.offset : undefined">
          <circle v-if="s.piece === checkedKing" r="32" fill="#ffccce" stroke="#cd3242" stroke-width="4" />
          <g v-if="placement">
            <circle cy="1.6" :r="pitch*.48" fill="#56340c" opacity=".4"/>
            <circle :r="pitch*.47" :fill="'url(#' + id + (s.piece === 'X' ? '-black)' : '-disk)')" />
            <circle v-if="game.last_move === s.name" :r="pitch*.19" stroke="#ed5443" stroke-width="3" fill="none"/>
          </g>
          <g v-else-if="xq" :color="s.white ? '#bd3540' : '#1c373e'">
            <circle cy="3.5" r="28.5" fill="#123f3b" opacity=".18" />
            <circle cy="2" r="27.5" fill="#9bb8b1" stroke="#597d75" />
            <circle cy="-1" r="27" :fill="'url(#' + id + '-disk)'" stroke="#fff" />
            <circle cy="-1" r="23.7" fill="none" stroke="currentColor" stroke-width="1.7" />
            <text text-anchor="middle" y="10.5" fill="currentColor" class="stone">{{ names[s.piece] }}</text>
          </g>
          <ChessPiece v-else :piece="s.piece.toLowerCase()" :white="s.white" />
        </g>
      </g>
      <g
        v-for="s in squares"
        :key="s.name"
        :data-square="s.name"
        :data-last="placement && game.last_move === s.name ? 'to' : s === trace?.from ? 'from' : s === trace?.to ? 'to' : undefined"
        :transform="'translate(' + s.x + ' ' + s.y + ')'"
        :class="{ pick: !locked && (editing || (placement ? game.legal_moves.includes(s.name) : movable.has(s.name) || targets.includes(s.name))) }"
        :tabindex="editing || placement ? (s.name === focusSquare ? 0 : -1) : undefined" :role="editing || placement ? 'button' : undefined"
        @focus="focusSquare = s.name" @keydown="arrow($event, s.name)"
        @keydown.enter.prevent="click(s.name)" @keydown.space.prevent="click(s.name)"
        @keydown.delete="erase($event, s.name)" @contextmenu="erase($event, s.name)"
        :aria-label="s.name + ' ' + (placement ? (s.piece === 'X' ? '黑子' : s.piece ? '白子' : '空') : xq ? names[s.piece] ?? '' : s.piece) +
          (s === trace?.from ? ' 上一步起点' : s === trace?.to ? ' 上一步落点' : '')"
        @click="click(s.name)"
      >
        <template v-if="placement">
          <rect :x="-pitch/2" :y="-pitch/2" :width="pitch" :height="pitch" fill="transparent" />
          <path v-if="!editing && game.life?.dead.includes(s.name)" :data-dead="s.name"
            d="M-6 -6L6 6M6 -6L-6 6" stroke="#e04434" stroke-width="3.4" stroke-linecap="round" pointer-events="none"/>
          <circle v-if="!s.piece" class="hover-stone" :r="pitch*.43" :fill="game.turn === 'w' ? '#151820' : '#fff'"/>
          <circle v-if="editSelection === s.name" :r="pitch*.41" fill="none" stroke="#00864a" stroke-width="3"/>
        </template>
        <rect v-else :x="xq ? -32 : -38" :y="xq ? -32 : -38"
          :width="xq ? 64 : 76" :height="xq ? 64 : 76" fill="transparent" />
        <g v-if="s === trace?.to" class="landing" :transform="xq ? undefined : 'scale(1.12)'">
          <path v-for="angle in [0,90,180,270]" :key="angle" :transform="'rotate(' + angle + ')'"
            d="M-29 -17V-24Q-29 -29 -24 -29H-17" fill="none" stroke-linecap="round" />
        </g>
        <circle v-if="targets.includes(s.name) && !s.piece"
          r="8.5" fill="#047a58" stroke="#f6fffc" stroke-width="2.5" />
        <circle v-if="!placement && (highlighted === s.name || (targets.includes(s.name) && s.piece))"
          :r="xq ? 30 : 32" fill="none" :stroke="highlighted === s.name ? '#008258' : '#cc3446'"
          stroke-width="4" />
      </g>
    </svg>
    <div v-if="promotions.length" class="promotion">
      <span>升变为</span
      ><button v-for="m in promotions" :key="m" @click="emit('play', m)">{{ glyphs[m[4]!] }}</button>
      <button @click="promotions = []">取消</button>
    </div>
  </div>
</template>

<style scoped>
.hover-stone { opacity: 0; pointer-events: none; }
.pick:hover .hover-stone, .pick:focus-visible .hover-stone { opacity: .5; }
.pick:has(.hover-stone):hover > rect { fill: transparent; }
[data-square]:focus-visible > rect { stroke: var(--green); stroke-width: 2; }
.move-path,
.landing {
  color: #176aca;
}
.move-path.quiet {
  opacity: .6;
}
.landing {
  stroke: currentColor;
  stroke-width: 4.5;
}
.lifted {
  transform: translateY(-2px);
}
@media (prefers-reduced-motion: no-preference) {
  .arrive {
    animation: play-move 190ms cubic-bezier(.23,.7,.28,1);
  }
}
@keyframes play-move {
  from { transform: translate(var(--dx), var(--dy)); }
  to { transform: translate(0, 0); }
}
</style>
