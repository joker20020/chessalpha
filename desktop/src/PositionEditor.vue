<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref } from "vue"
import { ArrowRight, Check, Copy, Eraser, Move, Redo2, RefreshCw, Undo2 } from "lucide-vue-next"
import Board from "./Board.vue"
import ChessPiece from "./ChessPiece.vue"
import { availableCastles, boardCells, castles, emptyPosition, place, stones } from "./position"
import type { Snapshot } from "./model"

const props = defineProps<{
  game: Snapshot
  initial: string
  flipped: boolean
  busy: boolean
  rpc: <T>(action: string, params: object) => Promise<T>
}>()
const emit = defineEmits<{ apply: [fen: string, flipped: boolean]; cancel: []; notify: [message: string] }>()
type Preview = Pick<Snapshot, "fen" | "in_check" | "result" | "legal_moves">
const { variant, fen: original } = props.game
const xq = variant === "xiangqi"
const placement = variant === "go" || variant === "gomoku"
const light = placement ? "黑方" : xq ? "红方" : "白方"
const second = placement ? "白方" : "黑方"
const chessNames: Record<string, string> = { K: "王", Q: "后", R: "车", B: "象", N: "马", P: "兵" }
const pieceName = (piece: string) => placement ? "棋子" : xq ? stones[piece] : chessNames[piece.toUpperCase()]
const types = placement ? "X" : xq ? "KABNRCP" : "KQRBNP"
const trays = [{ side: light, pieces: types }, { side: second, pieces: types.toLowerCase() }]
const history = ref([original])
const index = ref(0)
const fen = computed(() => history.value[index.value])
const fields = computed(() => fen.value.split(" "))
const turn = computed(() => fields.value[1] as "w" | "b")
const pieces = computed(() => new Map(boardCells(variant, fen.value).map(c => [c.name, c.piece])))
const rights = computed(() => availableCastles(pieces.value))
const flipped = ref(props.flipped)
const selected = ref("")
const tool = ref("move")
const preview = ref<Preview>()
const error = ref("")
const text = ref(original)
const input = ref<HTMLTextAreaElement>()
const unapplied = computed(() => text.value.trim() !== fen.value)
const board = computed(() => ({
  variant, fen: fen.value, legal_moves: [], last_move: "", turn: turn.value, ply: 0,
  in_check: preview.value?.in_check,
}))
const tip = computed(() => {
  if (selected.value) return "已选 " + selected.value + "，点击目标位置移动，再点原位取消。"
  if (tool.value === "erase") return "点击要移除的棋子。也可以右键直接移除。"
  if (tool.value === "move") return "拖动棋子，或依次点击起点和落点。右键可移除。"
  return "点击棋盘连续摆放" + (tool.value === tool.value.toUpperCase() ? light : second) +
    pieceName(tool.value) + "，再点同一棋子切回移动。"
})
const status = computed(() => {
  if (error.value) return error.value
  if (unapplied.value) return "点击「读取 FEN」预览输入的局面，或撤回输入。"
  if (!preview.value) return "正在检查局面…"
  if (preview.value.result !== "*") return "已终局，可以保存棋谱或继续调整。"
  return (preview.value.in_check ? "将军" : "局面有效") + " · " + (turn.value === "w" ? light : second) +
    "有 " + preview.value.legal_moves.length + " 种合法着法"
})
const messages: Record<string, string> = {
  "invalid king placement": xq ? "将、帅各一个，必须在己方九宫内。" : "双方只能各有一个王。",
  "missing rank or king": xq ? "请补齐双方将帅，并检查棋盘行数。" : "请补齐双方的王，并检查棋盘行数。",
  "non-moving king is in check": xq ? "请检查将帅是否照面，或改由被将军的一方先行。" : "不能让非行棋方被将军，请调整先手或王的位置。",
  "advisor or elephant outside home area": "士、仕须在己方九宫内，象、相不能过河。",
  "pawn on promotion rank": "兵不能放在第 1 或第 8 横线。",
  "invalid castling rights": "请核对王、车的位置和易位权。",
  "invalid en passant target": "请核对吃过路兵的目标格和行棋方。",
  "invalid en passant position": "吃过路兵的目标格与兵的位置或计数不符。",
  "invalid FEN counter": "请检查 FEN 末尾两个计数。",
  "fullmove starts at 1": "完整回合数应从 1 开始。",
}

function selectTool(value: string) {
  selected.value = ""
  tool.value = value
}
function remember(next: string) {
  selected.value = ""
  if (next !== fen.value) {
    history.value.splice(index.value + 1, Infinity, next)
    index.value++
  }
  text.value = next
}
let request = 0
async function check(start: string, load = false) {
  const id = ++request
  preview.value = undefined
  error.value = ""
  try {
    const valid = await props.rpc<Preview>("position.check", { variant, start })
    if (request !== id) return
    if (load) {
      remember(valid.fen)
      selectTool("move")
    }
    preview.value = valid
  } catch (e) {
    if (id !== request) return
    const reason = e instanceof Error ? e.message : String(e)
    error.value = messages[reason] || (reason.includes("FEN") ? "请检查棋子、每行格数和 FEN 的六个字段。" : reason)
    if (load) text.value = start
  }
}
function edit(next: string) {
  remember(next)
  void check(next)
}
function step(delta: number) {
  if (!history.value[index.value + delta]) return
  index.value += delta
  selected.value = ""
  text.value = fen.value
  void check(fen.value)
}
function square(name: string) {
  if (tool.value === "erase") edit(place(variant, fen.value, name, ""))
  else if (tool.value !== "move") edit(place(variant, fen.value, name, tool.value))
  else if (selected.value) edit(place(variant, fen.value, name, pieces.value.get(selected.value)!, selected.value))
  else if (pieces.value.get(name)) selected.value = name
}
function chooseTurn(value: string) {
  if (value === turn.value) return
  const [layout, , rights] = fields.value
  edit([layout, value, rights, "-", 0, 1].join(" "))
}
function toggleRight(key: string) {
  const next = [...fields.value]
  next[2] = Object.keys(castles).filter(k => k === key ? !next[2].includes(k) : next[2].includes(k)).join("") || "-"
  edit(next.join(" "))
}
function copy() {
  input.value?.select()
  emit("notify", document.execCommand("copy") ? "已复制 FEN" : "请按 Ctrl+C 复制")
}
function typeFen(event: Event) {
  text.value = (event.target as HTMLTextAreaElement).value
  request++
  error.value = ""
  if (!unapplied.value) void check(fen.value)
}
function shortcut(event: KeyboardEvent) {
  if (event.key === "Escape") {
    if (selected.value || tool.value !== "move") selectTool("move")
    else emit("cancel")
  }
  if (event.target === input.value || !(event.ctrlKey || event.metaKey)) return
  const key = event.key.toLowerCase()
  if (key !== "z" && key !== "y") return
  event.preventDefault()
  step(key === "y" || event.shiftKey ? 1 : -1)
}

// Click and drag share the same position operation and undo history.
const editor = ref<HTMLElement>()
const dragging = ref<{ piece: string; x: number; y: number }>()
let press: { id: number; piece: string; from: string; x: number; y: number } | undefined
let moved = false
function down(e: PointerEvent) {
  if (!e.isPrimary || e.button !== 0) return
  moved = false
  const target = (e.target as Element).closest("[data-square],[data-piece]")
  if (!target) return
  const from = target.getAttribute("data-square") || ""
  const piece = from ? pieces.value.get(from) : target.getAttribute("data-piece")
  if (piece) press = { id: e.pointerId, piece, from, x: e.clientX, y: e.clientY }
}
function drag(e: PointerEvent) {
  if (press?.id !== e.pointerId) return
  if (!moved && Math.hypot(e.clientX - press.x, e.clientY - press.y) < 5) return
  moved = true
  dragging.value = { piece: press.piece, x: e.clientX, y: e.clientY }
}
function release(e: PointerEvent) {
  if (press?.id !== e.pointerId) return
  const { from, piece } = press
  press = dragging.value = undefined
  if (!moved || e.type === "pointercancel") return
  const target = document.elementFromPoint(e.clientX, e.clientY)?.closest("[data-square]")
  if (target && editor.value?.contains(target)) {
    edit(place(variant, fen.value, target.getAttribute("data-square")!, piece, from))
    selectTool("move")
  }
}
function suppressDragClick(e: MouseEvent) {
  if (moved && e.detail) {
    e.preventDefault()
    e.stopPropagation()
    moved = false
  }
}
onMounted(() => {
  editor.value?.focus()
  void check(props.initial, true)
  window.addEventListener("keydown", shortcut)
  window.addEventListener("pointermove", drag)
  window.addEventListener("pointerup", release)
  window.addEventListener("pointercancel", release)
})
onUnmounted(() => {
  request++
  window.removeEventListener("keydown", shortcut)
  window.removeEventListener("pointermove", drag)
  window.removeEventListener("pointerup", release)
  window.removeEventListener("pointercancel", release)
})
</script>

<template>
  <div id="position-editor" ref="editor" tabindex="-1" @pointerdown="down" @click.capture="suppressDragClick">
    <div class="draft">
      <Board :game="board" :edit-selection="selected" :flipped="flipped" :locked="busy"
        @edit="square" @erase="edit(place(variant, fen, $event, ''))" />
      <div class="board-tools">
        <button id="setup-undo" :disabled="!index" title="撤销上次编辑 (Ctrl+Z)" @click="step(-1)"><Undo2 />撤销</button>
        <button id="setup-redo" :disabled="index + 1 === history.length" title="重做 (Ctrl+Y)" @click="step(1)"><Redo2 />重做</button>
        <button id="setup-flip" @click="flipped = !flipped"><RefreshCw />翻转</button>
      </div>
    </div>
    <div class="instruments">
      <div class="segments" aria-label="摆谱起点" role="group">
        <button id="setup-current" @click="selectTool('move'); edit(original)">当前局面</button>
        <button id="setup-standard" @click="check('startpos', true)">标准开局</button>
        <button id="setup-clear" @click="selectTool('move'); edit(emptyPosition(variant, turn))">清空棋盘</button>
      </div>
      <div class="trays">
        <div v-for="tray in trays" :key="tray.side" class="tray" :class="{ western: !xq }">
          <span>{{ tray.side }}</span>
          <button v-for="piece in tray.pieces" :key="piece" :id="'setup-piece-' + piece" :data-piece="piece"
            :aria-label="tray.side + pieceName(piece)" :title="tray.side + pieceName(piece)"
            :aria-pressed="tool === piece" @click="selectTool(tool === piece ? 'move' : piece)">
            <span v-if="xq" class="disk" :class="{ red: tray.side === light }">{{ stones[piece] }}</span>
            <span v-else-if="placement" class="pebble" :class="{ white: piece === 'x' }"/>
            <svg v-else viewBox="-36 -36 72 72" aria-hidden="true">
              <ChessPiece :piece="piece.toLowerCase()" :white="tray.side === light" />
            </svg>
          </button>
        </div>
        <div class="segments">
          <button id="setup-move" :aria-pressed="tool === 'move'" @click="selectTool('move')"><Move />移动</button>
          <button id="setup-erase" :aria-pressed="tool === 'erase'" @click="selectTool('erase')"><Eraser />移除</button>
        </div>
        <p class="tip">{{ tip }}</p>
      </div>
      <div class="row">
        <strong>行棋方</strong>
        <div class="segments" role="group" aria-label="行棋方">
          <button id="setup-turn-w" :aria-pressed="turn === 'w'" @click="chooseTurn('w')">{{ light }}先行</button>
          <button id="setup-turn-b" :aria-pressed="turn === 'b'" @click="chooseTurn('b')">{{ second }}先行</button>
        </div>
      </div>
      <div v-if="variant === 'chess'" class="castling" role="group" aria-label="易位权">
        <strong>易位权</strong>
        <label v-for="(label, key) in { K: '白短', Q: '白长', k: '黑短', q: '黑长' }" :key="key">
          <input :id="'setup-castle-' + key" type="checkbox" :disabled="!rights.includes(key)"
            :checked="fields[2].includes(key)" @change="toggleRight(key)" />{{ label }}
        </label>
      </div>
      <details class="fen-box" :open="unapplied || undefined">
        <summary>导入或复制 FEN</summary>
        <textarea id="setup-fen" ref="input" :value="text" aria-label="摆谱 FEN" spellcheck="false"
          rows="3" maxlength="512" @input="typeFen" />
        <div class="row">
          <button id="setup-read" @click="check(text.trim(), true)">读取 FEN</button>
          <button v-if="unapplied" @click="edit(fen)">撤回输入</button>
          <button v-else @click="copy"><Copy />复制 FEN</button>
        </div>
      </details>
      <div class="feedback">
        <p id="setup-status" role="status" :class="{ invalid: error || unapplied }">
          <Check v-if="preview && !unapplied" />{{ status }}
        </p>
        <p v-if="game.tree.length > 1 && fen !== original">应用后将新建棋谱，当前未保存的着法会丢失。</p>
        <p v-else>应用后进入本地双人模式，可继续录谱、分析或保存。</p>
      </div>
      <div class="actions">
        <button id="setup-cancel" @click="emit('cancel')">取消</button>
        <button id="setup-apply" class="primary" :disabled="busy || !preview || unapplied"
          @click="emit('apply', preview!.fen, flipped)">应用局面<ArrowRight /></button>
      </div>
    </div>
    <div v-if="dragging" class="ghost" :style="{ left: dragging.x + 'px', top: dragging.y + 'px' }">
      <span v-if="xq" class="disk" :class="{ red: dragging.piece === dragging.piece.toUpperCase() }">{{ stones[dragging.piece] }}</span>
      <span v-else-if="placement" class="pebble" :class="{ white: dragging.piece === 'x' }"/>
      <svg v-else viewBox="-36 -36 72 72">
        <ChessPiece :piece="dragging.piece.toLowerCase()" :white="dragging.piece === dragging.piece.toUpperCase()" />
      </svg>
    </div>
  </div>
</template>

<style scoped>
.pebble { display:block; width:100%; aspect-ratio:1; border-radius:50%; background:radial-gradient(at 36% 30%,#595e65,#101216 72%); box-shadow:0 1px 3px #0005 }
.pebble.white { background:radial-gradient(at 36% 30%,white,#d7e0df) }
#position-editor {
  outline: none;
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(338px, 40%);
  gap: clamp(16px, 2vw, 28px);
  align-items: start;
}
.draft { display: grid; justify-items: center; gap: 10px; }
.draft .board {
  --size: min(100%, max(310px, calc((94dvh - 160px) * .9064)));
  touch-action: none;
}
.draft .board.western { --size: min(100%, max(310px, calc(94dvh - 160px))); }
.draft :deep([data-square]:focus-visible > rect) { stroke: #007b56; stroke-width: 4; }
.board-tools, .segments, .actions, .castling {
  display: flex;
  align-items: center;
  gap: 6px;
}
.board-tools { justify-content: center; }
#position-editor button { font-size: 13px; padding: 8px 12px; }
.board-tools button { border: none; color: var(--green); }
.instruments { display: grid; gap: 16px; min-width: 0; }
.instruments strong { font-size: 14px; }
.segments button { flex: 1; white-space: nowrap; }
.segments [aria-pressed=true] { background: var(--green); border-color: var(--green); color: white; }
.trays { border-block: 1px solid var(--border); padding: 13px 0 10px; display: grid; gap: 9px; }
.tray {
  display: grid;
  grid-template-columns: 30px repeat(7, minmax(0, 1fr));
  align-items: center;
  gap: 3px;
  color: #496459;
  font-size: 13px;
  user-select: none;
}
.tray.western { grid-template-columns: 30px repeat(6, minmax(0, 1fr)); }
#position-editor .tray button {
  position: relative;
  width: 100%;
  min-width: 0;
  min-height: 0;
  aspect-ratio: 1;
  padding: 2px;
  border: 2px solid transparent;
  border-radius: 50%;
  touch-action: none;
  cursor: grab;
}
#position-editor .tray button:hover { background: #e2efea; }
#position-editor .tray [aria-pressed=true] { border-color: #13815d; background: #dff3eb; }
.disk {
  width: 100%;
  height: 100%;
  display: grid;
  place-items: center;
  border-radius: 50%;
  font: bold clamp(19px, 2.1vw, 26px)/1 KaiTi, STKaiti, "AR PL UKai CN", "Noto Serif CJK SC", serif;
  color: #1c373e;
  background: radial-gradient(circle at 38% 28%, #fff, #f7fbfa 64%, #d1e0dd);
  border: 1px solid #93b2a8;
  outline: 1px solid currentColor;
  outline-offset: -4px;
  box-shadow: 0 2px 0 #91a9a1;
}
.tray .disk { position: absolute; inset: 1px; width: auto; height: auto; }
.disk.red { color: #bd3540; }
.tray svg, .ghost svg { width: 100%; height: 100%; display: block; }
.ghost {
  position: fixed;
  transform: translate(-50%, -60%);
  width: 46px;
  height: 46px;
  pointer-events: none;
  filter: drop-shadow(0 5px 4px #163c3740);
}
.tip, .feedback p { line-height: 1.65; }
.castling { justify-content: space-between; }
.castling label { display: flex; align-items: center; gap: 3px; white-space: nowrap; }
.castling label input { width: auto; margin: 0; }
summary { cursor: pointer; color: var(--green); font-size: 13px; }
.fen-box textarea { margin: 9px 0 5px; font: 13px/1.5 monospace; resize: vertical; }
.feedback { border-top: 1px solid var(--border); padding-top: 12px; }
#setup-status { display: flex; gap: 6px; align-items: center; font-weight: 600; color: var(--green); margin-bottom: 4px; }
#setup-status.invalid { color: #a43a28; }
.actions button.primary { flex: 1; }
@media (max-height: 780px) {
  .instruments { gap: 10px; }
  .trays { gap: 7px; padding-block: 9px; }
}
@media (max-width: 720px) {
  #position-editor { grid-template-columns: minmax(0, 1fr); }
}
</style>
