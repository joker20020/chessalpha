import { size, type Variant } from "./model"

export const stones: Record<string, string> = {
  K: "帅", A: "仕", B: "相", N: "马", C: "炮", R: "车", P: "兵",
  k: "将", a: "士", b: "象", n: "馬", c: "砲", r: "車", p: "卒",
}

// FEN rows always start at the top. Flipping only affects rendering.
export function boardCells(variant: Variant, fen: string) {
  const top = size(variant)
  return fen.split(" ")[0].split("/").flatMap((row, y) =>
    [...row.replace(/[0-9]+/g, n => " ".repeat(+n))].map((piece, x) => ({
      name: String.fromCharCode(97 + x) + (top - y), x, y, piece: piece.trim(),
    })),
  )
}

export function emptyPosition(variant: Variant, turn: string) {
  const rows = variant === "xiangqi" ? Array(10).fill("9") : Array(size(variant)).fill(String(size(variant)))
  return [rows.join("/"), turn, "-", "-", 0, 1].join(" ")
}

export const castles = {
  K: ["e1", "h1", "K", "R"], Q: ["e1", "a1", "K", "R"],
  k: ["e8", "h8", "k", "r"], q: ["e8", "a8", "k", "r"],
}

export function availableCastles(pieces: Map<string, string>) {
  return Object.entries(castles).filter(([, [king, rook, k, r]]) =>
    pieces.get(king) === k && pieces.get(rook) === r).map(([key]) => key)
}

export function place(variant: Variant, fen: string, to: string, piece: string, from = "") {
  const cells = boardCells(variant, fen)
  const target = cells.find(c => c.name === to)
  if (!target || from === to || (!from && target.piece === piece)) return fen
  // Moving a king from the tray also moves the existing king of the same side.
  for (const cell of cells) {
    if (cell.name === from || (piece.toLowerCase() === "k" && cell.piece === piece)) cell.piece = ""
  }
  target.piece = piece
  const rows: string[] = []
  for (const { y, piece } of cells) rows[y] = (rows[y] ?? "") + (piece || " ")
  const layout = rows.map(row => row.replace(/ +/g, gap => String(gap.length))).join("/")
  const [, turn, rights] = fen.split(" ")
  const allowed = availableCastles(new Map(cells.map(c => [c.name, c.piece])))
  const keep = allowed.filter(key => rights.includes(key)).join("")
  // A manual piece edit has no preceding double pawn push or reversible-move history.
  return [layout, turn, keep || "-", "-", 0, 1].join(" ")
}
