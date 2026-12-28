export type Variant = "chess" | "xiangqi"
export type MatchTarget = { variant: Variant; key?: string; job?: string; round?: number }
export type Config = {
  [key: string]: number | boolean | string | undefined
  mode?: "auto" | "ab" | "puct" | "hybrid"
  bootstrap?: boolean
  simulations?: number
  threads: number
  depth: number
  time_ms: number
  lmr: boolean
}
export type Report = {
  mode?: string
  simulations?: number
  in_flight?: number
  effective_batch?: number
  b_rate?: number
  d_reason?: string
  d_depth?: number
  champion?: string
  policy_id?: string
  model_id?: string
  score: number
  depth: number
  pv: string[]
  bestmove: string
  nodes: number
  elapsed_ms: number
  state: string
  stop_reason: string
  request_id: string
  config: Config
}
export type MoveReview = {
  model_id: string
  grade: "best" | "good" | "normal" | "mistake" | "blunder"
  best: string
  depth: number
  loss: number
  before: number
  win: number
}
export type Snapshot = {
  review_id: number
  review_config: { depth: number; nnue: string; name: string; warning?: string }
  policy_variants: Variant[]
  versions: Partial<Record<Variant, { nnue: string | null; policy: string | null }>>
  external_nnue_variants: Variant[]
  model_id: string
  seq: number
  version: number
  variant: Variant
  start: string
  fen: string
  turn: "w" | "b"
  in_check: boolean
  legal_moves: string[]
  last_move: string
  result: string
  reason: string
  ply: number
  cursor: number
  tree: [number | null, string][]
  line: number[]
  record_id: number | null
  title: string
  rules: string
  config: Config
  analysis: Report | null
  running: boolean
}
export type RecordItem = {
  note: string
  favorite: number
  nodes: number
  id: number
  title: string
  variant: Variant
  updated: string
  result: string
}
