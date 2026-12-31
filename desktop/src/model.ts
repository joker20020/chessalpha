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
export type NetworkShape = Record<string, number | string | boolean>
export function nnueLabel(model: { architecture?: NetworkShape | null }) {
  const shape = model.architecture
  return shape?.nnue_pikafish ? `Pikafish 风格 · ${shape.nnue_heads} 头` : "NNUE"
}
export function nnueFeatures(shape: NetworkShape) {
  return [
    shape.nnue_material && "子力分桶", shape.nnue_threats && "攻防关系",
    shape.nnue_pairwise && "成对相乘", shape.nnue_dual && "双激活",
    shape.nnue_skip && "跳连", shape.nnue_psqt && "PSQT", shape.nnue_qat && "QAT",
  ].filter(Boolean).join(" · ")
}
type PredictionValues = {
  wdl?: [number, number, number] | null
  moves_left?: number | null
}
export type Prediction = PredictionValues & {
  rgsc?: [number, number] | null
  action_wdl?: [number, number, number] | null
  nnue_backend?: string | null
  searched?: PredictionValues | null
}
type ScoreParts = { network: number; skip: number; psqt: number }
export type Report = Prediction & {
  mode?: string
  simulations?: number
  requests?: number
  solved?: number | null
  proof_distance?: number
  ubfm_expansions?: number
  descent_expansions?: number
  halving?: number[]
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
  review_config: { depth: number; nnue: string; name: string; warning?: string; nnue_int8?: boolean }
  nnue?: {
    architecture: Record<string, number | boolean>
    breakdown: { head: number; relations: number; fp32: ScoreParts; int8: ScoreParts }
    int8_backend: string
    score: number
    int8_score: number
  }
  policy_variants: Variant[]
  external_policy_variants: Variant[]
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
