import type { Variant } from "./model"

export type Ending = { title: string; fen: string; goal: string; line?: string[] }
export const puzzles: Record<Variant, Ending[]> = {
  gomoku: [
    { title: "补断成五", fen: [...Array(7).fill("15"), "5XX1XX5", "5xxxx6", ...Array(6).fill("15")].join("/") + " w - - 0 1",
      goal: "一步取胜", line: ["h8"] },
    { title: "斜线连五", fen: [...Array(5).fill("15"), "5X9", "6X8", "5x1X7", "6x1X6", "7x7", ...Array(5).fill("15")].join("/") + " w - - 0 1",
      goal: "一步取胜", line: ["j6"] },
  ],
  go: [
    { title: "边上提子", fen: ["1X17", "XxX16", ...Array(17).fill("19")].join("/") + " w - - 0 1",
      goal: "找出白子的最后一气，提子后自由练习" },
  ],
  xiangqi: [
    {
      title: "双车封门",
      fen: "4k4/9/3R1R3/9/9/9/9/9/9/3K5 w - - 0 1",
      goal: "一步取胜",
      line: ["d7e7"],
    },
    { title: "借帅困将", fen: "4k4/9/3R5/9/9/9/9/9/9/5K3 w - - 0 1", goal: "一步取胜", line: ["d7d8"] },
    {
      title: "弃守中路",
      fen: "4k4/4a4/9/9/3R5/9/9/9/9/5K3 w - - 0 1",
      goal: "两步内取胜",
      line: ["d5e5", "e9d9", "e5e8"],
    },
    {
      title: "车马联手",
      fen: "4k4/9/9/2N6/9/9/9/8R/9/3K5 w - - 0 1",
      goal: "两步内取胜",
      line: ["i2f2", "e9e8", "f2f9"],
    },
  ],
  chess: [
    { title: "后王配合", fen: "7k/8/5KQ1/8/8/8/8/8 w - - 0 1", goal: "一步将死", line: ["g6g7"] },
    { title: "底线封锁", fen: "7k/5K2/8/8/8/8/8/R7 w - - 0 1", goal: "一步将死", line: ["a1h1"] },
    { title: "黑方的机会", fen: "8/8/8/8/8/5k2/4q3/7K b - - 0 1", goal: "一步将死", line: ["e2g2"] },
    {
      title: "单车逼王",
      fen: "k7/8/2K5/8/8/8/6R1/8 w - - 0 1",
      goal: "两步内将死",
      line: ["c6b6", "a8b8", "g2g8"],
    },
  ],
}
