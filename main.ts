// Nonogram solver — original work.
// Line propagation via forward/backward DP (forced cells only, no placement
// enumeration), then deterministic backtracking on a single cell, with
// line-probing at each search node. Deterministic: budgets are counted in
// search nodes / probes, never by wall clock; no Date, no Math.random.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// cell states: 0 unknown, 1 empty, 2 filled
type Clues = number[][];

function parsePuzzle(text: string): { w: number; h: number; rows: Clues; cols: Clues } {
  const lines = text.trim().split('\n');
  const parts = lines[0]!.trim().split(/\s+/);
  const w = Number(parts[0]);
  const h = Number(parts[1]);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows: Clues = [];
  const cols: Clues = [];
  for (let y = 0; y < h; y++) rows.push(clue(lines[1 + y]!));
  for (let x = 0; x < w; x++) cols.push(clue(lines[1 + h + x]!));
  return { w, h, rows, cols };
}

// ---- line DP: returns forced array (0 unknown, 1 empty, 2 filled, -1 both?),
// or null if the line is infeasible. known: Uint8Array-like slice values.
// pref/suff are scratch buffers sized (n+1)*(k+1).
// Line DP with two states per position:
//  A[i][j]: first j blocks in first i cells, cell i is a gap start
//           (previous cell empty, or i==0) — a block may start at i.
//  B[i][j]: first j blocks in first i cells, block j-1 ends at i-1 —
//           cell i must be empty (separator) before anything else.
// Symmetrically for the suffix: SA[i][j] blocks j.. placeable from i in
// gap state; SB[i][j] blocks j.. placeable from i given block j-1 ended
// at i-1, so cell i must be empty first.
function lineForced(
  known: Uint8Array, n: number, clue: number[],
  pA: Uint8Array, pB: Uint8Array, sA: Uint8Array, sB: Uint8Array, forced: Uint8Array,
): Uint8Array | null {
  const k = clue.length;
  const stride = k + 1;
  // prefix count of known-empty cells, for O(1) block-fit tests
  const emptyPref = new Uint16Array(n + 1);
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (known[i] === 1 ? 1 : 0);
  const blockFits = (s: number, len: number): boolean => emptyPref[s + len] - emptyPref[s] === 0;
  pA.fill(0); pB.fill(0);
  pA[0] = 1;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= k; j++) {
      if (pA[i * stride + j]) {
        if (known[i] !== 2) pA[(i + 1) * stride + j] = 1;
        if (j < k) {
          const len = clue[j]!;
          if (i + len <= n && blockFits(i, len)) pB[(i + len) * stride + (j + 1)] = 1;
        }
      }
      if (pB[i * stride + j]) {
        if (known[i] !== 2) pA[(i + 1) * stride + j] = 1;
      }
    }
  }
  if (!pA[n * stride + k] && !pB[n * stride + k]) return null;
  sA.fill(0); sB.fill(0);
  sA[n * stride + k] = 1; sB[n * stride + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      let a = 0;
      if (known[i] !== 2 && sA[(i + 1) * stride + j]) a = 1;
      if (j < k) {
        const len = clue[j]!;
        if (i + len <= n && blockFits(i, len) && sB[(i + len) * stride + (j + 1)]) a = 1;
      }
      sA[i * stride + j] = a;
      let b = 0;
      if (known[i] !== 2 && sA[(i + 1) * stride + j]) b = 1;
      sB[i * stride + j] = b;
    }
  }
  const canEmpty = new Uint8Array(n);
  const canFilled = new Uint8Array(n);
  for (let p = 0; p < n; p++) {
    if (known[p] !== 2) {
      for (let j = 0; j <= k; j++) {
        if ((pA[p * stride + j] || pB[p * stride + j]) && sA[(p + 1) * stride + j]) { canEmpty[p] = 1; break; }
      }
    }
  }
  // feasible block starts -> range-diff for canFilled
  const diff = new Int16Array(n + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= n; s++) {
      if (pA[s * stride + j] && blockFits(s, len) && sB[(s + len) * stride + (j + 1)]) {
        diff[s]++; diff[s + len]--;
      }
    }
  }
  let run = 0;
  for (let p = 0; p < n; p++) {
    run += diff[p];
    if (run > 0 && known[p] !== 1) canFilled[p] = 1;
  }
  for (let p = 0; p < n; p++) {
    if (!canEmpty[p] && !canFilled[p]) return null;
    if (canFilled[p] && !canEmpty[p]) forced[p] = 2;
    else if (canEmpty[p] && !canFilled[p]) forced[p] = 1;
    else forced[p] = 0;
  }
  return forced;
}

class Solver {
  w: number; h: number; rows: Clues; cols: Clues;
  nodes: number = 0;
  probes: number = 0;
  nodeBudget: number;
  // scratch
  pA: Uint8Array; pB: Uint8Array; sA: Uint8Array; sB: Uint8Array; forced: Uint8Array; lineKnown: Uint8Array;
  constructor(w: number, h: number, rows: Clues, cols: Clues, nodeBudget: number) {
    this.w = w; this.h = h; this.rows = rows; this.cols = cols; this.nodeBudget = nodeBudget;
    const maxK = 40; const maxN = 70;
    this.pA = new Uint8Array((maxN + 1) * (maxK + 1));
    this.pB = new Uint8Array((maxN + 1) * (maxK + 1));
    this.sA = new Uint8Array((maxN + 1) * (maxK + 1));
    this.sB = new Uint8Array((maxN + 1) * (maxK + 1));
    this.forced = new Uint8Array(maxN);
    this.lineKnown = new Uint8Array(maxN);
  }
  // Propagate to fixed point. grid mutated. Returns 1 solved, 0 stuck, -1 contradiction.
  // initR/initC: only these lines are dirty initially (a one-cell change);
  // if omitted, all lines are dirty (root call).
  propagate(grid: Uint8Array, initR?: number, initC?: number): number {
    const { w, h } = this;
    // dirty flags
    const dirtyR = new Uint8Array(h);
    const dirtyC = new Uint8Array(w);
    if (initR === undefined) { dirtyR.fill(1); dirtyC.fill(1); }
    else { dirtyR[initR] = 1; dirtyC[initC!] = 1; }
    let unknown = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === 0) unknown++;
    while (true) {
      let changed = false;
      // rows
      for (let y = 0; y < h; y++) {
        if (!dirtyR[y]) continue;
        dirtyR[y] = 0;
        for (let x = 0; x < w; x++) this.lineKnown[x] = grid[y * w + x];
        const f = lineForced(this.lineKnown, w, this.rows[y]!, this.pA, this.pB, this.sA, this.sB, this.forced);
        if (f === null) return -1;
        for (let x = 0; x < w; x++) {
          const fv = f[x];
          if (fv !== 0 && grid[y * w + x] === 0) {
            grid[y * w + x] = fv; unknown--; dirtyC[x] = 1; changed = true;
          }
        }
      }
      for (let x = 0; x < w; x++) {
        if (!dirtyC[x]) continue;
        dirtyC[x] = 0;
        for (let y = 0; y < h; y++) this.lineKnown[y] = grid[y * w + x];
        const f = lineForced(this.lineKnown, h, this.cols[x]!, this.pA, this.pB, this.sA, this.sB, this.forced);
        if (f === null) return -1;
        for (let y = 0; y < h; y++) {
          const fv = f[y];
          if (fv !== 0 && grid[y * w + x] === 0) {
            grid[y * w + x] = fv; unknown--; dirtyR[y] = 1; changed = true;
          }
        }
      }
      if (unknown === 0) return 1;
      if (!changed) return 0;
    }
  }
  // Choose branch cell: line (row or col) with fewest unknowns (>0), median unknown in it.
  chooseCell(grid: Uint8Array): number {
    const { w, h } = this;
    let bestIdx = -1; let bestCount = 1e9; let bestIsRow = true; let bestLine = 0;
    for (let y = 0; y < h; y++) {
      let c = 0; let first = -1;
      for (let x = 0; x < w; x++) if (grid[y * w + x] === 0) { c++; if (first < 0) first = x; }
      if (c > 0 && c < bestCount) { bestCount = c; bestIdx = y * w + first; bestIsRow = true; bestLine = y; }
    }
    for (let x = 0; x < w; x++) {
      let c = 0; let first = -1;
      for (let y = 0; y < h; y++) if (grid[y * w + x] === 0) { c++; if (first < 0) first = y; }
      if (c > 0 && c < bestCount) { bestCount = c; bestIdx = first * w + x; bestIsRow = false; bestLine = x; }
    }
    if (bestIdx < 0) return -1;
    // median unknown cell in that line
    const cells: number[] = [];
    if (bestIsRow) {
      for (let x = 0; x < w; x++) if (grid[bestLine * w + x] === 0) cells.push(bestLine * w + x);
    } else {
      for (let y = 0; y < h; y++) if (grid[y * w + bestLine] === 0) cells.push(y * w + bestLine);
    }
    return cells[Math.floor(cells.length / 2)]!;
  }
  // Probe the cells of the chosen line: try both values, collect common forces.
  // Returns 1 if probing forced something new (grid updated, caller re-propagates),
  // 0 if nothing, -1 if probing proves the current grid contradictory.
  probeLine(grid: Uint8Array, cell: number): number {
    const { w } = this;
    // collect unknown cells in the same row as `cell` (bounded)
    const y0 = Math.floor(cell / w);
    const cells: number[] = [];
    for (let x = 0; x < w && cells.length < 24; x++) if (grid[y0 * w + x] === 0) cells.push(y0 * w + x);
    if (cells.length < 2) return 0;
    let anyForced = false;
    const common = new Map<number, number>();
    for (const c of cells) {
      if (this.probes > this.nodeBudget * 4) break;
      const results: (Uint8Array | null)[] = [];
      for (const v of [2, 1]) {
        this.probes++;
        const trial = grid.slice();
        trial[c] = v;
        const r = this.propagate(trial, Math.floor(c / this.w), c % this.w);
        if (r === -1) {
          // other value forced
          grid[c] = v === 2 ? 1 : 2;
          return 1; // caller re-propagates
        }
        results.push(r === 1 ? trial : trial);
        if (r === 1) {
          // solved by this probe — copy solution back
          grid.set(trial);
          return 1;
        }
      }
      // common forced cells in both trials
      const a = results[0]!; const b = results[1]!;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === 0 && a[i] !== 0 && a[i] === b[i]) {
          if (!common.has(i)) common.set(i, a[i]);
        }
      }
    }
    if (common.size > 0) {
      for (const [i, v] of common) grid[i] = v;
      anyForced = true;
    }
    return anyForced ? 1 : 0;
  }
  lastCell: number = -1;
  dfs(grid: Uint8Array, depth: number = 0): Uint8Array | null {
    this.nodes++;
    if (this.nodes > this.nodeBudget) return null;
    const lc = this.lastCell; this.lastCell = -1;
    const r = lc < 0 ? this.propagate(grid) : this.propagate(grid, Math.floor(lc / this.w), lc % this.w);
    if (r === 1) return grid;
    if (r === -1) return null;
    // probing loop (bounded): probe, re-propagate, repeat while it forces
    for (let round = 0; round < (depth > 2 ? 0 : 3); round++) {
      const cell = this.chooseCell(grid);
      if (cell < 0) return grid;
      const pr = this.probeLine(grid, cell);
      if (pr === -1) return null;
      if (pr === 0) break;
      const r2 = this.propagate(grid);
      if (r2 === 1) return grid;
      if (r2 === -1) return null;
      if (this.nodes > this.nodeBudget) return null;
    }
    const cell = this.chooseCell(grid);
    if (cell < 0) return grid;
    // try filled first (density ~0.5-0.66)
    for (const v of [2, 1]) {
      if (this.nodes > this.nodeBudget) return null;
      const trial = grid.slice();
      trial[cell] = v;
      this.lastCell = cell;
      const sol = this.dfs(trial, depth + 1);
      if (sol) return sol;
    }
    return null;
  }
  solve(): { grid: Uint8Array; solved: boolean } {
    const grid = new Uint8Array(this.w * this.h);
    const sol = this.dfs(grid);
    if (sol) return { grid: sol, solved: true };
    // fallback: best-effort propagated grid, unknowns -> empty (valid format)
    const g2 = new Uint8Array(this.w * this.h);
    this.propagate(g2);
    for (let i = 0; i < g2.length; i++) if (g2[i] === 0) g2[i] = 1;
    return { grid: g2, solved: false };
  }
}

// ---- Belief propagation + min-conflicts repair (large puzzles) ----
// Loopy belief propagation on the row/column factor graph produces a
// near-solution grid (most cells confident, a few lines wrong); a
// min-conflicts repair then fixes the remaining bad lines. Cost of a grid
// is the sum over lines of the flip-distance to the line's clue, computed
// with forward/backward min-flip DP tables (one DP pass per line gives the
// flip cost of every cell in that line at once). If the repair stalls at a
// small positive cost, whole-line pattern moves (valid patterns within
// Hamming distance <= 4 of the current line) try to jump the basin.
// Everything here is deterministic: fixed iteration counts, fixed
// candidate order, no randomness, no clock. Budgets are counted in
// iterations / enumerated patterns, never in wall time.

// Factor marginals for one line: P(cell filled) given log-odds priors.
// Scaled forward-backward DP over (blocks placed, phase, remaining).
function lineMarginals(clue: number[], logW: Float64Array): { marg: Float64Array } | null {
  const n = logW.length, k = clue.length, S = k + 1;
  const w1 = new Float64Array(n);
  for (let i = 0; i < n; i++) w1[i] = Math.exp(Math.max(-6, Math.min(6, logW[i]!)));
  const alphaA = new Float64Array((n + 1) * S), alphaB = new Float64Array((n + 1) * S);
  alphaA[0] = 1;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= k; j++) {
      const a = alphaA[i * S + j]!, b = alphaB[i * S + j]!;
      if (a > 0) {
        alphaA[(i + 1) * S + j]! += a;
        if (j < k) {
          const len = clue[j]!;
          if (i + len <= n) {
            let wp = 1; for (let p = i; p < i + len; p++) wp *= w1[p]!;
            alphaB[(i + len) * S + j + 1]! += a * wp;
          }
        }
      }
      if (b > 0) alphaA[(i + 1) * S + j]! += b;
    }
  }
  const Z = alphaA[n * S + k]! + alphaB[n * S + k]!;
  if (Z === 0 || !isFinite(Z)) return null;
  const betaA = new Float64Array((n + 1) * S), betaB = new Float64Array((n + 1) * S);
  betaA[n * S + k] = 1; betaB[n * S + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = 0; j <= k; j++) {
      let a = betaA[(i + 1) * S + j]!;
      if (j < k) {
        const len = clue[j]!;
        if (i + len <= n) {
          let wp = 1; for (let p = i; p < i + len; p++) wp *= w1[p]!;
          a += wp * betaB[(i + len) * S + j + 1]!;
        }
      }
      betaA[i * S + j] = a;
      betaB[i * S + j] = betaA[(i + 1) * S + j]!;
    }
  }
  const marg = new Float64Array(n);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= n; s++) {
      const a = alphaA[s * S + j]!; if (a === 0) continue;
      let wp = 1; for (let p = s; p < s + len; p++) wp *= w1[p]!;
      const contrib = a * wp * betaB[(s + len) * S + j + 1]! / Z;
      for (let p = s; p < s + len; p++) marg[p]! += contrib;
    }
  }
  return { marg };
}

function bpLogit(m: number): number {
  m = Math.min(1 - 1e-6, Math.max(1e-6, m));
  return Math.log(m / (1 - m));
}
const bpClamp = (v: number, c: number): number => Math.max(-c, Math.min(c, v));

// Sequential (Gauss-Seidel) loopy BP, damping 0.5, messages clamped to +-4.
// Returns per-cell P(filled), or null if a line is infeasible.
function runBP(w: number, h: number, rows: Clues, cols: Clues): Float64Array | null {
  const rowMsg = new Float64Array(w * h), colMsg = new Float64Array(w * h);
  for (let iter = 0; iter < 100; iter++) {
    let maxChange = 0;
    for (let y = 0; y < h; y++) {
      const logW = new Float64Array(w);
      for (let x = 0; x < w; x++) logW[x] = colMsg[y * w + x]!;
      const r = lineMarginals(rows[y]!, logW); if (!r) return null;
      for (let x = 0; x < w; x++) {
        const nv = bpClamp(bpLogit(r.marg[x]!) - colMsg[y * w + x]!, 4);
        maxChange = Math.max(maxChange, Math.abs(nv - rowMsg[y * w + x]!));
        rowMsg[y * w + x] = 0.5 * rowMsg[y * w + x]! + 0.5 * nv;
      }
    }
    for (let x = 0; x < w; x++) {
      const logW = new Float64Array(h);
      for (let y = 0; y < h; y++) logW[y] = rowMsg[y * w + x]!;
      const r = lineMarginals(cols[x]!, logW); if (!r) return null;
      for (let y = 0; y < h; y++) {
        const nv = bpClamp(bpLogit(r.marg[y]!) - rowMsg[y * w + x]!, 4);
        maxChange = Math.max(maxChange, Math.abs(nv - colMsg[y * w + x]!));
        colMsg[y * w + x] = 0.5 * colMsg[y * w + x]! + 0.5 * nv;
      }
    }
    if (maxChange < 0.01) break;
  }
  const belief = new Float64Array(w * h);
  for (let i = 0; i < w * h; i++) belief[i] = 1 / (1 + Math.exp(-(rowMsg[i]! + colMsg[i]!)));
  return belief;
}

// Forward/backward min-flip DP for one line (cells: 1 filled, 0 empty).
// States (blocks done j, phase 0 gap / 1 just-ended / 2 in-block, remaining r).
type FlipTables = {
  F: Float64Array[]; B: Float64Array[];
  idx: (j: number, ph: number, r: number) => number;
  S: number; W: number; k: number; n: number; clue: number[];
};
function lineFlipTables(cells: Uint8Array, clue: number[]): FlipTables {
  const n = cells.length, k = clue.length, INF = 1e9;
  const maxLen = Math.max(0, ...clue), W = maxLen + 1, S = (k + 1) * 3 * W;
  const idx = (j: number, ph: number, r: number): number => (j * 3 + ph) * W + r;
  const F: Float64Array[] = []; const B: Float64Array[] = [];
  let cur = new Float64Array(S).fill(INF); cur[idx(0, 0, 0)] = 0; F.push(cur);
  for (let i = 0; i < n; i++) {
    const nd = new Float64Array(S).fill(INF);
    for (let j = 0; j <= k; j++) for (let ph = 0; ph < 3; ph++) for (let r = 0; r < W; r++) {
      const cost = cur[idx(j, ph, r)]!; if (cost >= INF) continue;
      if (ph === 2) {
        const nr = r - 1, nph = nr === 0 ? 1 : 2, nj = nr === 0 ? j + 1 : j;
        const nc = cost + (cells[i]! ? 0 : 1);
        if (nc < nd[idx(nj, nph, nr)]!) nd[idx(nj, nph, nr)] = nc;
      } else if (ph === 1) {
        const nc = cost + (cells[i]! ? 1 : 0);
        if (nc < nd[idx(j, 0, 0)]!) nd[idx(j, 0, 0)] = nc;
      } else {
        const nc = cost + (cells[i]! ? 1 : 0);
        if (nc < nd[idx(j, 0, 0)]!) nd[idx(j, 0, 0)] = nc;
        if (j < k) {
          const len = clue[j]!; const nr = len - 1; const nph = nr === 0 ? 1 : 2; const nj = nr === 0 ? j + 1 : j;
          const nc2 = cost + (cells[i]! ? 0 : 1);
          if (nc2 < nd[idx(nj, nph, nr)]!) nd[idx(nj, nph, nr)] = nc2;
        }
      }
    }
    F.push(nd); cur = nd;
  }
  let bcur = new Float64Array(S).fill(INF); bcur[idx(k, 0, 0)] = 0; bcur[idx(k, 1, 0)] = 0; B[n] = bcur;
  for (let i = n - 1; i >= 0; i--) {
    const nd = new Float64Array(S).fill(INF);
    for (let j = 0; j <= k; j++) for (let ph = 0; ph < 3; ph++) for (let r = 0; r < W; r++) {
      let best = INF;
      if (ph === 2) {
        const nr = r - 1, nph = nr === 0 ? 1 : 2, nj = nr === 0 ? j + 1 : j;
        const v = bcur[idx(nj, nph, nr)]!; if (v < INF) best = Math.min(best, (cells[i]! ? 0 : 1) + v);
      } else if (ph === 1) {
        const v = bcur[idx(j, 0, 0)]!; if (v < INF) best = Math.min(best, (cells[i]! ? 1 : 0) + v);
      } else {
        const v0 = bcur[idx(j, 0, 0)]!; if (v0 < INF) best = Math.min(best, (cells[i]! ? 1 : 0) + v0);
        if (j < k) {
          const len = clue[j]!; const nr = len - 1; const nph = nr === 0 ? 1 : 2; const nj = nr === 0 ? j + 1 : j;
          const v1 = bcur[idx(nj, nph, nr)]!; if (v1 < INF) best = Math.min(best, (cells[i]! ? 0 : 1) + v1);
        }
      }
      nd[idx(j, ph, r)] = best;
    }
    B[i] = nd; bcur = nd;
  }
  return { F, B, idx, S, W, k, n, clue };
}
function flipTableCost(t: FlipTables): number {
  return Math.min(t.F[t.n]![t.idx(t.k, 0, 0)]!, t.F[t.n]![t.idx(t.k, 1, 0)]!);
}
// Min flips to satisfy the clue if cell p is flipped (from the tables).
function flipCostAt(t: FlipTables, cells: Uint8Array, p: number): number {
  const { F, B, idx, W, k, clue } = t; const INF = 1e9;
  const flipped = cells[p]! ? 0 : 1;
  let best = INF;
  for (let j = 0; j <= k; j++) for (let ph = 0; ph < 3; ph++) for (let r = 0; r < W; r++) {
    const f = F[p]![idx(j, ph, r)]!; if (f >= INF) continue;
    if (ph === 2) {
      const nr = r - 1, nph = nr === 0 ? 1 : 2, nj = nr === 0 ? j + 1 : j;
      const v = B[p + 1]![idx(nj, nph, nr)]!; if (v < INF) best = Math.min(best, f + (flipped ? 0 : 1) + v);
    } else if (ph === 1) {
      const v = B[p + 1]![idx(j, 0, 0)]!; if (v < INF) best = Math.min(best, f + (flipped ? 1 : 0) + v);
    } else {
      const v0 = B[p + 1]![idx(j, 0, 0)]!; if (v0 < INF) best = Math.min(best, f + (flipped ? 1 : 0) + v0);
      if (j < k) {
        const len = clue[j]!; const nr = len - 1; const nph = nr === 0 ? 1 : 2; const nj = nr === 0 ? j + 1 : j;
        const v1 = B[p + 1]![idx(nj, nph, nr)]!; if (v1 < INF) best = Math.min(best, f + (flipped ? 0 : 1) + v1);
      }
    }
  }
  return best;
}
function clueOf01(cells: number[]): number[] {
  const out: number[] = []; let run = 0;
  for (const c of cells) { if (c) run++; else if (run > 0) { out.push(run); run = 0; } }
  if (run > 0) out.push(run);
  return out;
}
const cluesEqual = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
// True iff the 0/1 grid (1 = filled) satisfies every row and column clue.
function grid01Satisfies(w: number, h: number, rows: Clues, cols: Clues, grid: Uint8Array): boolean {
  for (let y = 0; y < h; y++) {
    const a: number[] = []; for (let x = 0; x < w; x++) a.push(grid[y * w + x]!);
    if (!cluesEqual(clueOf01(a), rows[y]!)) return false;
  }
  for (let x = 0; x < w; x++) {
    const a: number[] = []; for (let y = 0; y < h; y++) a.push(grid[y * w + x]!);
    if (!cluesEqual(clueOf01(a), cols[x]!)) return false;
  }
  return true;
}
function totalCost01(w: number, h: number, rows: Clues, cols: Clues, grid: Uint8Array): number {
  let t = 0;
  for (let y = 0; y < h; y++) {
    const a = new Uint8Array(w); for (let x = 0; x < w; x++) a[x] = grid[y * w + x]!;
    t += flipTableCost(lineFlipTables(a, rows[y]!));
  }
  for (let x = 0; x < w; x++) {
    const a = new Uint8Array(h); for (let y = 0; y < h; y++) a[y] = grid[y * w + x]!;
    t += flipTableCost(lineFlipTables(a, cols[x]!));
  }
  return t;
}

// Min-conflicts repair from the BP thresholded grid. Grid encoding: 1 filled, 0 empty.
function repairBP(w: number, h: number, rows: Clues, cols: Clues, belief: Float64Array, maxIter: number): { grid: Uint8Array; solved: boolean; total: number } {
  const grid = new Uint8Array(w * h);
  for (let i = 0; i < grid.length; i++) grid[i] = belief[i]! >= 0.5 ? 1 : 0;
  const rowCells = (y: number): Uint8Array => { const a = new Uint8Array(w); for (let x = 0; x < w; x++) a[x] = grid[y * w + x]!; return a; };
  const colCells = (x: number): Uint8Array => { const a = new Uint8Array(h); for (let y = 0; y < h; y++) a[y] = grid[y * w + x]!; return a; };
  const rowTab: FlipTables[] = new Array(h);
  const colTab: FlipTables[] = new Array(w);
  const rowCost = new Float64Array(h), colCost = new Float64Array(w);
  let total = 0;
  for (let y = 0; y < h; y++) { rowTab[y] = lineFlipTables(rowCells(y), rows[y]!); rowCost[y] = flipTableCost(rowTab[y]!); total += rowCost[y]!; }
  for (let x = 0; x < w; x++) { colTab[x] = lineFlipTables(colCells(x), cols[x]!); colCost[x] = flipTableCost(colTab[x]!); total += colCost[x]!; }
  let bestTotal = total; const bestGrid = grid.slice();
  const tabu = new Map<number, number>();
  let plateau = 0, walkIdx = 0;
  for (let iter = 0; iter < maxIter && total > 0; iter++) {
    if (total < bestTotal) { bestTotal = total; bestGrid.set(grid); }
    let badR = -1, badC = -1;
    for (let y = 0; y < h; y++) if (rowCost[y]! > 0) { badR = y; break; }
    for (let x = 0; x < w; x++) if (colCost[x]! > 0) { badC = x; break; }
    const cands: number[] = [];
    if (badR >= 0) for (let x = 0; x < w; x++) cands.push(badR * w + x);
    if (badC >= 0) for (let y = 0; y < h; y++) cands.push(y * w + badC);
    cands.sort((a, b) => Math.abs(belief[a]! - 0.5) - Math.abs(belief[b]! - 0.5));
    if (cands.length > 40) cands.length = 40;
    let bestDelta = Infinity, bestCell = -1; let bestRC: [number, number] | null = null;
    for (const c of cands) {
      if ((tabu.get(c) ?? -1) > iter) continue;
      const y = Math.floor(c / w), x = c % w;
      const nr = flipCostAt(rowTab[y]!, rowCells(y), x);
      const nc = flipCostAt(colTab[x]!, colCells(x), y);
      const delta = (nr - rowCost[y]!) + (nc - colCost[x]!);
      if (delta < bestDelta) { bestDelta = delta; bestCell = c; bestRC = [nr, nc]; if (delta < 0) break; }
    }
    if (bestCell < 0) { plateau++; if (plateau > 50) break; continue; }
    if (bestDelta > 0) {
      plateau++;
      // WalkSAT-style plateau move: every 3rd plateau iteration, flip the
      // least-confident candidate cell regardless of delta.
      if (plateau % 3 !== 0) { if (plateau > 2000) break; continue; }
      const c = cands[walkIdx++ % cands.length]!;
      const y = Math.floor(c / w), x = c % w;
      grid[c]! ^= 1;
      rowTab[y] = lineFlipTables(rowCells(y), rows[y]!);
      colTab[x] = lineFlipTables(colCells(x), cols[x]!);
      total += (flipTableCost(rowTab[y]!) - rowCost[y]!) + (flipTableCost(colTab[x]!) - colCost[x]!);
      rowCost[y] = flipTableCost(rowTab[y]!); colCost[x] = flipTableCost(colTab[x]!);
      tabu.set(c, iter + 7);
      continue;
    }
    plateau = 0;
    const y = Math.floor(bestCell / w), x = bestCell % w;
    grid[bestCell]! ^= 1;
    total += (bestRC![0] - rowCost[y]!) + (bestRC![1] - colCost[x]!);
    rowCost[y] = bestRC![0]; colCost[x] = bestRC![1];
    rowTab[y] = lineFlipTables(rowCells(y), rows[y]!);
    colTab[x] = lineFlipTables(colCells(x), cols[x]!);
    tabu.set(bestCell, iter + 7);
  }
  const g = bestTotal < total ? bestGrid : grid;
  const finalTotal = bestTotal < total ? bestTotal : total;
  return { grid: g, solved: finalTotal === 0 && grid01Satisfies(w, h, rows, cols, g), total: finalTotal };
}

// Enumerate valid line patterns within Hamming distance D of the current
// pattern (forward/backward min-flip DP + DFS enumeration). At most `limit`.
function enumPatterns(cells: Uint8Array, clue: number[], D: number, limit: number): Uint8Array[] {
  const n = cells.length, k = clue.length, INF = 1e9;
  const maxLen = Math.max(0, ...clue), W = maxLen + 1, S = (k + 1) * 3 * W;
  const idx = (j: number, ph: number, r: number): number => (j * 3 + ph) * W + r;
  const F: Float64Array[] = [];
  let cur = new Float64Array(S).fill(INF); cur[idx(0, 0, 0)] = 0; F.push(cur);
  for (let i = 0; i < n; i++) {
    const nd = new Float64Array(S).fill(INF);
    for (let j = 0; j <= k; j++) for (let ph = 0; ph < 3; ph++) for (let r = 0; r < W; r++) {
      const c = cur[idx(j, ph, r)]!; if (c >= INF) continue;
      if (ph === 2) {
        const nr = r - 1, nph = nr === 0 ? 1 : 2, nj = nr === 0 ? j + 1 : j;
        const nc = c + (cells[i]! ? 0 : 1);
        if (nc < nd[idx(nj, nph, nr)]!) nd[idx(nj, nph, nr)] = nc;
      } else if (ph === 1) {
        const nc = c + (cells[i]! ? 1 : 0);
        if (nc < nd[idx(j, 0, 0)]!) nd[idx(j, 0, 0)] = nc;
      } else {
        const nc = c + (cells[i]! ? 1 : 0);
        if (nc < nd[idx(j, 0, 0)]!) nd[idx(j, 0, 0)] = nc;
        if (j < k) {
          const len = clue[j]!; const nr = len - 1; const nph = nr === 0 ? 1 : 2; const nj = nr === 0 ? j + 1 : j;
          const nc2 = c + (cells[i]! ? 0 : 1);
          if (nc2 < nd[idx(nj, nph, nr)]!) nd[idx(nj, nph, nr)] = nc2;
        }
      }
    }
    F.push(nd); cur = nd;
  }
  const B: Float64Array[] = [];
  let bcur = new Float64Array(S).fill(INF); bcur[idx(k, 0, 0)] = 0; bcur[idx(k, 1, 0)] = 0; B[n] = bcur;
  for (let i = n - 1; i >= 0; i--) {
    const nd = new Float64Array(S).fill(INF);
    for (let j = 0; j <= k; j++) for (let ph = 0; ph < 3; ph++) for (let r = 0; r < W; r++) {
      let best = INF;
      if (ph === 2) {
        const nr = r - 1, nph = nr === 0 ? 1 : 2, nj = nr === 0 ? j + 1 : j;
        const v = bcur[idx(nj, nph, nr)]!; if (v < INF) best = Math.min(best, (cells[i]! ? 0 : 1) + v);
      } else if (ph === 1) {
        const v = bcur[idx(j, 0, 0)]!; if (v < INF) best = Math.min(best, (cells[i]! ? 1 : 0) + v);
      } else {
        const v0 = bcur[idx(j, 0, 0)]!; if (v0 < INF) best = Math.min(best, (cells[i]! ? 1 : 0) + v0);
        if (j < k) {
          const len = clue[j]!; const nr = len - 1; const nph = nr === 0 ? 1 : 2; const nj = nr === 0 ? j + 1 : j;
          const v1 = bcur[idx(nj, nph, nr)]!; if (v1 < INF) best = Math.min(best, (cells[i]! ? 0 : 1) + v1);
        }
      }
      nd[idx(j, ph, r)] = best;
    }
    B[i] = nd; bcur = nd;
  }
  const out: Uint8Array[] = [];
  const pat = new Uint8Array(n);
  const dfs = (i: number, j: number, ph: number, r: number, flips: number): void => {
    if (out.length >= limit) return;
    if (i === n) { if (j === k && (ph === 0 || ph === 1)) out.push(pat.slice()); return; }
    if (flips > D) return;
    const order = cells[i] === 1 ? [1, 0] : [0, 1];
    for (const v of order) {
      let nj = j, nph = ph, nr = r, ok = true;
      if (ph === 2) {
        if (v !== 1) ok = false;
        else { nr = r - 1; nph = nr === 0 ? 1 : 2; nj = nr === 0 ? j + 1 : j; }
      } else if (ph === 1) {
        if (v !== 0) ok = false; else { nph = 0; nr = 0; }
      } else {
        if (v === 0) { nph = 0; nr = 0; }
        else {
          if (j >= k) ok = false;
          else { const len = clue[j]!; nr = len - 1; nph = nr === 0 ? 1 : 2; nj = nr === 0 ? j + 1 : j; }
        }
      }
      if (!ok) continue;
      const nf = flips + (v === cells[i]! ? 0 : 1);
      if (nf > D) continue;
      if (B[i + 1]![idx(nj, nph, nr)]! > D - nf) continue;
      pat[i] = v;
      dfs(i + 1, nj, nph, nr, nf);
      if (out.length >= limit) return;
    }
  };
  dfs(0, 0, 0, 0, 0);
  return out;
}

// Whole-line pattern-move escape for a stalled repair: try replacing a bad
// line with a valid pattern at Hamming distance <= 4, keeping the move that
// most reduces total cost; then re-run the repair. At most 2 rounds.
function patternEscape(w: number, h: number, rows: Clues, cols: Clues, grid: Uint8Array, belief: Float64Array): { grid: Uint8Array; solved: boolean } {
  for (let round = 0; round < 2; round++) {
    const curTotal = totalCost01(w, h, rows, cols, grid);
    if (curTotal === 0) return { grid, solved: grid01Satisfies(w, h, rows, cols, grid) };
    const badR: number[] = [], badC: number[] = [];
    for (let y = 0; y < h; y++) {
      const a = new Uint8Array(w); for (let x = 0; x < w; x++) a[x] = grid[y * w + x]!;
      if (flipTableCost(lineFlipTables(a, rows[y]!)) > 0) badR.push(y);
    }
    for (let x = 0; x < w; x++) {
      const a = new Uint8Array(h); for (let y = 0; y < h; y++) a[y] = grid[y * w + x]!;
      if (flipTableCost(lineFlipTables(a, cols[x]!)) > 0) badC.push(x);
    }
    type Move = { newTotal: number; isRow: boolean; li: number; pat: Uint8Array };
    let best: Move | null = null;
    const consider = (isRow: boolean, li: number): void => {
      const len = isRow ? w : h;
      const cells = new Uint8Array(len);
      for (let i = 0; i < len; i++) cells[i] = isRow ? grid[li * w + i]! : grid[i * w + li]!;
      const clue = isRow ? rows[li]! : cols[li]!;
      const oldLineCost = flipTableCost(lineFlipTables(cells, clue));
      for (const D of [2, 3, 4]) {
        const pats = enumPatterns(cells, clue, D, 200);
        for (const pat of pats) {
          const changed: number[] = [];
          for (let i = 0; i < len; i++) if (pat[i] !== cells[i]!) changed.push(i);
          if (changed.length === 0) continue;
          let nt = curTotal - oldLineCost;
          if (isRow) {
            for (const x of changed) {
              const oldA = new Uint8Array(h); for (let y = 0; y < h; y++) oldA[y] = grid[y * w + x]!;
              const newA = new Uint8Array(h); for (let y = 0; y < h; y++) newA[y] = y === li ? pat[x]! : grid[y * w + x]!;
              nt += flipTableCost(lineFlipTables(newA, cols[x]!)) - flipTableCost(lineFlipTables(oldA, cols[x]!));
            }
          } else {
            for (const y of changed) {
              const oldA = new Uint8Array(w); for (let x = 0; x < w; x++) oldA[x] = grid[y * w + x]!;
              const newA = new Uint8Array(w); for (let x = 0; x < w; x++) newA[x] = x === li ? pat[y]! : grid[y * w + x]!;
              nt += flipTableCost(lineFlipTables(newA, rows[y]!)) - flipTableCost(lineFlipTables(oldA, rows[y]!));
            }
          }
          if (!best || nt < best.newTotal) best = { newTotal: nt, isRow, li, pat };
          if (nt === 0) return;
        }
        if (best && best.newTotal < curTotal) return;
      }
    };
    for (const y of badR) { consider(true, y); if (best && best.newTotal === 0) break; }
    if (!best || best.newTotal >= curTotal) {
      for (const x of badC) { consider(false, x); if (best && best.newTotal === 0) break; }
    }
    if (!best || best.newTotal >= curTotal) return { grid, solved: false };
    for (let i = 0; i < best.pat.length; i++) {
      if (best.isRow) grid[best.li * w + i] = best.pat[i]!;
      else grid[i * w + best.li] = best.pat[i]!;
    }
    if (best.newTotal === 0) return { grid, solved: grid01Satisfies(w, h, rows, cols, grid) };
    const r2 = repairBP(w, h, rows, cols, belief, 2000);
    grid = r2.grid;
    if (r2.solved) return { grid, solved: true };
  }
  return { grid, solved: grid01Satisfies(w, h, rows, cols, grid) };
}

// Try BP + repair on one puzzle. Returns the grid in entry encoding
// (1 empty, 2 filled) if it fully solves, else null.
function solveWithBP(w: number, h: number, rows: Clues, cols: Clues): Uint8Array | null {
  const belief = runBP(w, h, rows, cols);
  if (!belief) return null;
  const r = repairBP(w, h, rows, cols, belief, 4000);
  if (r.solved) {
    const out = new Uint8Array(w * h);
    for (let i = 0; i < out.length; i++) out[i] = r.grid[i]! === 1 ? 2 : 1;
    return grid01Satisfies(w, h, rows, cols, r.grid) ? out : null;
  }
  if (r.total > 6) return null;
  const esc = patternEscape(w, h, rows, cols, r.grid, belief);
  if (!esc.solved) return null;
  const out = new Uint8Array(w * h);
  for (let i = 0; i < out.length; i++) out[i] = esc.grid[i]! === 1 ? 2 : 1;
  return grid01Satisfies(w, h, rows, cols, esc.grid) ? out : null;
}


function gridText(w: number, h: number, grid: Uint8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < h; y++) {
    let s = '';
    for (let x = 0; x < w; x++) s += grid[y * w + x] === 2 ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

const ids = readdirSync(INPUT).sort();
// smallest first so easy puzzles finish early; output per id regardless of order
const parsed = ids.map((id) => {
  const p = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  return { id, ...p };
});
parsed.sort((a, b) => (a.w * a.h) - (b.w * b.h));
for (const p of parsed) {
  const area = p.w * p.h;
  const budget = area <= 900 ? 4000 : 2000;
  const solver = new Solver(p.w, p.h, p.rows, p.cols, budget);
  let { grid, solved } = solver.solve();
  if (!solved) {
    // Large puzzles: the propagation search leaves almost everything
    // unknown; belief propagation + min-conflicts repair solves most of
    // them. Only overwrite when it fully solves (verified).
    const alt = solveWithBP(p.w, p.h, p.rows, p.cols);
    if (alt) { grid = alt; solved = true; }
  }
  mkdirSync(join(OUTPUT, p.id), { recursive: true });
  writeFileSync(join(OUTPUT, p.id, 'solution.txt'), gridText(p.w, p.h, grid));
}
