// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
// Strategy: exact DP line solving (forward/backward feasibility per block) to a
// fixed point, then full backtracking search with a deterministic work budget.
// No clock reads anywhere: budgets are counted in line-solves, so two runs agree.
// Plain JavaScript in a .ts file (erasable syntax only) for Node 22.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Deterministic work budget: counts of line-solves. Set from calibration below.
let lineSolvesLeft = 0;
let lineSolvesUsed = 0;

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

/**
 * Solve one line exactly.
 * known[i]: 0 unknown, 1 filled, 2 empty. blocks: block lengths.
 * Returns { ok, forced, placements, fillCount }.
 *  forced[i]: 0 unknown, 1 filled, 2 empty -- every cell forced by the clue.
 *  placements: number of full placements (capped), fillCount[x]: placements
 *  with cell x filled.
 * Exact forcing (while counts stay below the cap): a cell is forced filled
 * iff it is filled in every full placement, forced empty iff in none.
 * Runs in O(k*n) via prefix/suffix sums; no clock reads.
 */
function lineDP(known, blocks) {
  const n = known.length;
  const k = blocks.length;
  const forced = new Int8Array(n);
  if (k === 0) {
    for (let i = 0; i < n; i++) if (known[i] === FILLED) return { ok: false };
    forced.fill(EMPTY);
    return { ok: true, forced, placements: 1, fillCount: new Float64Array(n), fwd: null, bwd: null, W: n + 1 };
  }
  const W = n + 1;
  const fPre = new Int32Array(W);
  const ePre = new Int32Array(W);
  for (let i = 0; i < n; i++) {
    fPre[i + 1] = fPre[i] + (known[i] === FILLED ? 1 : 0);
    ePre[i + 1] = ePre[i] + (known[i] === EMPTY ? 1 : 0);
  }
  const lastFill = new Int32Array(W);
  let last = -1;
  for (let s = 0; s <= n; s++) { lastFill[s] = last; if (s < n && known[s] === FILLED) last = s; }
  const firstFill = new Int32Array(W);
  let next = n;
  for (let p = n; p >= 0; p--) { firstFill[p] = next; if (p > 0 && known[p - 1] === FILLED) next = p - 1; }
  const noFill = (a, b) => fPre[b] - fPre[a] === 0;
  const noEmpty = (a, b) => ePre[b] - ePre[a] === 0;

  // Flat scratch: one allocation per array instead of one per block.
  const can = new Uint8Array(k * W);
  const fwd = new Uint8Array(k * W);
  const fCnt = new Float64Array(k * W);
  const bwd = new Uint8Array(k * W);
  const bCnt = new Float64Array(k * W);
  const pre = new Float64Array(n + 2);
  const preF = new Int32Array(n + 2);
  const suf = new Float64Array(n + 3);
  const sufF = new Int32Array(n + 3);

  for (let i = 0; i < k; i++) {
    const b = blocks[i];
    const base = i * W;
    for (let s = 0; s + b <= n; s++) {
      if (!noEmpty(s, s + b)) continue;
      if (s > 0 && known[s - 1] === FILLED) continue;
      if (i < k - 1) {
        if (s + b >= n || known[s + b] === FILLED) continue;
      } else if (!noFill(s + b, n)) continue;
      can[base + s] = 1;
    }
  }
  const CAP = 1e12;
  for (let i = 0; i < k; i++) {
    const base = i * W;
    const bp = i === 0 ? 0 : blocks[i - 1];
    pre.fill(0);
    preF.fill(0);
    if (i > 0) {
      const pb = (i - 1) * W;
      for (let t = 0; t <= n; t++) {
        pre[t + 1] = Math.min(CAP, pre[t] + fCnt[pb + t]);
        preF[t + 1] = preF[t] + fwd[pb + t];
      }
    }
    for (let s = 0; s <= n; s++) {
      if (!can[base + s]) continue;
      if (i === 0) {
        if (lastFill[s] < 0) { fwd[base + s] = 1; fCnt[base + s] = 1; }
        continue;
      }
      const hi = s - bp - 1;
      if (hi < 0) continue;
      const lo = lastFill[s] - bp;
      const c = preF[hi + 1] - (lo >= 0 ? preF[lo + 1] : 0);
      if (c > 0) {
        fwd[base + s] = 1;
        fCnt[base + s] = Math.min(CAP, pre[hi + 1] - (lo >= 0 ? pre[lo + 1] : 0));
      }
    }
  }
  for (let i = k - 1; i >= 0; i--) {
    const base = i * W;
    const b = blocks[i];
    suf.fill(0);
    sufF.fill(0);
    if (i < k - 1) {
      const nb = (i + 1) * W;
      for (let t = n; t >= 0; t--) {
        suf[t] = Math.min(CAP, suf[t + 1] + bCnt[nb + t]);
        sufF[t] = sufF[t + 1] + bwd[nb + t];
      }
    }
    for (let s = 0; s <= n; s++) {
      if (!can[base + s]) continue;
      if (i === k - 1) {
        if (firstFill[s + b] >= n) { bwd[base + s] = 1; bCnt[base + s] = 1; }
        continue;
      }
      const lo = s + b + 1;
      const hi = firstFill[s + b];
      if (lo > hi) continue;
      const c = sufF[lo] - sufF[hi + 1];
      if (c > 0) {
        bwd[base + s] = 1;
        bCnt[base + s] = Math.min(CAP, suf[lo] - suf[hi + 1]);
      }
    }
  }
  let total = 0;
  const lastBase = (k - 1) * W;
  for (let s = 0; s <= n; s++) {
    if (bwd[lastBase + s]) total = Math.min(CAP, total + fCnt[lastBase + s]);
  }
  if (total === 0) return { ok: false };
  const fillCount = new Float64Array(n);
  for (let i = 0; i < k; i++) {
    const base = i * W;
    const b = blocks[i];
    for (let s = 0; s <= n; s++) {
      if (!fwd[base + s] || !bwd[base + s]) continue;
      const w = fCnt[base + s] * bCnt[base + s];
      if (w === 0) continue;
      for (let x = s; x < s + b; x++) fillCount[x] += w;
    }
  }
  if (total < CAP) {
    for (let x = 0; x < n; x++) {
      if (fillCount[x] >= total) forced[x] = FILLED;
      else if (fillCount[x] <= 0) forced[x] = EMPTY;
      else forced[x] = UNKNOWN;
    }
  } else {
    // Counts saturated: fall back to the sound per-block intersection method.
    for (let x = 0; x < n; x++) {
      let filled = false;
      let covered = false;
      for (let i = 0; i < k; i++) {
        const base = i * W;
        let allCover = true;
        let anyCover = false;
        let anyFeas = false;
        for (let s = 0; s <= n; s++) {
          if (fwd[base + s] && bwd[base + s]) {
            anyFeas = true;
            if (s <= x && x < s + blocks[i]) anyCover = true;
            else allCover = false;
          }
        }
        if (anyCover) covered = true;
        if (anyFeas && allCover) { filled = true; break; }
      }
      forced[x] = filled ? FILLED : (covered ? UNKNOWN : EMPTY);
    }
  }
  return { ok: true, forced, placements: total, fillCount, fwd, bwd, W };
}


// Public line solver: counts one line-solve, returns the solved line.
function solveLine(known, blocks) {
  lineSolvesUsed++;
  const d = lineDP(known, blocks);
  return { ok: d.ok, forced: d.forced, placements: d.placements, fillCount: d.fillCount };
}

// Propagate exact line solving to a fixed point.
// Returns 'solved' | 'stuck' | 'contradiction' | 'budget'. Mutates grid.
// initR/initC are the initially dirty rows/columns (Uint8Array flags); when
// omitted every line starts dirty (the root call). Recursive calls pass only
// the lines touched by the branch: re-solving the whole grid per node was
// the dominant cost (a full cascade is ~50 ms on the big puzzles), while the
// parent grid is already at a fixed point, so only the touched lines can
// gain new deductions. This keeps the search's wall time in line with its
// line-solve budget.
function propagate(puzzle, grid, initR, initC) {
  const W = puzzle.width;
  const H = puzzle.height;
  const rowDirty = initR ? initR.slice() : new Uint8Array(H).fill(1);
  const colDirty = initC ? initC.slice() : new Uint8Array(W).fill(1);
  for (;;) {
    let anyChange = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      const known = new Int8Array(W);
      for (let x = 0; x < W; x++) known[x] = grid[y * W + x];
      if (--lineSolvesLeft < 0) return 'budget';
      const r = solveLine(known, puzzle.rows[y]);
      if (!r.ok) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (r.forced[x] !== UNKNOWN && grid[y * W + x] === UNKNOWN) {
          grid[y * W + x] = r.forced[x];
          colDirty[x] = 1;
          anyChange = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      const known = new Int8Array(H);
      for (let y = 0; y < H; y++) known[y] = grid[y * W + x];
      if (--lineSolvesLeft < 0) return 'budget';
      const r = solveLine(known, puzzle.cols[x]);
      if (!r.ok) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (r.forced[y] !== UNKNOWN && grid[y * W + x] === UNKNOWN) {
          grid[y * W + x] = r.forced[y];
          rowDirty[y] = 1;
          anyChange = true;
        }
      }
    }
    if (!anyChange) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return 'solved';
}

// Pick the branching cell: among the lines with the fewest unknown cells
// (cheap scan, no DP), evaluate at most 3 with exact placement counts and
// take the one with the fewest placements; inside it, the cell whose fill
// fraction is closest to 1/2. Evaluating every line per node was the main
// cost driver (100+ count-solves per node).
function pickBranch(puzzle, grid) {
  const W = puzzle.width;
  const H = puzzle.height;
  const cands = [];
  for (let y = 0; y < H; y++) {
    let unk = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) unk++;
    if (unk > 0) cands.push({ isRow: true, idx: y, unk });
  }
  for (let x = 0; x < W; x++) {
    let unk = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) unk++;
    if (unk > 0) cands.push({ isRow: false, idx: x, unk });
  }
  cands.sort((a, b) => a.unk - b.unk || (a.isRow === b.isRow ? a.idx - b.idx : a.isRow ? -1 : 1));
  let best = null;
  for (let c = 0; c < Math.min(3, cands.length); c++) {
    const cand = cands[c];
    let known;
    let blocks;
    if (cand.isRow) {
      known = new Int8Array(W);
      for (let x = 0; x < W; x++) known[x] = grid[cand.idx * W + x];
      blocks = puzzle.rows[cand.idx];
    } else {
      known = new Int8Array(H);
      for (let y = 0; y < H; y++) known[y] = grid[y * W + cand.idx];
      blocks = puzzle.cols[cand.idx];
    }
    if (--lineSolvesLeft < 0) break;
    const r = solveLine(known, blocks);
    if (!r.ok || r.placements <= 1) continue;
    if (best && r.placements >= best.placements) continue;
    const total = r.placements;
    let bx = -1;
    let bScore = 2;
    let bFirst = FILLED;
    for (let i = 0; i < known.length; i++) {
      if (known[i] !== UNKNOWN) continue;
      const frac = Math.min(1, Math.max(0, r.fillCount[i] / total));
      const score = Math.abs(frac - 0.5);
      if (score < bScore) {
        bScore = score;
        bx = i;
        bFirst = frac >= 0.5 ? FILLED : EMPTY;
      }
    }
    if (bx >= 0) {
      best = {
        placements: r.placements,
        pos: cand.isRow ? cand.idx * W + bx : bx * W + cand.idx,
        first: bFirst,
        isRow: cand.isRow,
        idx: cand.idx,
        known: known,
        blocks: blocks,
      };
    }
  }
  return best;
}


// Enumerate every placement of a line consistent with its known cells, in
// deterministic order, up to cap. A placement is an Int8Array of FILLED/EMPTY.
// Pruned by the line DP's forward/backward feasibility tables: the recursion
// only visits starts that take part in some full placement, so the work is
// O(cap * blocks * length) instead of wandering dead prefixes (an unpruned
// enumerator was the wall-time black hole: it is not counted in the
// line-solve budget, and a single call could run for seconds).
function enumPlacements(known, blocks, cap) {
  if (--lineSolvesLeft < 0) return [];
  const d = lineDP(known, blocks);
  if (!d.ok) return [];
  const n = known.length;
  const k = blocks.length;
  const W = d.W;
  const out = [];
  function rec(i, pos, cells) {
    if (out.length >= cap) return;
    if (i === k) {
      for (let x = pos; x < n; x++) if (known[x] === FILLED) return;
      const c = cells.slice();
      for (let x = pos; x < n; x++) c[x] = EMPTY;
      out.push(c);
      return;
    }
    const b = blocks[i];
    for (let s = pos; s + b <= n; s++) {
      if (out.length >= cap) return;
      if (!d.fwd[i * W + s] || !d.bwd[i * W + s]) continue;
      const c2 = cells.slice();
      for (let x = pos; x < s; x++) c2[x] = EMPTY;
      for (let x = s; x < s + b; x++) c2[x] = FILLED;
      if (i < k - 1) c2[s + b] = EMPTY;
      rec(i + 1, i < k - 1 ? s + b + 1 : s + b, c2);
    }
  }
  rec(0, 0, new Int8Array(n));
  return out;
}

const LINE_BRANCH_CAP = 2000;

let searchNodes = 0;
// Depth-first search with full backtracking. Returns true when solved.
// grid is mutated to the solution on success.
function search(puzzle, grid, dirtyR, dirtyC) {
  searchNodes++;
  const status = propagate(puzzle, grid, dirtyR, dirtyC);
  if (status === 'solved') return true;
  if (status !== 'stuck') return false;
  // Note: single-cell probing was tried and removed: on these puzzles one
  // guessed cell barely cascades, so a probe round eats the whole budget
  // without deductions. Line-placement branching below is the search.
  const branch = pickBranch(puzzle, grid);
  if (!branch || lineSolvesLeft < 0) return false;
  if (branch.placements <= LINE_BRANCH_CAP) {
    // Branch on the whole line: try each of its placements in order.
    const pls = enumPlacements(branch.known, branch.blocks, LINE_BRANCH_CAP);
    const dR = new Uint8Array(puzzle.height);
    const dC = new Uint8Array(puzzle.width);
    if (branch.isRow) { dR[branch.idx] = 1; dC.fill(1); }
    else { dC[branch.idx] = 1; dR.fill(1); }
    for (const p of pls) {
      if (lineSolvesLeft < 0) return false;
      const g = grid.slice();
      if (branch.isRow) {
        for (let x = 0; x < puzzle.width; x++) g[branch.idx * puzzle.width + x] = p[x];
      } else {
        for (let y = 0; y < puzzle.height; y++) g[y * puzzle.width + branch.idx] = p[y];
      }
      if (search(puzzle, g, dR, dC)) { grid.set(g); return true; }
      if (lineSolvesLeft < 0) return false;
    }
    return false;
  }
  // Too many placements to enumerate: fall back to single-cell branching.
  const other = branch.first === FILLED ? EMPTY : FILLED;
  const by = Math.floor(branch.pos / puzzle.width);
  const bx = branch.pos % puzzle.width;
  const dR = new Uint8Array(puzzle.height);
  dR[by] = 1;
  const dC = new Uint8Array(puzzle.width);
  dC[bx] = 1;
  const g1 = grid.slice();
  g1[branch.pos] = branch.first;
  if (search(puzzle, g1, dR, dC)) { grid.set(g1); return true; }
  if (lineSolvesLeft < 0) return false;
  const g2 = grid.slice();
  g2[branch.pos] = other;
  if (search(puzzle, g2, dR, dC)) { grid.set(g2); return true; }
  return false;
}

function solveOne(puzzle, budget) {
  const grid = new Int8Array(puzzle.width * puzzle.height);
  lineSolvesLeft = budget;
  lineSolvesUsed = 0;
  searchNodes = 0;
  const ok = search(puzzle, grid);
  return { grid, solved: ok, lineSolves: lineSolvesUsed, nodes: searchNodes };
}

function main() {
  const ids = readdirSync(I).sort();
  for (const id of ids) {
    const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    const area = puzzle.width * puzzle.height;
    // Work budget scales with puzzle size, capped: the big tiers never solved
    // in 4 drawn sets x 6 puzzles (0/24), so their budget only buys wall time.
    // Cap keeps a whole set near ~12 s here, leaving room for a slower
    // sandbox against the 60 s wall. Small tiers use only ~300 solves each.
    const budget = Math.min(4000 + area * 12, 30000);
    const res = solveOne(puzzle, budget);
    const { grid } = res;
    if (process.env.MAKEFUN_STATS) console.error(id, 'solved=' + res.solved, 'lineSolves=' + res.lineSolves + '/' + budget, 'nodes=' + res.nodes);
    const lines = [];
    for (let y = 0; y < puzzle.height; y++) {
      let s = '';
      for (let x = 0; x < puzzle.width; x++) s += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
      lines.push(s);
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
  }
}

main();
