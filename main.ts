// Nonogram solver: exact line DP + belief propagation + agreement
// decimation + depth-first search. Plain JavaScript, Node 22.
// Deterministic: every budget is counted in work units (line solves and
// belief-propagation line passes), never in wall-clock time, so two runs
// write the same bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0, F = 1, E = 2;

// Reused scratch, grown to the largest line seen.
let FW = new Uint8Array(0), BW = new Uint8Array(0);
let PF = new Int32Array(0), PE = new Int32Array(0);
let FM = new Int32Array(0), CE = new Uint8Array(0);
function scratch(L, k) {
  if (FW.length < (k + 1) * (L + 1)) FW = new Uint8Array((k + 1) * (L + 1));
  if (BW.length < (k + 1) * (L + 2)) BW = new Uint8Array((k + 1) * (L + 2));
  if (PF.length < L + 1) { PF = new Int32Array(L + 1); PE = new Int32Array(L + 1); }
  if (FM.length < L + 1) FM = new Int32Array(L + 1);
  if (CE.length < L) CE = new Uint8Array(L);
}

// Forward/backward placement tables for one line, into the scratch buffers.
// FW[j*(L+1)+i]: first j blocks fit in the first i cells.
// BW[j*(L+2)+i]: blocks j..k-1 fit in cells [i, L).
// Returns false when no placement fits. Also leaves PF/PE prefix counts.
function lineDP(ln, cl) {
  const L = ln.length, k = cl.length;
  scratch(L, k);
  PF[0] = 0; PE[0] = 0;
  for (let i = 0; i < L; i++) {
    PF[i + 1] = PF[i] + (ln[i] === F ? 1 : 0);
    PE[i + 1] = PE[i] + (ln[i] === E ? 1 : 0);
  }
  const W1 = L + 1, W2 = L + 2;
  for (let i = 0; i <= L; i++) FW[i] = PF[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = cl[j - 1], b = j * W1;
    for (let i = 0; i <= L; i++) {
      let ok = 0;
      if (i > 0 && FW[b + i - 1] && ln[i - 1] !== F) ok = 1;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && PE[i] - PE[s] === 0) {
          if (j === 1) ok = FW[s] ? 1 : 0;
          else if (s >= 1 && ln[s - 1] !== F && FW[(j - 1) * W1 + s - 1]) ok = 1;
        }
      }
      FW[b + i] = ok;
    }
  }
  if (!FW[k * W1 + L]) return false;
  for (let i = 0; i <= L; i++) BW[k * W2 + i] = PF[L] - PF[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = cl[j], b = j * W2;
    for (let i = L; i >= 0; i--) {
      let ok = 0;
      if (i < L && ln[i] !== F && BW[b + i + 1]) ok = 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && PE[e] - PE[i] === 0) {
          if (j === k - 1) ok = BW[k * W2 + e] ? 1 : 0;
          else if (e < L && ln[e] !== F && BW[(j + 1) * W2 + e + 1]) ok = 1;
        }
      }
      BW[b + i] = ok;
    }
  }
  return true;
}

// Solve one line exactly: every placement of `cl` consistent with the known
// cells of `ln` is weighed; `out` gets the cells all placements agree on.
// Returns false when no placement fits (contradiction).
function lineSolve(ln, cl, out) {
  const L = ln.length, k = cl.length;
  if (!lineDP(ln, cl)) return false;
  const W1 = L + 1, W2 = L + 2;
  const noE = (a, b) => PE[b] - PE[a] === 0;
  for (let c = 0; c < L; c++) {
    if (ln[c] === F) { CE[c] = 0; continue; }
    let e = 0;
    for (let j = 0; j <= k; j++) if (FW[j * W1 + c] && BW[j * W2 + c + 1]) { e = 1; break; }
    CE[c] = e;
  }
  for (let i = 0; i <= L; i++) FM[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = cl[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      const left = j === 0 ? (FW[s] ? 1 : 0)
        : (s >= 1 && ln[s - 1] !== F && FW[j * W1 + s - 1] ? 1 : 0);
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? (BW[k * W2 + e] ? 1 : 0)
        : (e < L && ln[e] !== F && BW[(j + 1) * W2 + e + 1] ? 1 : 0);
      if (!right) continue;
      FM[s]++; FM[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += FM[c];
    if (ln[c] !== U) { out[c] = ln[c]; continue; }
    const f = run > 0, e = CE[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? U : f ? F : E;
  }
  return true;
}

// Block lengths of a strided line of a full grid.
function clueOf(g, off, stride, n) {
  const o = [];
  let r = 0;
  for (let i = 0; i < n; i++) {
    if (g[off + i * stride] === F) r++;
    else if (r > 0) { o.push(r); r = 0; }
  }
  if (r > 0) o.push(r);
  return o;
}

function verify(p, g) {
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < p.H; y++) if (!same(clueOf(g, y * p.W, 1, p.W), p.rows[y])) return false;
  for (let x = 0; x < p.W; x++) if (!same(clueOf(g, x, p.W, p.H), p.cols[x])) return false;
  return true;
}

// Line solving to a fixed point on `g` (changed in place), counting each
// line solve against work. Returns 'solved', 'stuck' or 'contradiction'.
function propagate(p, g, work) {
  const W = p.W, H = p.H;
  const dr = new Uint8Array(H).fill(1), dc = new Uint8Array(W).fill(1);
  const rb = new Int8Array(W), ro = new Int8Array(W);
  const cb = new Int8Array(H), co = new Int8Array(H);
  for (let changed = true; changed;) {
    changed = false;
    for (let y = 0; y < H; y++) {
      if (!dr[y]) continue;
      dr[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) { rb[x] = g[y * W + x]; if (!rb[x]) unk++; }
      if (!unk) continue;
      if (++work.n > work.cap) return 'stuck';
      if (!lineSolve(rb, p.rows[y], ro)) return 'contradiction';
      for (let x = 0; x < W; x++) if (ro[x] !== rb[x]) { g[y * W + x] = ro[x]; dc[x] = 1; changed = true; }
    }
    for (let x = 0; x < W; x++) {
      if (!dc[x]) continue;
      dc[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { cb[y] = g[y * W + x]; if (!cb[y]) unk++; }
      if (!unk) continue;
      if (++work.n > work.cap) return 'stuck';
      if (!lineSolve(cb, p.cols[x], co)) return 'contradiction';
      for (let y = 0; y < H; y++) if (co[y] !== cb[y]) { g[y * W + x] = co[y]; dr[y] = 1; changed = true; }
    }
  }
  for (let i = 0; i < g.length; i++) if (!g[i]) return 'stuck';
  return verify(p, g) ? 'solved' : 'contradiction';
}

// Weighted line DP for belief propagation. `pin[c]` is the incoming
// probability that cell c is filled (from the other factor); `out[c]` is
// this factor's message: P(cell c filled | the line's clue, other cells'
// messages). Forward/backward weight tables with prefix products, O(kL).
let FF = new Float64Array(0), BB = new Float64Array(0);
let PWF = new Float64Array(0), PWE = new Float64Array(0);
let ZWF = new Int32Array(0), ZWE = new Int32Array(0), DD = new Float64Array(0);
function lineBelief(ln, cl, pin, out, work) {
  const L = ln.length, k = cl.length;
  if (FF.length < (k + 1) * (L + 1)) FF = new Float64Array((k + 1) * (L + 1));
  if (BB.length < (k + 1) * (L + 2)) BB = new Float64Array((k + 1) * (L + 2));
  if (PWF.length < L + 1) {
    PWF = new Float64Array(L + 1); PWE = new Float64Array(L + 1);
    ZWF = new Int32Array(L + 1); ZWE = new Int32Array(L + 1);
  }
  if (DD.length < L + 1) DD = new Float64Array(L + 1);
  const WF = new Float64Array(L), WE = new Float64Array(L);
  PWF[0] = 1; PWE[0] = 1; ZWF[0] = 0; ZWE[0] = 0;
  for (let c = 0; c < L; c++) {
    let pr = pin[c]; if (pr < 0.001) pr = 0.001; else if (pr > 0.999) pr = 0.999;
    const wf = ln[c] === E ? 0 : pr, we = ln[c] === F ? 0 : 1 - pr;
    WF[c] = wf; WE[c] = we;
    PWF[c + 1] = PWF[c] * (wf > 0 ? wf : 1); ZWF[c + 1] = ZWF[c] + (wf === 0 ? 1 : 0);
    PWE[c + 1] = PWE[c] * (we > 0 ? we : 1); ZWE[c + 1] = ZWE[c] + (we === 0 ? 1 : 0);
  }
  const prodF = (a, b) => ZWF[b] - ZWF[a] > 0 ? 0 : PWF[b] / PWF[a];
  const prodE = (a, b) => ZWE[b] - ZWE[a] > 0 ? 0 : PWE[b] / PWE[a];
  const W1 = L + 1, W2 = L + 2;
  work.n++;
  for (let i = 0; i <= L; i++) FF[i] = prodE(0, i);
  for (let j = 1; j <= k; j++) {
    const len = cl[j - 1], b = j * W1;
    for (let i = 0; i <= L; i++) {
      let v = i > 0 ? FF[b + i - 1] * WE[i - 1] : 0;
      const s = i - len;
      if (s >= 0) {
        const bp = prodF(s, i);
        if (bp > 0) {
          if (j === 1) v += FF[s] * bp;
          else if (s >= 1) v += FF[(j - 1) * W1 + s - 1] * WE[s - 1] * bp;
        }
      }
      FF[b + i] = v;
    }
  }
  const Z = FF[k * W1 + L];
  if (!(Z > 0)) {
    for (let c = 0; c < L; c++) out[c] = ln[c] === F ? 1 : ln[c] === E ? 0 : 0.5;
    return;
  }
  for (let i = 0; i <= L; i++) BB[k * W2 + i] = prodE(i, L);
  for (let j = k - 1; j >= 0; j--) {
    const len = cl[j], b = j * W2;
    for (let i = L; i >= 0; i--) {
      let v = i < L ? WE[i] * BB[b + i + 1] : 0;
      const e = i + len;
      if (e <= L) {
        const bp = prodF(i, e);
        if (bp > 0) {
          if (j === k - 1) v += bp * BB[k * W2 + e];
          else if (e < L) v += bp * WE[e] * BB[(j + 1) * W2 + e + 1];
        }
      }
      BB[b + i] = v;
    }
  }
  for (let c = 0; c < L; c++) {
    let e = 0;
    for (let j = 0; j <= k; j++) e += FF[j * W1 + c] * BB[j * W2 + c + 1];
    out[c] = e; // empty weight, reused below
  }
  for (let i = 0; i <= L; i++) DD[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = cl[j];
    for (let s = 0; s + len <= L; s++) {
      const bp = prodF(s, s + len);
      if (bp === 0) continue;
      const left = j === 0 ? FF[s] : (s >= 1 ? FF[j * W1 + s - 1] * WE[s - 1] : 0);
      if (left === 0) continue;
      const e = s + len;
      const right = j === k - 1 ? BB[k * W2 + e] : (e < L ? WE[e] * BB[(j + 1) * W2 + e + 1] : 0);
      if (right === 0) continue;
      const contrib = left * bp * right;
      DD[s] += contrib; DD[e] -= contrib;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += DD[c];
    if (ln[c] === F) { out[c] = 1; continue; }
    if (ln[c] === E) { out[c] = 0; continue; }
    const fw = WF[c] > 0 ? run / WF[c] : 0, ew = out[c];
    out[c] = fw + ew > 0 ? fw / (fw + ew) : 0.5;
  }
}

// Belief propagation over the grid: row and column factors exchange
// messages for a fixed number of rounds, damped, warm-started from the
// parent node's messages. Returns [rowMsg, colMsg].
function bp(p, g, rounds, warm, work, damp) {
  const W = p.W, H = p.H, N = W * H;
  const rowMsg = warm ? Float64Array.from(warm[0]) : new Float64Array(N).fill(0.5);
  const colMsg = warm ? Float64Array.from(warm[1]) : new Float64Array(N).fill(0.5);
  for (let i = 0; i < N; i++) {
    if (g[i] === F) { rowMsg[i] = 1; colMsg[i] = 1; }
    else if (g[i] === E) { rowMsg[i] = 0; colMsg[i] = 0; }
    else if (!warm) { rowMsg[i] = 0.5; colMsg[i] = 0.5; }
  }
  const pin = new Float64Array(Math.max(W, H)), out = new Float64Array(Math.max(W, H));
  const rb = new Int8Array(W), cb = new Int8Array(H);
  for (let r = 0; r < rounds; r++) {
    let maxCh = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) { rb[x] = g[y * W + x]; pin[x] = colMsg[y * W + x]; }
      lineBelief(rb, p.rows[y], pin, out, work);
      for (let x = 0; x < W; x++) {
        const nv = (1 - damp) * rowMsg[y * W + x] + damp * out[x];
        const d = Math.abs(nv - rowMsg[y * W + x]);
        if (d > maxCh) maxCh = d;
        rowMsg[y * W + x] = nv;
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) { cb[y] = g[y * W + x]; pin[y] = rowMsg[y * W + x]; }
      lineBelief(cb, p.cols[x], pin, out, work);
      for (let y = 0; y < H; y++) {
        const nv = (1 - damp) * colMsg[y * W + x] + damp * out[y];
        const d = Math.abs(nv - colMsg[y * W + x]);
        if (d > maxCh) maxCh = d;
        colMsg[y * W + x] = nv;
      }
    }
    if (maxCh < 1e-4) break;
  }
  return [rowMsg, colMsg];
}

// Depth-first search with belief-propagation guidance. At each stuck node:
// run BP, fix every cell both factors agree is near-certain (agreement
// decimation), and otherwise branch on the most certain cell, likeliest
// value first. All budgets are work counts, so the run is deterministic.
function dfs(p, g, work, depth, warm, damp, rr, rw) {
  for (;;) {
    const s = propagate(p, g, work);
    if (s === 'solved') return true;
    if (s !== 'stuck' || work.n > work.cap) return false;
    const m = bp(p, g, depth === 0 ? rr : rw, warm, work, damp);
    const rowMsg = m[0], colMsg = m[1];
    const batch = [];
    for (let i = 0; i < g.length; i++) {
      if (g[i] !== U) continue;
      const r = rowMsg[i], c = colMsg[i];
      if (r > 0.99 && c > 0.99) batch.push([i, F]);
      else if (r < 0.01 && c < 0.01) batch.push([i, E]);
    }
    if (batch.length) {
      const h = g.slice();
      for (const [i, v] of batch) h[i] = v;
      if (dfs(p, h, work, depth + 1, m, damp, rr, rw)) { g.set(h); return true; }
      if (work.n > work.cap) return false;
      // The batch was wrong somewhere; fall through to single-cell
      // branching on the unbatched grid (sound, but slower).
    }
    warm = m;
    let best = -1, bestConf = -1, bestVal = F;
    for (let i = 0; i < g.length; i++) {
      if (g[i] !== U) continue;
      const r = rowMsg[i], c = colMsg[i];
      const b = (r * c) / ((r * c) + ((1 - r) * (1 - c)));
      const conf = Math.abs(b - 0.5);
      if (conf > bestConf) { bestConf = conf; best = i; bestVal = b > 0.5 ? F : E; }
    }
    if (best < 0) return false;
    for (const v of [bestVal, 3 - bestVal]) {
      const h = g.slice(); h[best] = v;
      if (dfs(p, h, work, depth + 1, m, damp, rr, rw)) { g.set(h); return true; }
      if (work.n > work.cap) return false;
    }
    return false;
  }
}

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    W, H,
    rows: lines.slice(1, 1 + H).map(clue),
    cols: lines.slice(1 + H, 1 + H + W).map(clue),
  };
}

function gridText(p, g) {
  let s = '';
  for (let y = 0; y < p.H; y++) {
    for (let x = 0; x < p.W; x++) s += g[y * p.W + x] === F ? '#' : '.';
    s += '\n';
  }
  return s;
}

// Whole-set work budget in work units (line solves + belief passes). Each
// puzzle gets a fair share of what is left (up to 2x), but a reserve is
// held back for the puzzles still to come, so one hard puzzle cannot
// starve the rest. The total never depends on the clock, so both
// executions agree.
const TOTAL_WORK = 450000;
const work = { n: 0, cap: TOTAL_WORK };
const RESERVE_PER_CELL = 25;

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => ({
  id,
  p: parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')),
}));
const reserve = puzzles.map((x) => RESERVE_PER_CELL * x.p.W * x.p.H);
for (let i = 0; i < puzzles.length; i++) {
  const { id, p } = puzzles[i];
  const left = TOTAL_WORK - work.n;
  const rem = puzzles.length - i;
  const share = Math.ceil(left / rem);
  let later = 0;
  for (let j = i + 1; j < puzzles.length; j++) later += reserve[j];
  let alloc = Math.min(share * 2, left - later);
  if (alloc < share) alloc = Math.min(share, left);
  if (alloc < 0) alloc = 0;
  work.cap = work.n + alloc;
  const g = new Int8Array(p.W * p.H);
  dfs(p, g, work, 0, null, 0.5, 12, 6);
  work.cap = TOTAL_WORK;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(p, g));
}
