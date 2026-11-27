// Azul (2 graczy) - silnik zasad na płaskiej tablicy Int16Array. Port training/azul_env.py:
// ten sam układ stanu, kodowanie akcji i cech (zgodność sprawdza test_engine.py + make_parity_vectors.py).
//
// Akcja a = (src * 5 + kolor) * 6 + cel;  src 0..4 = fabryka, 5 = środek;  cel 0..4 = linia wzorca, 5 = linia kary.

export const N_COL = 5, N_FACT = 5, N_ACT = 180;
export const O_FACT = 0, O_CEN = 25, O_MARK = 30, O_BAG = 31, O_LID = 36, O_P = 41, PB = 23;
export const B_WALL = 0, B_LCOL = 5, B_LCNT = 10, B_FSLOT = 15, B_FCOL = 16, B_FMARK = 21, B_SCORE = 22;
export const O_CUR = 87, O_ROUND = 88, O_PHASE = 89, S_LEN = 90, FEAT_LEN = 161;
export const FLOOR_PEN = [1, 1, 2, 2, 2, 3, 3];

export const pbase = p => O_P + p * PB;
export const wallColor = (r, col) => (col - r + 5) % 5;     // kolor pola ściany (rząd r, kolumna col)
export const wallCol = (c, r) => (c + r) % 5;                // kolumna, w której kolor c leży w rzędzie r

export function newState(first = 0) {
  const s = new Int16Array(S_LEN);
  for (let c = 0; c < N_COL; c++) s[O_BAG + c] = 20;
  for (let p = 0; p < 2; p++) for (let r = 0; r < 5; r++) s[pbase(p) + B_LCOL + r] = -1;
  s[O_CUR] = first;
  s[O_PHASE] = 1;
  return s;
}

export function refill(s, rnd = Math.random) {
  let drawn = 0;
  for (let f = 0; f < N_FACT; f++) {
    for (let k = 0; k < 4; k++) {
      let tot = 0;
      for (let c = 0; c < N_COL; c++) tot += s[O_BAG + c];
      if (tot === 0) {
        for (let c = 0; c < N_COL; c++) { s[O_BAG + c] += s[O_LID + c]; s[O_LID + c] = 0; tot += s[O_BAG + c]; }
        if (tot === 0) break;
      }
      let r = Math.floor(rnd() * tot);
      if (r >= tot) r = tot - 1;
      let c = 0;
      while (r >= s[O_BAG + c]) { r -= s[O_BAG + c]; c++; }
      s[O_BAG + c]--;
      s[O_FACT + f * 5 + c]++;
      drawn++;
    }
  }
  s[O_MARK] = 1;
  s[O_ROUND]++;
  s[O_PHASE] = drawn === 0 ? 2 : 0;
}

export function legalMask(s, mask) {
  mask.fill(0);
  let n = 0;
  const base = pbase(s[O_CUR]);
  for (let src = 0; src < 6; src++) {
    for (let c = 0; c < N_COL; c++) {
      const cnt = src < 5 ? s[O_FACT + src * 5 + c] : s[O_CEN + c];
      if (cnt === 0) continue;
      for (let dest = 0; dest < 6; dest++) {
        let ok = true;
        if (dest < 5) {
          const lc = s[base + B_LCOL + dest];
          if (lc !== -1 && lc !== c) ok = false;
          else if (s[base + B_LCNT + dest] >= dest + 1) ok = false;
          else if ((s[base + B_WALL + dest] >> ((c + dest) % 5)) & 1) ok = false;
        }
        if (ok) { mask[(src * 5 + c) * 6 + dest] = 1; n++; }
      }
    }
  }
  return n;
}

export function placePoints(s, base, r, col) {
  const row = s[base + B_WALL + r];
  let h = 1, cc = col - 1;
  while (cc >= 0 && (row >> cc) & 1) { h++; cc--; }
  cc = col + 1;
  while (cc < 5 && (row >> cc) & 1) { h++; cc++; }
  let v = 1, rr = r - 1;
  while (rr >= 0 && (s[base + B_WALL + rr] >> col) & 1) { v++; rr--; }
  rr = r + 1;
  while (rr < 5 && (s[base + B_WALL + rr] >> col) & 1) { v++; rr++; }
  if (h === 1 && v === 1) return 1;
  return (h > 1 ? h : 0) + (v > 1 ? v : 0);
}

export function completeRows(s, p) {
  let n = 0;
  for (let r = 0; r < 5; r++) if (s[pbase(p) + B_WALL + r] === 31) n++;
  return n;
}

export function floorPenalty(slots) {
  let pen = 0;
  for (let i = 0; i < slots; i++) pen += FLOOR_PEN[i];
  return pen;
}

/** Bonusy końcowe gracza p z samej ściany: {rows, cols, colors, total}. */
export function bonuses(s, p) {
  const base = pbase(p);
  const rows = completeRows(s, p);
  let cols = 0, colors = 0;
  for (let col = 0; col < 5; col++) {
    let full = true;
    for (let r = 0; r < 5; r++) if (!((s[base + B_WALL + r] >> col) & 1)) full = false;
    if (full) cols++;
  }
  for (let c = 0; c < N_COL; c++) {
    let full = true;
    for (let r = 0; r < 5; r++) if (!((s[base + B_WALL + r] >> ((c + r) % 5)) & 1)) full = false;
    if (full) colors++;
  }
  return {rows, cols, colors, total: 2 * rows + 7 * cols + 10 * colors};
}

/** Podział punktów rundy dla UI (stan przed punktowaniem): [{gain, penalty}, {gain, penalty}] */
export function roundBreakdown(s) {
  const out = [];
  for (let p = 0; p < 2; p++) {
    const base = pbase(p);
    const tmp = Int16Array.from(s);
    let gain = 0;
    for (let r = 0; r < 5; r++) {
      if (tmp[base + B_LCNT + r] === r + 1) {
        const col = (tmp[base + B_LCOL + r] + r) % 5;
        tmp[base + B_WALL + r] |= 1 << col;
        gain += placePoints(tmp, base, r, col);
      }
    }
    out.push({gain, penalty: floorPenalty(s[base + B_FSLOT])});
  }
  return out;
}

function endRound(s, lastMover) {
  let nextFirst = 1 - lastMover;
  for (let p = 0; p < 2; p++) {
    const base = pbase(p);
    let pts = 0;
    for (let r = 0; r < 5; r++) {
      if (s[base + B_LCNT + r] === r + 1) {
        const c = s[base + B_LCOL + r];
        const col = (c + r) % 5;
        s[base + B_WALL + r] |= 1 << col;
        pts += placePoints(s, base, r, col);
        s[O_LID + c] += r;
        s[base + B_LCNT + r] = 0;
        s[base + B_LCOL + r] = -1;
      }
    }
    const pen = floorPenalty(s[base + B_FSLOT]);
    s[base + B_SCORE] = Math.max(0, s[base + B_SCORE] + pts - pen);
    for (let c = 0; c < N_COL; c++) { s[O_LID + c] += s[base + B_FCOL + c]; s[base + B_FCOL + c] = 0; }
    s[base + B_FSLOT] = 0;
    if (s[base + B_FMARK] === 1) { nextFirst = p; s[base + B_FMARK] = 0; }
  }
  s[O_CUR] = nextFirst;
  let over = false;
  for (let p = 0; p < 2; p++) if (completeRows(s, p) > 0) over = true;
  if (over) {
    for (let p = 0; p < 2; p++) s[pbase(p) + B_SCORE] += bonuses(s, p).total;
    s[O_PHASE] = 2;
  } else {
    s[O_PHASE] = 1;
  }
}

/** Kładzie kafelki; zwraca true, gdy rundy nie da się dalej grać (stół pusty) - wtedy wywołaj endRound(). */
export function placeAction(s, a) {
  const src = Math.floor(a / 30), c = Math.floor((a % 30) / 6), dest = a % 6;
  const p = s[O_CUR], base = pbase(p);
  let n;
  if (src < 5) {
    n = s[O_FACT + src * 5 + c];
    for (let k = 0; k < N_COL; k++) {
      if (k !== c) s[O_CEN + k] += s[O_FACT + src * 5 + k];
      s[O_FACT + src * 5 + k] = 0;
    }
  } else {
    n = s[O_CEN + c];
    s[O_CEN + c] = 0;
    if (s[O_MARK] === 1) {
      s[O_MARK] = 0;
      s[base + B_FMARK] = 1;
      if (s[base + B_FSLOT] < 7) s[base + B_FSLOT]++;
    }
  }
  let excess = n;
  if (dest < 5) {
    const free = dest + 1 - s[base + B_LCNT + dest];
    const k = Math.min(n, free);
    s[base + B_LCOL + dest] = c;
    s[base + B_LCNT + dest] += k;
    excess = n - k;
  }
  if (excess > 0) {
    const room = 7 - s[base + B_FSLOT];
    const t = Math.min(excess, room);
    s[base + B_FCOL + c] += t;
    s[base + B_FSLOT] += t;
    s[O_LID + c] += excess - t;
  }
  let total = 0;
  for (let k = 0; k < 25; k++) total += s[O_FACT + k];
  for (let k = 0; k < N_COL; k++) total += s[O_CEN + k];
  return total === 0;
}

export function finishRound(s, lastMover) { endRound(s, lastMover); }

export function applyAction(s, a) {
  const p = s[O_CUR];
  if (placeAction(s, a)) endRound(s, p);
  else s[O_CUR] = 1 - p;
}

export function outcome(s, p) {
  const a = s[pbase(p) + B_SCORE], b = s[pbase(1 - p) + B_SCORE];
  if (a > b) return 1;
  if (a < b) return -1;
  const ra = completeRows(s, p), rb = completeRows(s, 1 - p);
  return ra > rb ? 1 : ra < rb ? -1 : 0;
}

export function encode(s, out) {
  const me = s[O_CUR];
  let k = 0;
  for (let qi = 0; qi < 2; qi++) {
    const q = qi === 0 ? me : 1 - me;
    const base = pbase(q);
    for (let r = 0; r < 5; r++) {
      const row = s[base + B_WALL + r];
      for (let col = 0; col < 5; col++) out[k++] = (row >> col) & 1;
    }
    for (let r = 0; r < 5; r++) {
      const lc = s[base + B_LCOL + r];
      for (let c = 0; c < N_COL; c++) out[k++] = lc === c ? 1 : 0;
      out[k++] = s[base + B_LCNT + r] / (r + 1);
    }
    out[k++] = s[base + B_FSLOT] / 7;
    out[k++] = s[base + B_FMARK];
    out[k++] = s[base + B_SCORE] / 50;
  }
  for (let i = 0; i < 25; i++) out[k++] = s[O_FACT + i] / 4;
  for (let c = 0; c < N_COL; c++) out[k++] = s[O_CEN + c] / 6;
  out[k++] = s[O_MARK];
  for (let c = 0; c < N_COL; c++) out[k++] = s[O_BAG + c] / 20;
  for (let c = 0; c < N_COL; c++) out[k++] = s[O_LID + c] / 20;
  let table = 0;
  for (let i = 0; i < 25; i++) table += s[O_FACT + i];
  for (let c = 0; c < N_COL; c++) table += s[O_CEN + c];
  out[k++] = s[O_ROUND] / 6;
  out[k++] = s[O_PHASE] === 1 ? 1 : 0;
  out[k++] = table / 20;
  out[k++] = (s[pbase(me) + B_SCORE] - s[pbase(1 - me) + B_SCORE]) / 30;
  return k;
}

/** Prosty gracz zachłanny (tryb awaryjny bez modelu); identyczny z heuristic_action w Pythonie. */
export function heuristicAction(s) {
  const mask = new Uint8Array(N_ACT);
  legalMask(s, mask);
  const base = pbase(s[O_CUR]);
  let best = -1e9, bestA = 0;
  for (let a = 0; a < N_ACT; a++) {
    if (!mask[a]) continue;
    const src = Math.floor(a / 30), c = Math.floor((a % 30) / 6), dest = a % 6;
    const n = src < 5 ? s[O_FACT + src * 5 + c] : s[O_CEN + c];
    let slots = s[base + B_FSLOT], pen = 0, gain = 0, excess = n;
    if (src === 5 && s[O_MARK] === 1) {
      if (slots < 7) { pen += FLOOR_PEN[slots]; slots++; }
      pen -= 0.5;
    }
    if (dest < 5) {
      const free = dest + 1 - s[base + B_LCNT + dest];
      const k = Math.min(n, free);
      excess = n - k;
      if (s[base + B_LCNT + dest] + k === dest + 1) gain = placePoints(s, base, dest, (c + dest) % 5) + 1;
      else gain = 0.4 * k;
    }
    for (let i = 0; i < excess; i++) if (slots < 7) { pen += FLOOR_PEN[slots]; slots++; }
    const v = gain - pen;
    if (v > best + 1e-9) { best = v; bestA = a; }
  }
  return bestA;
}

/** Opis akcji do UI/logu. */
export function describeAction(s, a) {
  const src = Math.floor(a / 30), c = Math.floor((a % 30) / 6), dest = a % 6;
  const n = src < 5 ? s[O_FACT + src * 5 + c] : s[O_CEN + c];
  return {src, color: c, dest, count: n};
}
