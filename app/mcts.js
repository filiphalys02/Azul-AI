// MCTS (PUCT) dla Azul w przeglądarce. Port training/azul_mcts.py (to samo drzewo deterministyczne:
// koniec rundy = liść, następne dobieranie z worka nie jest przeszukiwane) + wsadowa ewaluacja liści
// z "virtual loss" (kilka liści naraz do jednego wywołania sieci).

import {N_ACT, S_LEN, FEAT_LEN, O_CUR, O_PHASE, applyAction, encode, legalMask, outcome} from './engine.js';

const K_NEW = 0, K_EXP = 1, K_LEAF = 2, K_VAL = 3, K_PEND = 4;
const MAX_DEPTH = 96;

export class Mcts {
  constructor(maxSims, {cPuct = 1.6, fpu = 0.15} = {}) {
    const M = maxSims + 4;
    this.M = M; this.cPuct = cPuct; this.fpu = fpu;
    this.E_N = new Int32Array(M * N_ACT);
    this.E_W = new Float32Array(M * N_ACT);
    this.E_P = new Float32Array(M * N_ACT);
    this.E_C = new Int32Array(M * N_ACT);
    this.nState = new Int16Array(M * S_LEN);
    this.nKind = new Int8Array(M);
    this.nVal = new Float32Array(M);
    this.pendKind = new Int8Array(M);
    this.mask = new Uint8Array(N_ACT);
    this.cnt = 0;
  }

  _state(node) { return this.nState.subarray(node * S_LEN, (node + 1) * S_LEN); }

  _newNode(stateSrc) {
    const node = this.cnt++;
    const o = node * N_ACT;
    this.E_N.fill(0, o, o + N_ACT);
    this.E_W.fill(0, o, o + N_ACT);
    this.E_P.fill(0, o, o + N_ACT);
    this.E_C.fill(-1, o, o + N_ACT);
    this.nState.set(stateSrc, node * S_LEN);
    return node;
  }

  _backup(path, leaf, v) {
    const lp = this._state(leaf)[O_CUR];
    for (let i = path.len - 1; i >= 0; i--) {
      const nd = path.nodes[i], a = path.acts[i];
      const sgn = this._state(nd)[O_CUR] === lp ? 1 : -1;
      this.E_N[nd * N_ACT + a] += 1;
      this.E_W[nd * N_ACT + a] += sgn * v;
    }
  }

  _vloss(path, d) {   // d = +1 (dodaj) / -1 (zdejmij)
    for (let i = 0; i < path.len; i++) {
      const idx = path.nodes[i] * N_ACT + path.acts[i];
      this.E_N[idx] += d;
      this.E_W[idx] -= d;
    }
  }

  /** {status: 'value' | 'need' | 'collision', leaf, path}. 'value': liść z gotową wartością już został propagowany. */
  _select() {
    const path = {nodes: new Int32Array(MAX_DEPTH), acts: new Int32Array(MAX_DEPTH), len: 0};
    let node = 0;
    for (;;) {
      const kind = this.nKind[node];
      if (kind === K_LEAF) { this._backup(path, node, this.nVal[node]); return {status: 'value', leaf: node, path}; }
      if (kind === K_PEND) return {status: 'collision', leaf: node, path};
      if (kind === K_NEW || kind === K_VAL) return {status: 'need', leaf: node, path};
      const st = this._state(node);
      legalMask(st, this.mask);
      const o = node * N_ACT;
      let totN = 0, totW = 0;
      for (let a = 0; a < N_ACT; a++) { totN += this.E_N[o + a]; totW += this.E_W[o + a]; }
      const q0 = (totN > 0 ? totW / totN : 0) - this.fpu;
      const sq = Math.sqrt(totN + 1);
      let best = -1e30, bestA = -1;
      for (let a = 0; a < N_ACT; a++) {
        if (!this.mask[a]) continue;
        const n = this.E_N[o + a];
        const q = n > 0 ? this.E_W[o + a] / n : q0;
        const sc = q + this.cPuct * this.E_P[o + a] * sq / (1 + n);
        if (sc > best) { best = sc; bestA = a; }
      }
      path.nodes[path.len] = node; path.acts[path.len] = bestA; path.len++;
      let child = this.E_C[o + bestA];
      if (child < 0) {
        child = this._newNode(st);
        const cs = this._state(child);
        applyAction(cs, bestA);
        const ph = cs[O_PHASE];
        if (ph === 2) { this.nKind[child] = K_LEAF; this.nVal[child] = outcome(cs, cs[O_CUR]); }
        else this.nKind[child] = ph === 1 ? K_VAL : K_NEW;
        this.E_C[o + bestA] = child;
      }
      node = child;
    }
  }

  _finish(leaf, pri, val) {
    if (this.pendKind[leaf] === K_NEW) {
      this.E_P.set(pri, leaf * N_ACT);
      this.nKind[leaf] = K_EXP;
    } else {
      this.nVal[leaf] = val;
      this.nKind[leaf] = K_LEAF;
    }
  }

  /**
   * state: Int16Array(S_LEN) w fazie 0; evalFn(feats Float32Array(k*FEAT), masks Uint8Array(k*N_ACT), k)
   * -> Promise<{pri: Float32Array(k*N_ACT), val: Float32Array(k)}>.
   * Zwraca {visits: Int32Array(N_ACT), q}.
   */
  async search(state, evalFn, sims, batch = 8, onProgress = null) {
    this.cnt = 0;
    const root = this._newNode(state);
    this.nKind[root] = K_NEW;
    this.nVal[root] = 0;
    {
      const feats = new Float32Array(FEAT_LEN), masks = new Uint8Array(N_ACT);
      encode(this._state(root), feats);
      legalMask(this._state(root), masks);
      const r = await evalFn(feats, masks, 1);
      this.E_P.set(r.pri.subarray(0, N_ACT), root * N_ACT);
      this.nKind[root] = K_EXP;
    }
    let done = 0;
    while (done < sims) {
      const leaves = [];
      while (leaves.length < batch && done + leaves.length < sims) {
        const r = this._select();
        if (r.status === 'value') { done++; if (done >= sims) break; continue; }
        if (r.status === 'collision') break;
        this.pendKind[r.leaf] = this.nKind[r.leaf];
        this.nKind[r.leaf] = K_PEND;
        this._vloss(r.path, +1);
        leaves.push(r);
      }
      if (leaves.length === 0) { done++; continue; }
      const k = leaves.length;
      const feats = new Float32Array(k * FEAT_LEN), masks = new Uint8Array(k * N_ACT);
      for (let j = 0; j < k; j++) {
        encode(this._state(leaves[j].leaf), feats.subarray(j * FEAT_LEN, (j + 1) * FEAT_LEN));
        legalMask(this._state(leaves[j].leaf), masks.subarray(j * N_ACT, (j + 1) * N_ACT));
      }
      const res = await evalFn(feats, masks, k);
      for (let j = 0; j < k; j++) {
        const {leaf, path} = leaves[j];
        this._vloss(path, -1);
        this._finish(leaf, res.pri.subarray(j * N_ACT, (j + 1) * N_ACT), res.val[j]);
        this._backup(path, leaf, res.val[j]);
        done++;
      }
      if (onProgress) onProgress(Math.min(1, done / sims));
    }
    const o = root * N_ACT;
    const visits = this.E_N.slice(o, o + N_ACT);
    let w = 0, n = 0;
    for (let a = 0; a < N_ACT; a++) { w += this.E_W[o + a]; n += visits[a]; }
    return {visits, q: n > 0 ? w / n : 0};
  }
}
