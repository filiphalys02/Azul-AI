// Worker: ładuje sieć (ONNX Runtime Web, WASM) i liczy ruchy AI poza głównym wątkiem.
// Protokół:  {type:'choose', id, state}  ->  {type:'move', id, action, q}
//            na starcie: {type:'ready', mode:'net'|'heuristic', info}

import * as ort from './vendor/ort.wasm.min.mjs';
import {Mcts} from './mcts.js';
import {FEAT_LEN, N_ACT, heuristicAction} from './engine.js';

ort.env.wasm.wasmPaths = new URL('./vendor/', import.meta.url).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

let session = null, cfg = {sims: 400, batch: 8, cPuct: 1.6, fpu: 0.15};
let mcts = null;

async function evalFn(feats, masks, k) {
  const out = await session.run({features: new ort.Tensor('float32', feats, [k, FEAT_LEN])});
  const logits = out.logits.data, val = out.value.data;
  const pri = new Float32Array(k * N_ACT);
  for (let j = 0; j < k; j++) {
    const o = j * N_ACT;
    let mx = -Infinity;
    for (let a = 0; a < N_ACT; a++) if (masks[o + a] && logits[o + a] > mx) mx = logits[o + a];
    let sum = 0;
    for (let a = 0; a < N_ACT; a++) if (masks[o + a]) { const e = Math.exp(logits[o + a] - mx); pri[o + a] = e; sum += e; }
    if (sum > 0) for (let a = 0; a < N_ACT; a++) pri[o + a] /= sum;
  }
  return {pri, val: Float32Array.from(val)};
}

const ready = (async () => {
  try {
    const r = await fetch(new URL('./model_config.json', import.meta.url).href, {cache: 'no-cache'});
    if (r.ok) cfg = {...cfg, ...(await r.json())};
  } catch (_) { /* domyślne ustawienia */ }
  try {
    session = await ort.InferenceSession.create(new URL('./model.onnx', import.meta.url).href,
      {executionProviders: ['wasm'], graphOptimizationLevel: 'all'});
    mcts = new Mcts(cfg.sims, {cPuct: cfg.cPuct, fpu: cfg.fpu});
    postMessage({type: 'ready', mode: 'net', info: {sims: cfg.sims}});
  } catch (e) {
    postMessage({type: 'ready', mode: 'heuristic', info: {reason: String((e && e.message) || e)}});
  }
})();

self.onmessage = async ev => {
  const m = ev.data;
  if (m.type !== 'choose') return;
  try {
    await ready;
    const state = Int16Array.from(m.state);
    if (!session) {
      postMessage({type: 'move', id: m.id, action: heuristicAction(state), q: 0});
      return;
    }
    const sims = m.sims || cfg.sims;
    const {visits, q} = await mcts.search(state, evalFn, sims, cfg.batch);
    let best = 0;
    for (let a = 1; a < N_ACT; a++) if (visits[a] > visits[best]) best = a;
    postMessage({type: 'move', id: m.id, action: best, q});
  } catch (e) {
    postMessage({type: 'error', id: m.id, message: String((e && e.message) || e)});
  }
};
