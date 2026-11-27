# Azul AI

Play **Azul** (2 players) against a neural network, right in your browser - no install, no server.

**Play:** https://filiphalys02.github.io/Azul-AI/

- You and the AI play standard two-player Azul: 5 colors, 5 factories, the base-game (colored) wall, floor penalties and
  end-of-game bonuses.
- You are the bottom player. The starting player of the first round is random; afterwards the player who took the
  first-player marker starts.
- The higher final score wins; a tie is broken by the number of completed rows.
- Works on desktop and on phones.
- Interface languages: English (default) and Polish. The **RULES** button links to the game rules on Wikipedia.

## How the AI plays

| | |
|---|---|
| Model | Residual MLP (13.6M parameters: 512 wide, 12 blocks, LayerNorm + GELU) on a 161-dim state vector; heads: policy (180 actions), win value, score difference |
| Search | MCTS (PUCT) with the network as prior and value; ~400 simulations per move, leaf batching with virtual loss |
| Runtime | Entirely client-side: ONNX Runtime Web (WebAssembly) in a Web Worker; the model file is ~54 MB, so the first load takes a moment |

The network was trained purely by AlphaZero-style self-play (MCTS-improved policy targets and game outcomes), after a short
imitation warm-up on a greedy heuristic player. There is no human game data. If `app/model.onnx` cannot be loaded,
the page falls back to a simple greedy heuristic and says so in the header badge.

Actions are encoded as `(source * 5 + color) * 6 + destination`: source = factory 0–4 or center 5, destination = pattern
line 0–4 or floor 5 (180 in total).

## Strength

Evaluation during training: 200 games, MCTS with 100 simulations per move, sides alternated, against two reference players.

| Opponent | Win rate of the network |
|---|---|
| Random player | 100% |
| Greedy heuristic (takes the best immediate-points move) | ~96% (range 94–99% across checkpoints; average score ≈ 62 : 46 for the initial imitation model) |

Notes:
- Win rates against the heuristic plateaued at ~0.96 after the first few dozen training iterations; further training mostly
  improved the value estimates rather than the win rate against such a weak opponent.
- The browser uses 400 simulations per move (more than the 100 used in the evaluation above); you can change it with `?sims=N`
  in the URL (e.g. `?sims=100` on a slow device).
- The in-browser rules engine is a port of the Python training engine and was checked for step-by-step parity
  (1265 steps, 0 mismatches).

## Training code

The code used to train the network (and the training logs) is **not publicly available**.
If you are interested in it, or have questions about the model, feel free to get in touch via my GitHub profile
([@filiphalys02](https://github.com/filiphalys02)).

## Run locally

The app is a static site (ES modules + Web Worker), so it needs to be served over HTTP (it will not work from `file://`):

```bash
python -m http.server 8000 -d app
# open http://127.0.0.1:8000/
```

## Credits

- Game: *Azul* by Michael Kiesling (Plan B Games / Next Move Games). This is an unofficial fan project.
- Inference: [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) (MIT license), bundled in `app/vendor/`.
