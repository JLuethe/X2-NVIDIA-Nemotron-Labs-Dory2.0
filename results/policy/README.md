# Selecting a backend and loop count before a request

[Selector](../../scripts/route.py) · [Replay and costs by backend and loop count](replay.json)

Run from the repository root. List only the backends that are already available. The selector returns a recommendation and leaves the running chat server alone.

```bash
python scripts/route.py 'Copy this label exactly' --input 32 --output 4
python scripts/route.py 'Copy this label exactly' --input 32 --output 100
python scripts/route.py 'Debug this expression' --available cpu --limit 3
```

The experimental policy assigns simple transformations one loop, code and unspecified tasks two, explanations three, and debugging or proof requests four. An explicit cap takes precedence. These rules are heuristics. The backend choice minimizes estimated prefill plus decode time for the supplied token counts. It uses the median per-token times from the saved 12-prompt runs. At one and two loops it switches to the 128+16 measurements for inputs of at least 80 tokens or replies of at least 12 tokens. Other lengths are extrapolations. It excludes model loading and switching costs.

For a 32-token prompt and four-token output budget, replay selected two loops on five prompts and one on seven. The corresponding recorded answers scored 12/12 in a summed 4.072 seconds. Always using two loops on Hexagon scored 12/12 in 5.101 seconds. This is an offline replay of development prompts used to design the policy. It provides no held-out evidence or live routing speedup. Fixed costs include the time spent on incorrect answers.

## Changing depth and speculative decoding

In the pinned llama.cpp revision, `src/models/dory2.cpp` expands the virtual layer map at model load. The graph then conditions even the first shared pass on both progress and total loop budget. A one-loop pass is therefore not an interchangeable prefix of a four-loop graph. Changing a request field on one running server cannot resize the cache or rebuild those conditions. Route before prefill to a separately initialized context with its own recurrent and KV state. Reprocess history when changing depth.

For speculative decoding, keep distinct draft and verifier states. Verify candidate tokens against the full-depth prefix and restore both states at the accepted boundary. The current rectangular kernel permits a single final state, so a rejected suffix would require replay or externally saved states. For 96 heads each rectangular state alone takes 786,432 bytes per layer per snapshot. Snapshot validation must also cover convolution and attention history. End-to-end acceptance and speed remain open.
