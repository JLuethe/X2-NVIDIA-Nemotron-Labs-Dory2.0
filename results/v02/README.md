# Dory X2 Select v0.2 experimental release

The 2.65 GB [GGUF](https://huggingface.co/Jpluethe/NVIDIA-Nemotron-Labs-Dory2.0-4B-Snapdragon-X2-GGUF/resolve/main/Dory2.0-4B-X2-Select-v0.2.gguf) increases precision for the output head and block 39 key projection. The smaller v0.1 remains available. The short tests establish no general accuracy advantage.

## Run on Linux ARM64

Set up CDSP access, FastRPC, the v81 build tools and MSM render node following [HEXAGON.md](../../HEXAGON.md). With the dependencies in place, run `./install.sh` at the project root. The installer checks the file hash, builds missing components locally and runs an HTP smoke check. A first source build can take several minutes.

- `./install.sh --mixed` installs the [optional Q5/Q6 variant](https://huggingface.co/Jpluethe/NVIDIA-Nemotron-Labs-Dory2.0-4B-Snapdragon-X2-GGUF/resolve/main/Dory2.0-4B-X2-Select-Q5-Q6-v0.2.gguf). Run `./dory --mixed 2` or `./dory --mixed auto`.
- `./dory 2` runs one two-loop worker. Use `./dory 1` for low latency.
- `./dory auto` chooses depth from the latest question. Type `/1` through `/4` to set a depth or `/auto` to resume automatic selection. Each depth starts a separate persistent worker on first use and consumes additional memory. Chat history is replayed as text. Each worker has its own recurrent state. Use `/new` to clear history or `/quit` to release the workers.
- `DORY_CACHE=last_loop ./dory 4` shares attention KV across loops. Use the default per-loop mode for quality comparisons.
- `bash scripts/package-runtime.sh` creates a local runtime archive under `.local/v02/` for a matching system with FastRPC installed. Keep the binary build local. The public release contains source and patches. The model and Qualcomm SDK headers are excluded from the runtime archive.

## Fixed-work performance

Tests ran sequentially on an ASUS Zenbook A16, Snapdragon X2 Elite Extreme, Linux ARM64, four threads pinned to cores 0–3, v81, per-loop cache and 4,096 context. The [raw benchmark report](benchmarks.json) includes tokens, hashes and both timed trials after one warm-up. Each request uses the same 32 input tokens and generates eight tokens greedily, with prompt reuse disabled. Times include the local HTTP request and exclude server startup. Rates are arithmetic means. Small differences need replication.

| v0.1 loops | CPU ms | Four rows ms | Eight rows ms | CPU tokens/s | Four rows tokens/s | Eight rows tokens/s |
|---:|---:|---:|---:|---:|---:|---:|
|1|765.3|424.1|426.2|22.69|29.50|29.06|
|2|1093.1|645.6|621.8|16.36|19.28|19.86|
|3|1438.0|857.0|831.4|12.59|14.53|14.87|
|4|1765.9|1063.9|1050.9|10.36|11.68|11.72|

Both row widths used the same compact DSP binary with MSM PRIME. The order alternated across depths. On this workload eight rows saved about 24 ms at two loops and cost 2 ms at one. Use `GGML_HEXAGON_GDN_SELECT=1` to force four rows and `2` for eight.

| v0.2 Select, eight rows | Prompt tokens/s | Generated tokens/s | Request ms |
|---|---:|---:|---:|
|Select, 1 loop|168.80|28.38|437.1|
|Select, 4 loops|68.23|11.74|1066.1|
|Q5/Q6, 1 loop|169.38|28.46|435.8|
|Q5/Q6, 4 loops|70.78|12.02|1035.4|

The two-layer hybrid failed to finish the 32+8 test within 20 seconds even with automatic operator offload disabled. In a **separate single 4+2 probe** at one loop on v0.1, full Hexagon took 100 ms, CPU 124 ms and hybrid 2,816 ms. Reserve hybrid for allocation failures. No prefill/decode migration was used.

## Dory experiments

* A one-loop draft and four-loop target both ran on HTP. The target accepted 10 of 10 proposed tokens across the two timed requests. Output token IDs matched the regular four-loop target. The repeated weather sentence is highly predictable. Speculation increased request time from 1,051 to 1,375 ms. A CPU draft timed out.
* Last-loop KV reduced the [four-loop KV buffer](cache.txt) from 240 to 96 MiB. Recurrent memory stayed at 49.22 MiB. Decode measured 11.62 tokens/s. The generated IDs matched on this prompt. The runtime keeps GDP and convolution state independent because each pass has different conditioning.
* A [four-loop v0.1 trace](dispatch.json) recorded 2,232 HMX operations including attention and matrix products, and 672 fused rectangular HVX updates with state copies. The pinned HMX recurrence requires the value dimension to be divisible by 64. Dory's 32-wide values fail that check. No rectangular HMX speedup is claimed.
* The [DMA patch](../../kernels/overlap.patch) queues the first tile alongside the state read and submits disjoint output and state writes before waiting. Replay keeps its scratch space until it finishes. Longer prompts already alternate between two input buffers. A three-step decode fits in one tile. This separate experiment retains the eight-row host ABI.

[Four alternating trials](overlap.json) reduced median three-step operator time from 78 to 71.5 microseconds. [Worker traces](workers.csv) recorded 22.18% DMA pending outside compute at three steps versus [26.54% previously](../recovery/workers-2.csv). Queue submission moved relative to the timers, so compare total time first. All [14 snapshot](snapshots.csv), [24 state-copy and sequence](compact.csv) and [10 extended](extended.csv) cases passed. The v0.1 two-loop 32+8 probe went from 621.8 to 616.2 ms, a 0.9% reduction in these two samples. Keep this small change experimental.

## Precision and calibration

The [builder](../../scripts/build-v02.py) copies whole tensors from verified BF16-derived variants. It selects the lower sampled four-loop reconstruction error from conventional and equally weighted loop-aware calibration, retaining conventional tensors on ties. It also writes a matching importance matrix for the 308 observed matrices. The [manifest](manifest.json) lists 638 conventional tensors, 134 combined V2 tensors and two Q8_0 overrides. The output head was Q6_K and the block 39 key projection was Q4_0. The original pilot calibration is reused. The larger corpus has yet to be collected.

Both [preview](smoke-preview.json) and [Select](smoke-select.json) scored 10/12 on the same one-loop, eight-row smoke test. Both missed the apples and Python slice questions. [Four development questions per depth](quality.json) use the archived BF16 answers. The copy question asks for the last three characters of AC-174. BF16 itself missed this question at all four depths. This small development set is unsuitable for a general quality ranking.

The [mixed trial](mixed-manifest.json) raised block 18’s recurrent output projection to Q6_K and block 30’s to Q5_0. Both ranked high in [weighted error](../recovery/weighted.csv). It scored [11/12](smoke-mixed.json) with the apples question corrected. All three builds and BF16 scored 12/16 on the four-depth checks. The mixed variant reproduced 16/16 BF16 answers, including four wrong ones. Select and preview each matched 15/16. On this eight-row backend all three answered the four-loop Python length question correctly. The older four-row preview answered 4. The evidence does not isolate the source of that change.

The [adaptive chat check](adaptive.txt) switched 1 → 4 → 1 and returned 7, 8 and 9. The installer was exercised with existing build artifacts, including a separately extracted runtime archive. A fresh source build and sustained performance remain untested for this release.

## Reproduction

Run these individually after installation, with the v0.1 preview from `scripts/download-x2.sh` and the original build tree. The draft copy requires the local GGUF Python environment from [calibration](../../calibration/). The comparison scripts write under `.local/v02/`.

```bash
bash scripts/compare-x2.sh 1 2 3 4
bash scripts/compare-x2.sh micro
export HTP_BUILD=rect-eight-dma THREADS=4
python scripts/cool-run.py .local/bench-env/bin/python scripts/draft.py
DORY_RESULTS=.local/v02/spec-htp python scripts/cool-run.py taskset -c 0-3 python scripts/x2.py htp --loops 4 --draft --quick
DORY_RESULTS=.local/v02/shared DORY_CACHE=last_loop python scripts/cool-run.py taskset -c 0-3 python scripts/x2.py htp --loops 4 --quick
for k in 1 2 3 4; do
    python scripts/cool-run.py taskset -c 0-3 python scripts/quality-v02.py "$k" --preview
    python scripts/cool-run.py taskset -c 0-3 python scripts/quality-v02.py "$k"
    python scripts/cool-run.py taskset -c 0-3 python scripts/quality-v02.py "$k" --mixed
done
for k in 1 4; do
    DORY_MODEL=.local/v02/mixed/select.gguf DORY_RESULTS=.local/v02/mixed-bench python scripts/cool-run.py taskset -c 0-3 python scripts/x2.py htp --loops "$k" --quick
    DORY_MODEL=.local/v02/select.gguf DORY_RESULTS=.local/v02/candidate python scripts/cool-run.py taskset -c 0-3 python scripts/x2.py htp --loops "$k" --quick
done
bash scripts/build-overlap.sh
bash scripts/profile-overlap.sh
HTP_BUILD=rect-overlap DORY_RESULTS=.local/v02/overlap-bench python scripts/cool-run.py taskset -c 0-3 python scripts/x2.py htp --loops 2 --quick
python scripts/report-v02.py
```
