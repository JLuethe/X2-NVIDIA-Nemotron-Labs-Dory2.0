# Snapdragon X2 overnight results

The released preview completed all 1,600 CPU requests. **Four loops solved the most tasks. Two loops took the least time per correct answer.** The 160% CPU quota limits these comparisons to this run. Full-model Hexagon startup failed during FastRPC allocation, so no NPU score is available. The four-versus-eight-row build also stopped because the container did not have the cpuset controller.

## Frozen CPU evaluation

[Scores by category](scores.json) · [Protocol and fixtures](../../evaluation/) · [Recompute scores](../../evaluation/report.py)

| Loops | Correct | Accuracy | Truncated | Seconds per correct |
|---:|---:|---:|---:|---:|
| 1 | 134/400 | 33.5% | 68 | 5.40 |
| 2 | 199/400 | 49.75% | 62 | 5.16 |
| 3 | 224/400 | 56% | 60 | 5.96 |
| 4 | 233/400 | 58.25% | 61 | 7.11 |

These are short synthetic tasks with repeated templates, fixed dialogue history and a 24-token reply limit. Truncations count as misses. The Python scorer checks arithmetic expressions with an isolated interpreter. Summed request wall time includes misses and excludes startup. Run `python evaluation/report.py results/overnight/cpu-k?.jsonl` to rescore the four files.

## Calibration and quantization

[Observation counts and hashes](imatrix.json) · [Pilot recipe](../../calibration/) · [Variant details](variants.json)

The 157 shared matrices recorded 384, 768, 1,152 and 1,536 observations at the four depths. All 151 other collected matrices stayed at 384. The combined V2 pilot averages the four per-channel means equally. Conventional calibration scored 11/12 and V2 scored 10/12 on the separate one-loop smoke test. Keep the preview as the default. These twelve prompts are too few to rank close variants confidently.

| Build | GB | Correct | Total seconds |
|---|---:|---:|---:|
| preview | 2.515 | 11/12 | 10.9 |
| conventional | 2.551 | 11/12 | 14.0 |
| head | 2.613 | 11/12 | 10.8 |
| gdp | 2.637 | 11/12 | 11.1 |
| q5rec | 2.692 | 11/12 | 22.7 |
| embedding | 2.716 | 11/12 | 10.8 |
| q6rec | 2.881 | 11/12 | 14.4 |
| q8 | 4.386 | 11/12 | 13.2 |
| pure | 2.329 | 10/12 | 10.6 |
| combined-v2 | 2.551 | 10/12 | 14.0 |
| attention | 2.591 | 10/12 | 11.1 |
| km | 2.694 | 10/12 | 15.3 |

The [weight screen](sensitivity.csv) measures relative reconstruction error on up to 64 rows of each of 774 tensors. Measuring task sensitivity to individual tensor changes remains open.

The [KL probe](kl.txt) compares each build with the same one-loop BF16 token prefixes. Only 15 predictions from one 32-token chunk contribute. The pinned tool omits aggregate statistics below 100 observations. The recorded values come from its per-chunk output.

## Cache, scheduling and transfers

[Benchmark trials](benchmarks.json) cover 1–18 CPU threads, six affinity configurations and both cache policies at all four depths. Each uses 128 input and 16 output tokens. At four loops, last-loop caching reduced allocated KV memory from 240 to 96 MiB. The median combined time was 6,919 ms versus 6,908 ms for per-loop caching. The recurrent allocation stayed at 49.22 MiB. Two CPU threads gave the lowest median in the unrestricted-affinity sweep under the CPU quota.

The [sync timings](sync-times.csv) record seed, steps, idle sync, asynchronous submission and completion wait in microseconds. After warm-up, median three-step idle sync was 0.104 µs, submission 3.698 µs and wait 618.21 µs. The wait includes device computation. [Arithmetic checks](sync.csv) passed. The [transfer probe](transfer.csv) timed byte-equivalent buffers only. Live recurrent and KV migration still require testing.
