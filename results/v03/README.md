# v0.3 validation on Snapdragon X2

## Recovery

On Linux 7.3.6-47-omarchy the CDSP remote processor reported running. No process was holding the FastRPC device before the checks. An ioctl trace of the raw checker recorded two successful buffer allocations followed by `FASTRPC_IOCTL_INIT_CREATE` (0xc0185205) returning errno 28, ENOSPC. The checker uses no GGUF. This failure occurs earlier than the [previous mapping failures](../decode/). Reducing the GGUF size alone cannot address this startup failure.

The standard eight-row runtime also failed the first strict load. Before and after that attempt, we saw 31 distinct DMA buffer inodes in readable same-user file descriptors, zero CDSP owners and 858 FastRPC module references. The module count is not a session count. IOMMU groups for CDSP expose reserved regions and the DMA-FQ domain type. They do not expose current free IOVA ranges here. The global DMA buffer table and kernel allocation traces were unavailable. A kernel-side leak, fragmentation and address-space exhaustion remain unconfirmed. We did not reset CDSP or restart the machine.

The actual failed Hexagon chat recovered on CPU and answered 17 + 25 correctly. Three independent CPU model loads with v0.2 Q5/Q6 answered 42 and exited cleanly. In interactive chat, a mapping failure triggers one attempt at partial placement. A session failure goes directly to CPU. Recovery closes all depth workers and replays completed history plus the pending question. Discard any partial reply printed before the retry notice. Benchmark tools stay strict.

```bash
python scripts/test-recovery.py
export DORY_MODEL=.local/v02/mixed/select.gguf DORY_UBATCH=64 GGML_HEXAGON_MBUF=128M,256M
python scripts/cool-run.py timeout -k 2 24 taskset -c 0-3 python scripts/check-reloads.py cpu
python scripts/cool-run.py timeout -k 2 24 taskset -c 0-3 python scripts/check-reloads.py rect
```

## Where generation time goes

The [one-loop measurements](../decode/) imply 35.17 ms per token for the control and 34.92 ms for dedicated decode. The microbenchmark saves 13 µs per recurrent operator. One loop visits 23 GDP layers, so 23 × 13 µs is about 0.30 ms per token, or 0.85% of the control time. This estimate explains the scale of the observed gain. Operator medians are a proxy for end-to-end costs.

The [earlier queue probe](../overnight/sync-times.csv) measured median idle synchronization of 0.104 µs, submission of 3.698 µs and completion wait of 618.21 µs for three steps after warm-up. Completion includes device work. This does not isolate application-level CPU–NPU synchronization. Matched two-, three- and four-loop decode measurements and fresh profiling are blocked at session creation.

## Experimental prefill

The [v81 patch](../../kernels/prefill.patch) compiled locally. It specializes FP16 Q/K/V, 96 heads, a single sequence, fused state copy and a 64 × 32 state. It processes prompt tiles of up to 16 GDP steps, preserving state across tile boundaries. It packs eight-lane results into a full HVX vector before scaling and storing. The same reduction is used in experimental decode. It reuses the double-buffered DMA layout. No speedup or accuracy claim is made for this build.

The pinned HMX path requires value width divisible by 64. Padding 32 to 64 doubles the state storage per head from 8 KiB to 16 KiB at FP32. The model selects every third GDP output, multiplies by a SiLU gate, then applies grouped RMS normalization and learned scaling before the dense projection. Direct projection fusion would have to preserve each step and coordinate multiple heads. Projection fusion and rectangular HMX remain open. The default stays on the previously tested eight-row runtime.

After CDSP recovery, run the strict load check first. Then use these short checks one at a time.

```bash
bash scripts/build-prefill.sh
bash scripts/check-prefill.sh
bash scripts/bench-decode.sh 1 2 3 4
```

The prefill checker compares 13 prompt and transition cases plus 35 decode cases against the control and checks trace tags 512–607. These checks have not run on CDSP yet.
