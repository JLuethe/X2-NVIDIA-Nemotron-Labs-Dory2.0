# CPU and Hexagon handoff investigation

The pinned llama.cpp revision is `c7a2009584dce855eb7dece379010e89f1ceb521`. The relevant host code is in `ggml/src/ggml-hexagon/ggml-hexagon.cpp`.

## Shared buffers

The backend allocates FastRPC shared memory with `rpcmem_alloc2`. The ordinary FP32 set/get paths use host copies. Tiled weights and lowered FP16 tensors instead require packing or unpacking. The generic synchronous buffer-copy callback returns false. The HTP device buffer and HTP host buffer expose different host-access capabilities. A shared physical address alone does not give a CPU graph a compatible tensor layout.

A first shared-state experiment should keep the convolution history, rectangular state and KV arrays in separate host-visible allocations with identical shape, dtype and strides. Check both backends accept each buffer type before placement. Fence each producer before the other backend reads its output. Compare the next token's full logits against a copy-based baseline.

## Overlap

The backend advertises asynchronous execution and events. Synchronizing a session calls `flush_sync`. The first generated token depends on the final prompt logits. The following decode also needs the prefix caches. A single sequence therefore cannot start decoding before those dependencies are ready. Potential overlap includes copying earlier layers' finished state while later prompt layers run, or preparing an independent request on the CPU. The former requires layer-level fences and protection against cache reuse. No speedup has been established.

## Transfer probe

Run `bash scripts/transfer.sh` after the rectangular build. The [probe](../../kernels/transfer.cpp) times synchronized set and get calls, checks each round trip, excludes allocation and discards one warm-up. It uses contiguous FP32 buffers sized to the GDP states or the byte equivalent of 128 active positions in the per-loop FP16 KV cache. The probe excludes convolution state, cache metadata, graph execution and live migration. Check CPU and NPU end-to-end parity separately.
