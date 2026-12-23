# Snapdragon X2 engineering preview

The [experimental 64 × 32 HVX path](kernels/) now runs the gated delta update on the NPU. This page documents the original control build unless stated otherwise.

## Opt-in HMX and HVX preview

The [preview build and results](results/v05/) use Select Q5/Q6 and a custom FastRPC allocator. The launcher selects padded HMX for eligible prompts and HVX for recurrent decode. It also caches learned loop projections. The standard installer alone does not build this preview. See the [operator error measurements](results/v05/#raw-operator-times-in-microseconds) before using the HMX path.

## First results

On the 48 GB Zenbook A16 the custom GGUF produced the same answer text on Oryon and Hexagon for all 48 requests. The two devices made the same mistake at one loop, returning `snapdragon` for `print('snapdragon'[:4])`. Both returned `snap` at higher loop counts. The test used four host threads, thinking off, per-loop caches and the v81 build with link-time optimization disabled. All eight servers exited cleanly.

| Loops | Oryon correct | Hexagon assisted correct | Answer text matches |
|---|---:|---:|---:|
| 1 | 11/12 | 11/12 | 12/12 |
| 2 | 12/12 | 12/12 | 12/12 |
| 3 | 12/12 | 12/12 | 12/12 |
| 4 | 12/12 | 12/12 | 12/12 |

[Raw responses](results/x2/) include developer timings recorded with other workloads active. Do not use these timings for speed comparisons. This is a functionality check on twelve repeated questions. The broader evaluation and precision comparisons remain open.

## Try the published preview

Run `bash scripts/build.sh` and `bash scripts/download-x2.sh` from this repository. For the CPU path, try `THREADS=4 python3 scripts/x2.py cpu --loops 2 --count 2`. For Hexagon, follow the FastRPC setup below and build the v81 libraries.

```bash
export HTP_BUILD=fast THREADS=4
LTO=0 bash scripts/hexagon-build.sh
python3 scripts/x2.py htp --loops 2 --count 2
python3 scripts/x2.py htp --loops 2 --serve 8080
```

The last command starts an OpenAI-compatible server at `http://127.0.0.1:8080/v1` with model name `dory`. Use Ctrl+C to stop it. Set `DORY_API_KEY` before starting to require an API key. The loop count is set at launch in this runtime.

## Design

The experiment asks whether Hexagon v81 can reduce prompt time enough to outweigh CPU fallbacks and transfers on Dory. Compare Oryon and Hexagon with the same quantized file. The reference is the [BF16 CPU run](RUN.md).

The custom candidate starts from NVIDIA's BF16 file. Q4_0 covers 232 matrices, including the main shared projections. Q8_0 covers 235 conditioning, adapter and state-update matrices. The output head uses Q6_K. All 306 F32 tensors stay F32. Check the actual weights with [the layout report](results/x2/layout.json). The name `loop-q8` refers only to those control matrices.

The first target is a hybrid run. Dory's [delta update](https://github.com/shan18/llama.cpp/blob/c7a2009584dce855eb7dece379010e89f1ceb521/src/models/dory2.cpp#L294-L315) has 64 key dimensions and 32 value dimensions per head. The pinned [Hexagon check](https://github.com/shan18/llama.cpp/blob/c7a2009584dce855eb7dece379010e89f1ceb521/ggml/src/ggml-hexagon/htp-kparams.cpp#L566-L578) requires equal widths for this operation. The experimental patch handles rectangular state strides separately and keeps the original square path.

## Build locally

Complete the build and download steps in [RUN.md](RUN.md). Use the native Linux X2 environment with Podman, x86-64 container emulation, the Snapdragon toolchain image and working CDSP access. The Hexagon build uses the same source tree as the CPU runtime. Only the v81 DSP library is built in the container. The host plugin is compiled natively.

```bash
bash scripts/quantize-x2.sh
PYTHONPATH=../gguf-precision-lab python3 scripts/check_layout.py
bash scripts/hexagon-build.sh
```

The optional layout check uses [GGUF Precision Lab](https://github.com/JLuethe/gguf-precision-lab/tree/c45b9bdc9dd6ca286a5856c9a370457996c59cd1) in a sibling directory. For rapid kernel iteration, build with `LTO=0 HTP_BUILD=fast bash scripts/hexagon-build.sh` and set `HTP_BUILD=fast` for the test. Keep the two builds in separate directories.

Use the [Decision project's FastRPC procedure](https://github.com/JLuethe/snapdragon-x2-nemotron-decision/tree/main/third_party/fastrpc) and set `FASTRPC_LIB` to the directory containing the resulting libcdsprpc.so. The launcher also recognizes the existing sibling Decision checkout. Run as the ordinary desktop user. Confirm read/write access to the nonsecure CDSP device before testing.

## Test

```bash
export THREADS=4
python3 scripts/x2.py htp --loops 1 --count 2
for device in cpu htp; do
    for k in 1 2 3 4; do
        python3 scripts/x2.py "$device" --loops "$k"
    done
    python3 scripts/x2.py "$device" --loops 1 --bench
done
```

New test results go to `.local/results/x2/` by default. Use `DORY_RESULTS` to select a different output folder. The launcher requires a model buffer on HTP0 for the Hexagon run. Review the raw logs in `.local/` to check placement and fallbacks. A device listing alone does not demonstrate acceleration. The fixed-length probe uses one warm-up and three measured trials with 128 prompt tokens and 16 generated tokens. Use it to choose follow-up experiments. The release benchmark uses longer inputs and more trials.

## FastRPC allocation failures

On Linux X2 with libdrm headers, an accessible MSM render node at `/dev/dri/renderD128` and the existing FastRPC setup, build a separate host plugin. Start with the rectangular build from `bash scripts/build-rect.sh`. The following commands keep its original plugin intact.

```bash
python3 scripts/cool-run.py bash scripts/build-dma.sh
HTP_BUILD=rect-dma THREADS=2 python3 scripts/cool-run.py python3 scripts/x2.py htp --loops 1 --bench
HTP_BUILD=rect-dma THREADS=2 ./chat 4
```

The [host patch](kernels/msm-prime.patch) allocates buffers of at least 4 MiB as write-combined MSM GEM objects, exports PRIME DMA-BUF descriptors and maps them into the process. Smaller allocations still use rpcmem. FastRPC transports operations to Hexagon. This option checks the driver name and fails if the render node is unavailable. It requires no changes to device permissions. See [on-device checks and limitations](results/recovery/).

If HTP0 reports `rpcmem_alloc failed` and the MSM path is unavailable, try partial offload.

```bash
./chat 2 --low-memory
HTP_BUILD=rect THREADS=2 python3 scripts/x2.py htp --low-memory --loops 1 --count 1
```

The second command needs the rectangular build. This mode requests two offload
layers, keeps the output projection on CPU, bypasses the host buffer and fixes
the microbatch at 16 even if `DORY_UBATCH` is set. Most work stays on the CPU.
It reduces FastRPC memory demand and can still fail if shared memory is scarce.

The smoke and benchmark launcher checks for positive HTP0 model placement.
Hybrid results include `offload: hybrid` and use a `-hybrid` filename suffix.
Keep these measurements separate from full offload. The default remains full
offload with no automatic retry.

## Prior work

- [Decision](https://github.com/JLuethe/snapdragon-x2-nemotron-decision) supplied the FastRPC build and v81 workflow. Its RoPE and SwiGLU changes target different operations from Dory's attention and squared ReLU.
- [HexEngine Lab](https://github.com/JLuethe/snapdragon-x2-hexengine-lab) motivates separate checks for prompt speed, output agreement and clean session shutdown.
- The [Qwen experiments](https://github.com/JLuethe/S16-Qwen4-35B-A3B) motivate measuring prompt and generation time separately before choosing device placement.

Only our scripts and original documentation use MIT. NVIDIA's model terms and third-party runtime, SDK and FastRPC licenses apply separately. No vendor libraries are committed.

## Which operations run on the NPU?

A separate two-loop probe with link-time optimization enabled logged [Hexagon profile records](results/x2/profile.json) for matrix multiplication, flash attention, fused state-space convolution, ReLU and squaring. No gated delta update appeared in the DSP records. This agrees with the backend's width restriction above. The counts include server warm-up. They show operator coverage, not time spent. The 2,196.06 MiB HTP0 model buffer excludes 216 MiB in the HTP0-HOST buffer.

```bash
bash scripts/hexagon-build.sh
HTP_BUILD=hexagon GGML_HEXAGON_PROFILE=1 THREADS=4 python3 scripts/x2.py htp --loops 2 --count 2
python3 scripts/profile.py
```

## Select v0.2

The [release notes and short benchmark results](results/v02/) describe the eight-row MSM build. With this repository checked out and the prerequisites above in place, run `./install.sh`. It requires Python 3.11 or later, curl, Git, CMake, a C++ compiler, libdrm headers, Podman with amd64 emulation and access to CDSP and MSM. Set `FASTRPC_LIB` for both installation and chat if using an external FastRPC directory. Keep `./chat` for the original preview. The new launcher uses `./dory`.

### X2 FastRPC allocation experiment

When the system DMA heap is unavailable, internal rpcmem requests can still use the FastRPC allocation ioctl even with the large-buffer host patch. On our X2 the module reference count increased by three after each full model launch. [The post-boot trial](results/v04/) found no increase across ten loads after moving these requests to MSM PRIME.

Start with the configured Decision FastRPC working tree described above, including the DSP queue changes, and libdrm headers. Build a private copy with `scripts/build-rpc-prime.sh /path/to/fastrpc-x2`. Run the printed export in the same shell before launching the tests. It selects the experimental library only for that environment. Unset FASTRPC_LIB to restore automatic discovery. This patch assumes an MSM device at /dev/dri/renderD128. It does not reclaim references from past runs.

For a short strict reload on an existing source build with the v0.2 Select control, run the following.

```bash
DORY_MODEL=.local/v02/mixed/select.gguf DORY_CACHE=per_loop THREADS=4 \
  HTP_BUILD=rect-eight-dma GGML_HEXAGON_GDN_SELECT=2 DORY_UBATCH=64 \
  GGML_HEXAGON_MBUF=128M,256M python scripts/cool-run.py timeout -k 2 25 \
  taskset -c 0-3 python scripts/snapdragon.py --reload rect
```

For persistent use in this checkout only, after exporting the tested library path run `ln -s "$FASTRPC_LIB" .local/v04/rpc-lib`. The X2 runner and rectangular operator tools look for that opt-in symlink before using the sibling project. An explicit FASTRPC_LIB still takes priority. To undo this choice, unlink that symlink and unset FASTRPC_LIB. Append `--check-refs` to a hardware reload command to fail if the global driver count rises after unload. Other programs using the driver can affect this check.
