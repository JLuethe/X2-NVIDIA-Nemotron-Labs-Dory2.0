# Compact Hexagon prototype

This separate build reduces the 96-head operation's reported VTCM reservation from 617,472 to **274,432 bytes** across eight workers, a 55.6% reduction. Each worker uses one 8 KiB state, seven scratch vectors and two input/output tiles. The state stride remains 256-byte aligned relative to the base. Scalar gates and update coefficients use separate 128-byte slots. This saves on-chip space. End-to-end speed and chat quality are still open.

[Patch](../../kernels/compact.patch) · [1,915 stress cases](compact.csv) · [24 new checks](seq.csv) · [DSP records](trace.txt)

All 1,915 stress cases passed the same 0.0001 absolute error threshold. The additional tests compare every output and state element with a double-precision reference for 1, 3, 16, 17, 48 and 99 steps.

- 18 cases ran two, three and four sequences together. Each sequence has independent random inputs and state. The solver limits the product of steps and sequences to 4,096. This validates operator batching. Concurrent chat sessions still need a separate test.
- Six single-sequence cases used a contiguous state-tail copy into a separate cache tensor. The six two-output DSP records show that fusion wrote the cache directly. Each saved state was read back and checked. Indexed state gathers, aliasing in a live model and speculative replay need additional checks.
- The default kernel and GGUF remain unchanged. The prototype has only been validated at operator level.

After the [base rectangular build](../../kernels/README.md), run the following from the project root.

```bash
bash scripts/build-compact.sh
HTP_BUILD=rect-compact scripts/check-rect.sh --stress
HTP_BUILD=rect-compact GGML_HEXAGON_PROFILE=1 scripts/check-rect.sh --compact
```
