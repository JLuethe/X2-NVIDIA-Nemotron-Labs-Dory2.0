# Snapdragon X2 engineering plan

[Current status](README.md#current-status) · [Kernel measurements](results/rect/summary.json) · [Evaluation protocol](PLAN.md)

**67 of 80 tasks complete.** [Overnight results](results/overnight/) include 1,600 CPU responses, four calibration matrices and the combined V2 pilot. [Short X2 checks](results/recovery/) cover full offload with MSM PRIME, four-loop drift and the eight-row comparison. Broader cross-backend evaluation remains open.

Keep `HTP_BUILD=fast` as the control and `HTP_BUILD=rect` as the candidate. For every comparison, record the source revision, model hash, loop count, device placement, power source and workload. A checked task links to evidence. The existing 34 operator cases and 12 repeated prompts are starting points.

## Phase 1 — Validate the custom kernel

Before optimizing, compare outputs and saved states with an independent recurrence. Use new development prompts and keep the final evaluation separate.

- [x] 1. Compare all four loop counts with BF16 on additional prompts. [Results](results/phase1/)
- [x] 2. Run 1,000 randomized kernel correctness tests with reproducible seeds. [Results](results/phase1/)
- [x] 3. Test zero, random and previously accumulated recurrent states. [Results](results/phase1/)
- [x] 4. Test very small and large activation values. [Results](results/phase1/)
- [x] 5. Measure numerical error accumulation across consecutive updates. [Results](results/phase1/)
- [x] 6. Test token lengths immediately before, at and after each supported 16-step DMA tile boundary. [Results](results/phase1/)
- [x] 7. Validate FP16 intermediate accuracy, including input rounding. [Exactly representable inputs](results/rect/types.txt) are the first control. [Results](results/phase1/)
- [x] 8. Test multi-turn conversation state preservation and reset. [Results](results/phase1/)
- [x] 9. Verify unsupported tensor shapes fall back correctly, including the resulting CPU outputs. [Results](results/phase1/)
- [x] 10. Run continuous inference for one hour and report failures, drift, temperatures and throughput. [Results](results/phase1/#one-hour-stability-test)

## Phase 2 — Optimize the 64 × 32 Hexagon kernel

Use identical inputs and a single change per comparison. Retain a change only if it passes the numerical checks and improves a measured workload.

- [x] 11. Profile individual kernel execution times by shape and execution stage. [Results](results/phase2/)
- [x] 12. Measure HVX vector utilization. [Evidence](results/phase2/)
- [x] 13. Measure DMA transfer overhead separately from computation. [Evidence](results/recovery/)
- [ ] 14. Optimize recurrent-state memory alignment.
- [x] 15. Investigate overlap from double-buffered DMA transfers. [Evidence](results/phase2/)
- [x] 16. Compare processing four and eight rows simultaneously. [Evidence](results/recovery/)
- [ ] 17. Optimize vector reduction operations.
- [x] 18. Reduce intermediate memory allocations. [Evidence](results/compact/)
- [x] 19. Tune on-chip VTCM allocation. [Evidence](results/compact/)
- [ ] 20. Benchmark otherwise identical rectangular builds with link-time optimization enabled and disabled.

## Phase 3 — Advanced NPU acceleration

Trace actual DSP execution, CPU fallback and synchronization. Compare each new operation against the reference before enabling it in chat.

- [x] 21. Investigate HMX matrix acceleration for rectangular states. [Evidence](results/phase2/)
- [ ] 22. Develop a specialized prompt-processing kernel.
- [x] 23. Develop a specialized token-generation kernel. [Evidence](results/decode/)
- [x] 24. Investigate fusing recurrent-state updates with output projections. [Evidence](results/phase2/)
- [x] 25. Implement rectangular state-copy fusion. [Evidence](results/compact/)
- [x] 26. Investigate direct recurrent-cache writes. [Evidence](results/compact/)
- [x] 27. Support multiple concurrent sequences and verify isolation. [Evidence](results/compact/)
- [x] 28. Investigate rectangular state snapshots and restore behavior. [Evidence](results/recovery/)
- [ ] 29. Profile every remaining CPU fallback on the test workloads.
- [x] 30. Measure CPU–NPU synchronization overhead. [Evidence](results/overnight/)

## Phase 4 — Hybrid Snapdragon inference

Compare time to first token and total response time including state transfers. Report the prompt and reply lengths where each backend wins.

- [ ] 31. Benchmark NPU prefill with CPU generation.
- [ ] 32. Measure recurrent-state migration costs.
- [ ] 33. Measure KV cache migration costs.
- [x] 34. Investigate shared-buffer inference. [Evidence](results/hybrid/)
- [x] 35. Test CPU thread counts from 1 through 18. [Evidence](results/overnight/)
- [x] 36. Benchmark Oryon core affinity configurations. [Evidence](results/overnight/)
- [x] 37. Investigate overlapping CPU and NPU operations. [Evidence](results/hybrid/)
- [ ] 38. Benchmark Adreno GPU attention acceleration.
- [ ] 39. Compare CPU, NPU, GPU and hybrid execution on matched inputs.
- [x] 40. Develop automatic backend selection based on workload. [Evidence](results/policy/)

## Phase 5 — Next-generation mixed-precision quantization

Start every build from the same verified BF16 checkpoint. Record tensor exceptions, file size, accuracy and latency. Keep the published preview as a control.

- [ ] 41. Measure sensitivity of all 774 tensors.
- [x] 42. Build a pure Q4_0 control where supported. [Evidence](results/phase5/)
- [x] 43. Build a standard Q4_K_M comparison. [Evidence](results/phase5/)
- [x] 44. Build a Q8_0 quality reference. [Evidence](results/phase5/)
- [x] 45. Compare Q5 and Q6 recurrent projections. [Evidence](results/overnight/)
- [x] 46. Evaluate higher-precision attention weights. [Evidence](results/overnight/)
- [x] 47. Evaluate higher-precision GDP weights. [Evidence](results/overnight/)
- [x] 48. Test alternative output-head precision. [Evidence](results/overnight/)
- [x] 49. Compare embedding quantization formats. [Evidence](results/overnight/)
- [x] 50. Produce a size-versus-accuracy leaderboard. [Evidence](results/overnight/)

## Phase 6 — Loop-aware IMatrix calibration

Does sharing the calibration budget across loop counts improve fidelity at the same file size? Hold the input token budget and tensor layout constant to isolate calibration effects.

- [x] 51. Build a diverse calibration dataset with no evaluation overlap. [Evidence](calibration/)
- [x] 52. Generate a one-loop importance matrix. [Evidence](results/phase6/)
- [x] 53. Generate a two-loop importance matrix. [Evidence](results/overnight/)
- [x] 54. Generate a three-loop importance matrix. [Evidence](results/overnight/)
- [x] 55. Generate a four-loop importance matrix. [Evidence](results/overnight/)
- [x] 56. Verify shared tensors accumulate statistics correctly. [Evidence](results/overnight/)
- [x] 57. Normalize importance scores across loop counts. [Evidence](results/overnight/)
- [x] 58. Develop a combined loop-aware importance matrix. [Evidence](results/overnight/)
- [x] 59. Compare combined calibration against conventional calibration. [Evidence](results/overnight/)
- [x] 60. Produce Dory X2 IMatrix V2 with a reproducible recipe. [Evidence](results/overnight/)

## Phase 7 — Dory-specific inference improvements

Measure memory, throughput and response quality together. Check that changing loop budgets never reuses incompatible state.

- [x] 61. Benchmark per-loop KV caching. [Evidence](results/overnight/)
- [x] 62. Benchmark last-loop KV caching. [Evidence](results/overnight/)
- [x] 63. Measure cache memory across all four loop counts for both policies. [Per-loop baseline](RESULTS.md#bf16-comparison). [Evidence](results/overnight/)
- [x] 64. Investigate self-speculative decoding on Hexagon. [Evidence](results/policy/)
- [ ] 65. Test one-loop drafting with two-loop verification.
- [x] 66. Test one-loop drafting with four-loop verification. [Evidence](results/v02/)
- [x] 67. Measure speculative token acceptance rates and total latency. [Evidence](results/v02/)
- [x] 68. Develop automatic reasoning-depth selection. [Evidence](results/policy/)
- [x] 69. Investigate changing loop budgets without restarting the server. [Evidence](results/policy/)
- [x] 70. Develop task-aware compute allocation. [Evidence](results/policy/)

## Phase 8 — Real-world accuracy and performance

Prepare and freeze the held-out split before tuning. Score the final comparison only after choosing candidates on separate development data. Include failures and timeouts in the cost calculation.

- [x] 71. Build a 400-task held-out evaluation dataset with scoring rules and hashes. [Fixtures](evaluation/)
- [x] 72. Evaluate mathematical reasoning. [Evidence](results/overnight/)
- [x] 73. Evaluate Python code generation using isolated tests. [Evidence](results/overnight/)
- [x] 74. Evaluate debugging and code repair. [Evidence](results/overnight/)
- [x] 75. Evaluate JSON and structured outputs. [Evidence](results/overnight/)
- [x] 76. Evaluate document question answering. [Evidence](results/overnight/)
- [x] 77. Evaluate instruction following. [Evidence](results/overnight/)
- [x] 78. Evaluate multi-turn conversation quality. [Evidence](results/overnight/)
- [x] 79. Measure KL divergence against BF16 on identical token prefixes. [Evidence](results/overnight/)
- [ ] 80. Calculate total inference time divided by correctly solved tasks by backend and loop count.
