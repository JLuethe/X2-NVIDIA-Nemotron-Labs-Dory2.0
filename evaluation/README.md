# Frozen synthetic evaluation

These 400 original fixtures cover seven categories. Six have 60 cases each and dialogue has 40. They use repeated templates with varied inputs. This is a narrow benchmark for short answers, with limited evidence about open-ended coding or long conversations.

Use the released X2 GGUF and rectangular backend as the fixed baseline at one through four loops. Keep one slot, per-loop cache, reasoning off, greedy decoding, seed 42 and 24 output tokens. Supply the fixed dialogue history. Count errors and truncation as misses. Divide summed request wall time including failed requests by correct answers. Exclude startup. Keep this split out of calibration and variant selection.

Trim whitespace and compare exact text. JSON requires matching keys, types and values with no duplicate keys. Python and repair accept a single arithmetic expression in x. The scorer interprets an allowlist of AST nodes over eleven integers in a bounded evaluator. No model code executes. See [scoring rules](score.py) for operator and size limits. Equivalent expressions outside this subset fail.

Run `python evaluation/freeze.py` and `sha256sum -c evaluation/SHA256SUMS` from the repository root.

Run `python evaluation/run.py` after installing the rectangular backend. The runner checks the frozen hashes and appends per-request results to `.local/study/eval/rect-k{1,2,3,4}.jsonl`. Resume only with unchanged model and backend files. A partial file does not constitute a score. The separate `kl.txt` passage is for development and is excluded from the 400 tasks.

The same frozen split and scoring apply to the additional CPU control. Use `python evaluation/run.py --device cpu`. The runner fingerprints the model and server before starting each loop count and checks the fingerprints on resume. Three consecutive transport or response errors interrupt the run. The saved failed requests still count toward cost. Use `python evaluation/report.py .local/study/eval/*-k?.jsonl` to rescore complete files. Keep any CPU-quota measurements separate from unrestricted performance results.
