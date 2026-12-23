# Rectangular kernel timings

The [two-loop Hexagon probe](../rect/rect-htp-k2-2.json) produced [408 individual timings](timings.csv) on the Zenbook A16, including warm-up. Each invocation used 96 heads, eight HVX workers and 617,472 bytes of reported VTCM. The step count is the third query dimension inside the operation. It can differ from the number of user tokens.

| Stage | Steps | Calls | Minimum µs | Median µs | Maximum µs |
|---|---:|---:|---:|---:|---:|
| Decode | 3 | 136 | 74 | 75 | 89 |
| Warm-up | 6 | 68 | 125 | 127 | 141 |
| Prefill | 12 | 68 | 222 | 225 | 239 |
| Prefill | 15 | 68 | 273 | 276 | 289 |
| Prefill | 69 | 68 | 1,188 | 1,193 | 1,208 |

Stage labels follow the order of this trace. The first 68 calls precede both requests. Each 32-token prompt then spans 5 + 23 + 4 tokens at three steps per token, followed by two single-token passes. Each pass has 34 rectangular updates.

These device measurements include work inside the operation. They cannot separate DMA time from arithmetic, measure vector occupancy or predict end-to-end generation speed. The probe did not record power source. Repeat under controlled power before comparing variants.

Run from the project root after building the rectangular backend. The summary on stderr lists steps, call count, minimum, median and maximum microseconds.

```bash
HTP_BUILD=rect GGML_HEXAGON_PROFILE=1 THREADS=4 python scripts/x2.py htp --loops 2 --count 2
python scripts/profile-rect.py < .local/rect-htp-k2-2.log > .local/timings.csv
```
