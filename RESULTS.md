# X2 v0.1 measurements

[Download the 2.52 GB GGUF](https://huggingface.co/Jpluethe/NVIDIA-Nemotron-Labs-Dory2.0-4B-Snapdragon-X2-GGUF) · [Reproduce the run](HEXAGON.md)

The public download matched the locally tested file byte for byte. On the 48 GB Zenbook A16, Hexagon processed the 128-token prompt about twice as fast as Oryon. Oryon generated text faster. With only 16 new tokens the Hexagon-assisted run took about 22% less total inference time at both loop settings.

| Loops | Backend | Prompt tokens/s | Generated tokens/s | Prompt + generation ms |
|---|---|---:|---:|---:|
| 1 | Oryon | 170.93 | 39.41 | 1,129 |
| 1 | Hexagon + host | 353.01 | 28.90 | 882 |
| 2 | Oryon | 115.03 | 28.00 | 1,644 |
| 2 | Hexagon + host | 241.72 | 19.99 | 1,280 |

[Raw timing records](results/speed/) use four host threads and the v81 build without link-time optimization. One warm-up preceded three measured repetitions with identical input IDs, greedy decoding, prompt caching disabled and EOS ignored. Each column reports the median of its own metric. Server startup and HTTP overhead are excluded. Run order was CPU then HTP at one loop and HTP then CPU at two. These short trials do not predict long answers, energy use or sustained speed.

## BF16 comparison

The [original BF16 CPU](results/bf16/) and both [quantized runs](results/x2/) returned the same text on all 48 checks. All three missed the one-loop Python slice and passed the other 47. The 12 prompts are repeated development examples with thinking disabled. This gives no estimate of reasoning accuracy on unseen tasks.

| Loops | Traced layer visits | Correct per backend | Attention KV MiB | Recurrent state MiB |
|---|---:|---:|---:|---:|
| 1 | 52 | 11/12 | 96 | 20.21 |
| 2 | 76 | 12/12 | 144 | 29.88 |
| 3 | 100 | 12/12 | 192 | 39.55 |
| 4 | 124 | 12/12 | 240 | 49.22 |

Buffer sizes are from BF16 startup with 4,096 context tokens and per-loop caching. The BF16 run checked token IDs against NVIDIA's tokenizer, traced finite output logits, and repeated the first answer successfully after each group. The three- and four-loop groups were restarted after interruptions. Other builds and checks ran concurrently with portions of the functionality tests. Speed measurements above were taken separately after BF16 finished. An independent BF16 engine and the broader evaluation remain outstanding.
