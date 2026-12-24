# cohere-vulkan

A fork of [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) v0.6.0, tuned for
[Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) and
[its nano version](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) on Vulkan GPUs. Upstream licence (MIT) applies.

## Before the memory and speed work

| Change | Where | Effect |
|---|---|---|
| Unrolled greedy decode, 2 steps per graph on Vulkan | cohere_v2 (from upstream PR #330, Metal-only there) | fewer submits per token |
| Backends registered before the first load | upstream PR #303 | C API works with dynamic backends |
| Argmax reduces with up to 512 threads | ggml-vulkan | -3 to -5% decode |
| MMVQ for Q8_0 mat-vec on Intel Xe2 | ggml-vulkan | -7 to -10% |
| 32x32 mat-mat tiles up to n = 64 on Intel Xe2 | ggml-vulkan | faster short-clip encoder |
| `TRANSCRIBE_QUANT_DEC_TYPE` / `TRANSCRIBE_QUANT_DEC_KEEP_EMBED` | transcribe-quantize | mixed Q8 encoder / Q4 decoder files |
| DoRA adapter merged at load (`adapter_path`, CLI `--adapter`) | cohere_v2 | personal fine-tunes at zero inference cost |
| Per-run timings, interleaved A/B script, dispatch-cost microbenchmark | `examples/cli`, `scripts/cohere-vulkan` | measurement |

## Setups

NVIDIA GeForce RTX 3060, 5 rounds, 200 clips for word errors

| Setup | 5 s | 2 min | 5 min | GPU + RAM, MiB | Files on disk | Load | Word errors |
|---|---|---|---|---|---|---|---|
| 2B before | 86 ms | 1679 ms | 4319 ms | 2068 + 444 = 2512 | 1405 MB | 802 ms | 52 (1.24%) |
| 2B before, word timestamps off | 75 ms -13% | 1399 ms -17% | 3619 ms -16% | 2041 + 380 = 2421 -4% | 1405 MB +0% | 817 ms +2% | 52 (1.24%) |
| 2B | 62 ms -28% | 1042 ms -38% | 2605 ms -40% | 1008 + 250 = 1258 -50% | 1047 MB -25% | 623 ms -22% | 47 (1.12%) |
| 2B + draft head | 48 ms -44% | 684 ms -59% | 1588 ms -63% | 1035 + 277 = 1312 -48% | 1070 MB -24% | 659 ms -18% | 47 (1.12%) |
| 2B, encoder from disk | 179 ms +109% | 1099 ms -35% | 2772 ms -36% | 229 + 283 = 512 -80% | 1047 MB -25% | 312 ms -61% | 47 (1.12%) |
| 2B + draft head, encoder from disk | 165 ms +92% | 749 ms -55% | 1727 ms -60% | 251 + 279 = 530 -79% | 1070 MB -24% | 314 ms -61% | 47 (1.12%) |
| Nano before | 41 ms | 723 ms | 1923 ms | 1012 + 417 = 1429 | 335 MB | 407 ms | 60 (1.43%) |
| Nano before, word timestamps off | 39 ms -4% | 679 ms -6% | 1793 ms -7% | 1065 + 395 = 1460 +2% | 335 MB +0% | 419 ms +3% | 60 (1.43%) |
| Nano | 32 ms -22% | 498 ms -31% | 1201 ms -38% | 344 + 244 = 588 -59% | 335 MB +0% | 365 ms -10% | 60 (1.43%) |
| Nano + draft head | 23 ms -44% | 343 ms -53% | 821 ms -57% | 373 + 265 = 638 -55% | 358 MB +7% | 368 ms -10% | 60 (1.43%) |
| Nano, encoder from disk | 62 ms +50% | 585 ms -19% | 1493 ms -22% | 153 + 241 = 394 -72% | 335 MB +0% | 268 ms -34% | 60 (1.43%) |
| Nano + draft head, encoder from disk | 53 ms +28% | 441 ms -39% | 1085 ms -44% | 175 + 245 = 420 -71% | 358 MB +7% | 264 ms -35% | 60 (1.43%) |

Percentages compare with the "before" row of the same model.

How to run each one (add `-l en audio.wav`):

| Setup | Command |
|---|---|
| 2B | `transcribe-cli -m cohere-transcribe-2.0-Q3_K_M.gguf` |
| Nano | `transcribe-cli -m cohere-transcribe-2.0-nano-Q4_K_M.gguf` |
| + draft head (English) | set `TRANSCRIBE_COHERE_V2_DRAFT=<head.gguf>` |
| + encoder from disk | set `TRANSCRIBE_COHERE_V2_RESIDENT_BLOCKS=0` |

### Reading the encoder from disk

The encoder is read again for every piece of audio (up to 35 s), so the cost is the same for a 5-second clip as for a
full piece, and shows most on short clips.

The times above are with the model file in the OS file cache, which is the normal case after the first read. They depend
on RAM and PCIe speed, not on the drive. When the system has dropped the file from that cache, the drive sets the speed.
On this machine's SATA SSD (about 500 MB/s) a 5-second clip then takes 2.2 s on the 2B and 0.7 s on Nano, once.
A faster NVMe drive shortens that first read; it does not change the cached times. The cache is not counted in the RAM
column: the system can take it back at any time, but it needs up to the size of the model file to keep these speeds.

Token probabilities are on by default (`--no-token-probs` turns them off). Word timestamps are off by default
(`--timestamps word` turns them on; it costs memory).

Files:

- 2B in 3 bits and the draft heads: [paysan/cohere-transcribe-2.0-vulkan-gguf](https://huggingface.co/paysan/cohere-transcribe-2.0-vulkan-gguf)
- Nano: `Q4_K_M` from [handy-computer/cohere-transcribe-2.0-nano-gguf](https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf)

The 2B file is made from handy-computer's F16 file with `transcribe-quantize F16.gguf OUT.gguf --quant Q3_K_M`. Its
draft head comes from [d-s-b/cohere-transcribe-ctc-spec](https://huggingface.co/d-s-b/cohere-transcribe-ctc-spec)
(see `NOTICE-CTC-DRAFT`), converted with `scripts/convert-cohere_v2-draft.py`.

## Checking another machine

```sh
uv run scripts/cohere-vulkan/product_bench.py
```

It builds this version and the one before, fetches the models, runs every setup in alternating rounds and prints the
same table with the RTX 3060 percentages next to it. `--only nano` skips the 2B and its downloads. Results go to
`build/product-bench/result.md` and `result.json`.

## Every change tried

Each change was measured against the build just before it, on an RTX 3060 with alternating rounds, so the gains overlap
and do not add up. "Long" is a 5-minute recording, "short" is LibriSpeech clips. Word errors are totals over
test-clean and test-other (5,559 clips) unless stated.

### Kept

| Change | Memory | Speed | Text |
|---|---|---|---|
| 2B encoder in 3 bits, decoder in 4 (`Q3_K_M`) | -348 MiB GPU | - | +4 errors clean, +2 other |
| Encoder subsampler in four time slices | about -170 MiB GPU long, -90 to -100 short | same | identical |
| Word-timestamp heads loaded only when asked | -121 MiB GPU 2B, -65 Nano | see next row | identical |
| Word timestamps off by default | - | old build: -16% / -11% time long, -14% / -8% short (2B / Nano) | identical |
| No GPU memory growth over many clips (NVIDIA driver) | -438 MiB peak 2B, -612 Nano | same or faster | identical |
| Smaller upload buffer, reused audio buffers, tokenizer maps released | about -100 MiB RAM | same | identical |
| Graphs and scheduler sized to the model | -22 to -38 MiB RAM short, +4 to +10 long | same | identical |
| F16 decoder caches | -24 MiB GPU Nano, -31 2B | 1 to 2% faster | identical |
| Decoder flash attention, with cheaper graph ordering | +13 MiB GPU | -12% to -16% time | 7 texts differ, +1 error |
| Features computed while the graph is prepared | same | -8% to -10% short, -3% to -5% long, with cheaper graph ordering | identical |
| Next piece's features computed during the current piece | +2 to +4 MiB RAM | long: -10% Nano, -5.5% 2B | identical |
| Encoder operations fused (mostly needs `VK_NV_cooperative_matrix2`) | same | long: -6.5% 2B, -4.7% Nano (noisy) | 10 to 15 texts differ, totals within 1 error |
| Smaller matrix shaders, two compile threads | - | first launch 33 s to about 10 s | identical |
| Encoder read from disk (option) | -780 MiB GPU 2B, -156 Nano when added | see the setups table | identical |
| Encoder blocks read by four threads | same | encoder from disk, 5 s clip: 234 to 180 ms 2B, 90 to 62 ms Nano | identical |
| 2B draft head, English (option) | +28 to +39 MiB GPU | 1.5x faster long, 1.35x short | 5 texts differ, same totals |
| Nano draft head, English (option), trained for this fork | +30 to +38 MiB GPU | -31% time long, -39% short | same totals within 1 error |

### Rejected

| Change | Result |
|---|---|
| Nano encoder in 3 bits | -62 MiB, but 4.6% more errors on clean and 4.3% on other |
| Nano encoder in 3 bits, weights corrected for rounding error (GPTQ) | -60 MiB GPU and a 268 MB file instead of 335, for -2 errors on clean and +28 on other |
| Calibrated 3-bit weights | 2B: 10 MiB and noise. Nano: 32 MiB for +9 / +42 errors |
| Skipping encoder blocks | at most 7% faster for 6 to 14% more errors |
| Merging similar encoder frames | at best 7% faster for 47 or more extra errors on 200 clips |
| Shorter pieces, 20 s instead of 35 s | about -110 MiB before the subsampler change, a few more errors |
| Depthwise convolution without transposes | +4% to -1% time, no clear gain |
| Last-row-only logits, encoder output kept on the GPU | under 0.2 ms per clip each |
| 4 or 8 decoder steps per submit instead of 2 | 3 to 14% slower on short clips |
| Preparing the next encoder graph in advance | slower or within noise, +5 to +7 MiB RAM |
| Several copies of the model at once | no gain on Nano, at most 1.4x throughput on 2B |
| Drafting from repeated text (n-grams) | 1.00 to 1.01 tokens per pass |
| Nano as draft model for the 2B | rejected on paper: +267 MiB and a second encoder pass |
| Decoder caches below F16 | rejected on paper: at most 17 MiB, accuracy risk |
| Hadamard rotation in the 3-bit format | higher weight error (0.083 to 0.095) |
| Timestamp head in 4 bits | word times move by up to 370 ms on Nano |
| Encoder from disk through pinned buffers | 7% faster than four direct reads, but +32 MiB RAM and more code |

Not tried yet: encoder flash attention on other vendors, integer matrix products on phones, and pruning or distilling
the encoder. Left out on purpose: skipping silence (it can drop quiet speech) and reusing the previous read's text when a
growing recording is read again (the draft head already covers it).

## Earlier results (Intel Arc 140V, Lunar Lake)

Interleaved rounds over 17 clips, stock v0.6.0 Q8_0 versus this fork with the mixed
[Q8 encoder / Q4_0 decoder model](https://huggingface.co/paysan/cohere-transcribe-nano-gguf-q8enc-q4dec):
**-24% end-to-end** (95% CI -21% to -27%), word error rate unchanged (within 0.2 points).
A 6 s French dictation goes from ~114 ms to ~84 ms; 10 s from ~156 ms to ~116 ms.

The Intel-specific switches are gated on `INTEL_XE2`; the other changes apply to every Vulkan device.

## DoRA adapters

`nano-dora-v1` safetensors: one F32 tensor `dora` with, per encoder projection
(`ff1.gate/up/down`, `attn.q/k/v/out`, `ff2.gate/up/down`, layers 0-23 or 12-23 by `scope`),
`A^T`, `(2B)^T` and `scale = magnitude / ||W + 2BA||`. The loader merges
`W' = diag(scale)(W + 2BA)` and re-quantizes to the weight's type before packing.
Set `TRANSCRIBE_COHERE_V2_ADAPTER_SAVE=out.gguf` to keep the merged model.
It loads as fast as the base file, and its encoder can be read from disk.

From code, `transcribe_model_load_params` has the same options: `adapter_save_path`, `draft_path`,
`encoder_paged_percent` and `encoder_page_group`.

## Build

```sh
cmake -B build -DTRANSCRIBE_VULKAN=ON -DTRANSCRIBE_BUILD_SHARED=ON
cmake --build build --config Release
build/bin/transcribe-cli -m nano-q8enc-q4dec.gguf -l en audio.wav [--adapter adapter.safetensors]
```

## Credits

transcribe.cpp and its authors; the authors of PRs #330 and #303; the cohere-metal work that showed
which decoder optimizations pay off; Cohere for the model.
