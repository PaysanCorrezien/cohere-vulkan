# cohere-vulkan

A fork of [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) v0.6.0, tuned for
[Cohere Transcribe 2.0 nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) on Vulkan GPUs. Upstream licence (MIT) applies.

## What it adds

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

## Results (Intel Arc 140V, Lunar Lake)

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

## Build

```sh
cmake -B build -DTRANSCRIBE_VULKAN=ON -DTRANSCRIBE_BUILD_SHARED=ON
cmake --build build --config Release
build/bin/transcribe-cli -m nano-q8enc-q4dec.gguf -l en audio.wav [--adapter adapter.safetensors]
```

## Credits

transcribe.cpp and its authors; the authors of PRs #330 and #303; the cohere-metal work that showed
which decoder optimizations pay off; Cohere for the model.
