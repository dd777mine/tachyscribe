# How it works

The engine reproduces the tinyasr reference pipeline (same model, same text) and moves every stage to the GPU. A file is processed as one large job: the audio is decoded in parallel, speech is found, cut into slices, all slices go through the encoder in a few large batches and are decoded together.

```
file ──► decode (WAV mmap, or several ffmpeg processes in parallel)
     ──► Silero VAD on GPU: speech flags every 40 ms
     ──► slices: up to 30 s, a new slice after a 0.8 s pause; long silences are squeezed,
         up to 0.8 s of silence kept before speech and at least 0.5 s after it
     ──► fbank 80 on GPU
     ──► encoder: input convolutions + 6 Zipformer2 stacks (int4 GEMMs on tensor cores)
     ──► TDT decoder: greedy, all slices at once
     ──► words with times ──► TXT / SRT / VTT / JSON / HTTP response
```

Model details (layers, sizes, frame rates): [MODEL-MAP.md](MODEL-MAP.md).

## Where the speed comes from

- **W4A4 on tensor cores.** Weights are rotated (Hadamard transform over the full input width) so that int4 quantisation loses little, then packed for `mma.m8n8k32.s4`. Activations are quantised per row on the fly inside the kernels. `--planes 22` switches to 8-bit (two int4 planes); `--a8` / `--a4` set precision per layer group.
- **Few, fat kernels.** Feed-forward blocks, linear layers, attention and convolutions are fused with their epilogues (bias, activation, residual, normalisation); attention never writes the score matrix to memory.
- **Whole file at once.** Slices are packed into batches of up to ~98 000 rows; the encoder runs a handful of times per file instead of once per slice.
- **Overlap.** Weights are memory-mapped and prefetched while the CUDA context starts; audio is uploaded and decoded while earlier slices are being computed; ffmpeg runs several processes on different parts of the file.
- **Weight cache.** The first start converts a `.tzf` model into GPU layout and stores `<model>.tzf.gpuNNN` next to it; later starts load it in ~25 ms.
- **Server mode.** The CUDA context, weights and buffers survive between files. VRAM is returned after `--keep` seconds idle; a request that arrives while ffmpeg is still opening the file wakes the GPU clocks with a short warm-up.

## Languages

- A model (`.tzf`) holds 2–6 languages. Within a model the language changes only a bias on the encoder output and the decoder vocabulary subset, so it costs nothing.
- **Pool** (`--models`): several models live in VRAM at once (~80 MB each). Switching is a swap of a struct of pointers. The models share no weights, so a different language model means a full encoder pass on that audio.
- **Language identifier**: tinylid (a 4-layer Whisper-tiny-like encoder, int4 weights) runs on the GPU with fp16 WMMA. Six 6.4 s windows from the loudest half of the first 10 minutes; probabilities are averaged and restricted to languages of the pool.
- **Cascade for mixed files**: the decoder records the log-probability of every token. Places with several uncertain words in a row, and stretches of speech where the model wrote almost nothing, are extended to the nearest pauses and checked by the language identifier in one batch. Places in another pool language are re-transcribed together by that model and replace the original words by time. A file in one language pays 0–10 ms for this.

## Source map

| File | Role |
|---|---|
| `src/main.cu` | Options, GPU check, model loading, single file or server |
| `src/version.h` | Version and `--help` text |
| `src/session.h` | Recognition of one file, reusable: buffers, streams, pipeline, language guess |
| `src/server.h` | Resident server: local channel, HTTP handler, VRAM release |
| `src/http.cpp`, `src/http.h`, `src/http_page.h` | HTTP API: OpenAI and whisper.cpp (no CUDA) |
| `src/openai.h` | What differs in the OpenAI API: response shapes, errors, access key |
| `src/hip/` | AMD Vega port: its own kernels and the layer that compiles the shared code with HIP |
| `src/client.cpp`, `src/proto.h` | `tachyscribe-cli` client and the local channel (named pipe / Unix socket) |
| `src/engine.h` | `Weights` (pointers into one GPU block), `Engine` |
| `src/load.cuh`, `src/tzf.h`, `src/onnx.h`, `src/pack.h`, `src/rot.h` | Model files, rotation and int4 packing, GPU weight cache |
| `src/encode.cuh` | Kernel order of the encoder, VAD and decoder loop |
| `src/kernels/` | `gemm`, `ff`, `attn`, `conv`, `fbank`, `vad`, `decoder`, `lid`, shared helpers in `common` |
| `src/pool.h`, `src/lid.h`, `src/cascade.h` | Model pool, language identifier, mixed-language cascade |
| `src/audio.h`, `src/batch.h`, `src/upload.h` | WAV, slicing and silence squeezing, batching, background uploads |
| `src/media.h`, `src/proc.h` | Any format through ffmpeg; child processes |
| `src/words.h`, `src/lang.h` | Words with times, subtitles, language rules (quotes, scripts) |
| `src/hostio.h` | OS layer: UTF-8 paths, memory-mapped files, time, large buffers |
| `web/` | Optional browser client (no build step) |

## Naming

Kernel and engine code uses short names, as is common in CUDA code. The frequent ones:

| Name | Meaning |
|---|---|
| `e` | `Engine` — weights, buffers, kernels |
| `s` | `Session` — one file in progress |
| `w` | `Wav` — samples of the file |
| `vf` | voice flags, one per 40 ms frame |
| `sl` | slices `[from, to)` in frames |
| `tk` | tokens per slice (`id \| frame << 16`) |
| `pa`, `pw` | activation / weight planes: 1 — int4, 2 — int8 |
| `gp` | precision per layer group (`--a8`, `--a4`) |
| `li` | language index in the pool |
| `Word::a`, `Word::b` | word start / end in 40 ms frames |

Comments in the source are in Russian.
