# Benchmarks

## Method

- Laptop RTX 2070 Super (Turing, 115 W limit), Windows 11, CUDA 12.8, driver default power settings.
- **Wall clock of the whole process**, measured outside: process start, CUDA context, weights (from the GPU cache file), reading audio, VAD, features, encoder, decoder, writing the output, process exit.
- The GPU cools down to ≤ 55 °C before every run; the median of several runs is reported. Under sustained load the GPU hits its power limit and runs at 1425–1650 MHz instead of 1860 MHz.
- WER only against human transcripts, with the same normalisation for every engine.
- Text is checked to be byte-identical between builds that are not supposed to change it.

## Long files, one process per file (2026-12-07, version 0.9.0)

| Audio | Duration | Time | Speed |
|---|---|---|---|
| Russian audiobook (public-domain reading) | 3 h 31 min | **1.25 s** | ≈ 10 100× real time |
| Russian phone calls ([Open STT](https://github.com/snakers4/open_stt) `asr_calls_2_val`) | 4 h 36 min | **1.40 s** | ≈ 11 800× |

The tinyasr reference CPU engine (8 threads, same model) takes 267 s on the audiobook. Of the 1.25 s, ~0.1 s is the CUDA context and process start/exit, which a resident server does not pay: through the server the same files take ~0.9 s and ~1.0 s.

## Accuracy and precision modes (2026-12-03)

| Mode | Option | Audiobook, time | Calls, time | WER audiobook | WER calls |
|---|---|---|---|---|---|
| W4A4 (default) | — | 1.28 s | 1.44 s | 23.26% | 31.26% |
| Mixed | `--a8 *cv,2*` | 1.43 s | 1.62 s | 22.67% | 30.24% |
| W8A8 | `--planes 22 --fe 22` | 1.78 s | 2.11 s | 22.14% | 30.06% |
| CPU reference (fp32/int8) | | 267 s | — | 21.95% | 30.46% |

Times in this table come from an earlier build and a slightly warmer GPU; the current build stays within 1.25 s / 1.40 s for W4A4. Its WER was re-measured on 2026-12-23, after slices were aligned so that the text no longer depends on `--rows`; the other modes were not re-measured.

## HTTP server (2026-12-07)

Requests to a resident server, file sent as 16 kHz WAV, median of 7–30 requests. "Compute" is the `X-Processing-Ms` header.

| Request | Audio | Total | Compute |
|---|---|---|---|
| Russian, `language=ru` | 25 s | 32 ms | — |
| German, `language=de` | 109 s | 41 ms | 28 ms |
| Polish, `language=pl` | 126 s | 46 ms | 31 ms |
| Czech, `language=cs` | 134 s | 56 ms | 39 ms |
| Mixed ru / de / pl / cs / ru, `language=auto` | 637 s | 316 ms | 246 ms |

- Language identification: 6 windows, **6.6 ms**. `auto` on a file in one language costs 0–10 ms more than an explicit language.
- Mixed file: 45 uncertain places found, 36 re-transcribed by other models (406 s of audio): places + language identifier 42 ms, re-transcription 121 ms. Agreement with transcribing every part with its explicit language: 86% of words.
- For comparison, the server this engine replaced on the same laptop — a tuned `whisper.cpp` build with Whisper large-v3-turbo in 4 bits — took 172 ms for the same 25 s and held ~4 GB of VRAM permanently.

## Compressed input (2026-12-22)

One hour of phone calls, one process per file, median of 3, ffmpeg 2025-07, laptop in the quiet ("Silent") power mode. Compressed formats are limited by CPU decoding.

| Format | Size | Time |
|---|---|---|
| WAV 16 kHz mono | 115 MB | 0.46 s |
| FLAC | 37 MB | 0.77 s |
| AAC (m4a) 64 kbit/s | 19 MB | 0.82 s |
| MP3 64 kbit/s | 29 MB | 1.07 s |
| Opus 32 kbit/s | 9 MB | 1.88 s |

## Other languages against the reference

No human transcripts for the German, Polish and Czech samples, so the GPU output is compared with the tinyasr CPU reference (word disagreement, LibriVox samples, ~2 min each):

| Language | W4A4 | W8A8 |
|---|---|---|
| Polish | 5.7% | — |
| Czech | 6.8% | — |
| German | 13.1% | 8.9% |
| Russian (for scale) | 8.1% reading, 20.8% calls | — |
