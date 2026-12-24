# Benchmarks

## Method

- Laptop RTX 2070 Super (Turing, 115 W limit), Windows 11, CUDA 12.8, driver 596.21, Windows power scheme "Silent", on AC power.
- **Wall clock of the whole process** — the `WHOLE PROCESS` line printed by the engine: process start, CUDA context, weights (from the GPU cache file), reading audio, VAD, features, encoder, decoder, writing the output.
- The GPU cools down to ≤ 55 °C before every run (before each HTTP series); the median of several runs is reported (5 for the long files, 10 for HTTP requests, 3 for the other tables). Under sustained load the GPU hits its power limit and runs at 1425–1650 MHz instead of 1860 MHz.
- WER only against human transcripts, with the same normalisation for every engine.
- Text is checked to be byte-identical between builds that are not supposed to change it; the 5 runs of each long file give byte-identical text.

## Long files, one process per file (2026-12-24, version 0.9.0)

| Audio | Duration | Time | Speed |
|---|---|---|---|
| Russian audiobook (public-domain reading) | 3 h 31 min | **1.12 s** | ≈ 11 300× real time |
| Russian phone calls ([Open STT](https://github.com/snakers4/open_stt) `asr_calls_2_val`) | 4 h 36 min | **1.16 s** | ≈ 14 200× real time |
| Control set of call phrases (other phrases, pauses 0.3–3 s) | 4 h 14 min | **1.14 s** | ≈ 13 400× real time |

Median of 5 runs of each file, run in turn (audiobook, calls, control set, on repeat), GPU cooled to ≤ 55 °C before every run. Range over the 5 runs: audiobook 1.09–1.15 s, calls 1.13–1.20 s, control set 1.10–1.14 s. WER: audiobook 23.30%, calls 31.15%, control set 31.91%.

The tinyasr reference CPU engine (tinyasr's own CPU runner, 8 threads, `TINYASR_INT8=1x`, same model) takes **325 s** on the audiobook (wall clock 324.5 s, measured 2026-12-24 on the same laptop, WER 21.95%); the earlier table listed 267 s, which this run did not reproduce. Through the resident server, files back to back without cooling (warm GPU, 59–67 °C, client wall clock, median of 5): audiobook 0.87 s, calls 0.94 s, control set 0.90 s; the text is byte-identical to the one-process runs.

## Accuracy and precision modes (2026-12-24)

| Mode | Option | Audiobook, time | Calls, time | WER audiobook | WER calls |
|---|---|---|---|---|---|
| W4A4 (default) | — | 1.12 s | 1.16 s | 23.30% | 31.15% |
| Mixed | `--a8 *cv,2*` | 1.21 s | 1.31 s | 22.73% | 30.25% |
| W8A8 | `--planes 22 --fe 22` | 1.58 s | 1.75 s | 22.12% | 30.32% |
| CPU reference (fp32/int8) | | 325 s | — | 21.95% | 30.46% |

Median of 3 runs per mode and file (W4A4: the median of 5 from the table above), GPU cooled to ≤ 55 °C before every run, weight cache already built. Against W4A4, Mixed is 9–13% slower and 0.6–0.9 points lower in WER; W8A8 is 42–51% slower, 1.2 points better on the audiobook and 0.8 points on calls. The CPU reference time was re-measured on 2026-12-24 (audiobook, 325 s); its WER on calls and the other languages were measured on earlier builds and were not re-measured.

## HTTP server (2026-12-24)

Requests to a resident server of the same build (`--models fr-de,pl-cs-sk`, W4A4), WAV 16 kHz mono sent from a Python client on the same computer. Median of 10 requests per row (5 for the mixed file), GPU cooled to ≤ 55 °C before each series. "Total" — client-side time of the request (upload, queue, compute, response); "Compute" — the `X-Processing-Ms` header.

| Request | Audio | Total | Compute |
|---|---|---|---|
| Russian, `language=ru` | 25 s | 46 ms | 27 ms |
| Russian, `language=auto` | 25 s | 48 ms | 40 ms |
| German, `language=de` | 109 s | 70 ms | 36 ms |
| Polish, `language=pl` | 126 s | 74 ms | 42 ms |
| Czech, `language=cs` | 134 s | 82 ms | 43 ms |
| Mixed ru / de / pl / cs / ru, `language=auto` | 637 s | 354 ms | 250 ms |

- The first request after an idle period pays for waking the GPU clocks: the first request of each series took 0.2–0.8 s (mixed file: 827 ms total, 644 ms compute).
- Language identification: 6 windows of 6.4 s, 9.4–10 ms on the 637 s file (the 25 s file has only 2 windows: 2.4–3.7 ms). On the 25 s Russian file `language=auto` gave 40 ms compute against 27 ms with `language=ru`.
- Mixed file: 45 uncertain places found, 33 re-transcribed by other models (380 s of audio): places and language identifier 42 ms, re-transcription 121 ms. Agreement with transcribing every part of this collage with its explicit language: 82% of words (18.0% disagreement; before the slicing change, 2026-12-07, it was 86%; averaged over seven part orders the disagreement is 19.5%).
- For comparison (measured 2026-12-07, not re-measured): the server this engine replaced on the same laptop — a tuned `whisper.cpp` build with Whisper large-v3-turbo in 4 bits — took 172 ms for the same 25 s and held ~4 GB of VRAM permanently.

## Compressed input (2026-12-24)

One hour of phone calls (the first hour of the Open STT calls file), one process per file, median of 3, ffmpeg 2025-07-21, laptop in the "Silent" power scheme on AC. Compressed formats are limited by CPU decoding.

| Format | Size | Time |
|---|---|---|
| WAV 16 kHz mono | 115 MB | 0.42 s |
| FLAC | 33 MB | 0.73 s |
| AAC (m4a) 64 kbit/s | 17 MB | 0.76 s |
| MP3 64 kbit/s | 29 MB | 0.98 s |
| Opus 32 kbit/s | 9 MB | 1.77 s |

## Other languages against the reference

Measured before the 2026-12-24 slicing change; no human transcripts for the German, Polish and Czech samples, so the GPU output is compared with the tinyasr CPU reference (word disagreement, LibriVox samples, ~2 min each):

| Language | W4A4 | W8A8 |
|---|---|---|
| Polish | 5.7% | — |
| Czech | 6.8% | — |
| German | 13.1% | 8.9% |
| Russian (for scale) | 8.1% reading, 20.8% calls | — |

After the 2026-12-24 slicing change the same two-minute samples gave: German 15.4%, Polish 5.7%, Czech 6.4% (W4A4; two minutes per language is a small sample). W8A8 was not re-measured for these languages.
