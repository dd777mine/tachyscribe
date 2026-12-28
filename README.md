![Tachyscribe — speech to text on your NVIDIA GPU](docs/cover.svg)

*[Русская версия](README.ru.md)*

[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](LICENSE)
[![Platforms: Windows, Linux](https://img.shields.io/badge/platforms-Windows%20%7C%20Linux-lightgrey.svg)](#requirements)
[![build](https://github.com/dd777mine/tachyscribe/actions/workflows/build.yml/badge.svg?branch=main)](https://github.com/dd777mine/tachyscribe/actions/workflows/build.yml)

**Speech-to-text on NVIDIA GPUs: a 3.5-hour Russian audiobook is transcribed in 1.12 seconds — process start to exit — on a laptop RTX 2070 Super in the "Silent" power scheme on AC power.**

Tachyscribe (Greek *tachys*, fast) is a from-scratch CUDA engine for [tinyasr](https://github.com/dkaraush/tinyasr) models (Zipformer2 encoder + TDT transducer). The models are tinyasr's, not ours: `scripts/get-models.py` downloads them from the tinyasr repository. The whole pipeline runs on the GPU: voice activity detection, features, encoder, decoder, word timings. It speaks both the OpenAI transcription API (`/v1/audio/transcriptions`) and the `whisper.cpp` server API, so existing clients only need a new address. Everything runs on your own machine. A HIP port covers the AMD Vega 8 integrated GPU (gfx90c, Linux) — see [below](#amd-vega-8).

## Speed and accuracy

| | This engine (W4A4, GPU) | tinyasr reference (CPU, 8 threads) |
|---|---|---|
| Russian audiobook, 3.5 h | **1.12 s** (≈ 11 300× real time) | 325 s |
| Phone calls, 4.6 h | **1.16 s** (≈ 14 200× real time) | — |
| 25 s of speech over HTTP | **27 ms** compute, 46 ms request | — |
| WER, audiobook / calls | 23.3% / 31.2% | 22.0% / 30.5% |

Laptop RTX 2070 Super (115 W), Windows 11, driver 596.21, power scheme "Silent", AC power. Audiobook and calls: wall clock of the whole process, median of 5 runs, GPU cooled to ≤ 55 °C before every run. HTTP: median of 10 requests (GPU cooled before the series), Compute = the `X-Processing-Ms` header. WER is against human transcripts. Method and more numbers: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Quick start

Build, then one command downloads the models, starts the server and opens the web client:

```sh
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
python scripts/start.py            # --all: eight languages; --lan --key SECRET: share on the network
```

Or one file and a curl request by hand:

```sh
python scripts/get-models.py                    # en-ru-uk + Silero VAD + language identifier
build/tachyscribe talk.mp3 models/en-ru-uk.tzf models/silero_vad.onnx talk.txt --out talk.srt
build/tachyscribe --serve models/en-ru-uk.tzf models/silero_vad.onnx --http 127.0.0.1:8081
curl -F file=@talk.mp3 http://127.0.0.1:8081/v1/audio/transcriptions
```

On Windows run the commands from a "x64 Native Tools" prompt; binaries get `.exe`. Building for your GPU only is faster: `-DCMAKE_CUDA_ARCHITECTURES=native`.

**Windows release archive:** unpack it and double-click `start.bat` — it starts the server, loads the default model and opens the web client in your browser (the first run downloads the models, which needs Python 3; after that Python is not needed). `start.bat all` also loads German, French, Polish, Czech and Slovak. `start.bat` from the project root works the same way after a build.

## Features

- **Small:** one executable (~18 MB built for four GPU targets: Turing, Ampere, Ada, Hopper; ~8 MB for one) and ~38 MB of model per language group; no Python, PyTorch or other runtime to install.
- **Fast:** int4 weights and activations on tensor cores (`mma.m8n8k32.s4`), attention without materialising the score matrix, whole-file batching, all slices decoded at once.
- **OpenAI-compatible:** `POST /v1/audio/transcriptions` and `GET /v1/models`; official OpenAI libraries work with `base_url` pointed here.
- **Drop-in for whisper.cpp server:** `POST /inference` with the same fields and `json` / `verbose_json` / `text` / `srt` / `vtt` responses, `GET /health`.
- **Languages:** English, Russian, Ukrainian by default; German, French, Polish, Czech, Slovak with extra models. Several models can be loaded at once; the request picks one by language.
- **Automatic language detection** (`language=auto`): a tiny on-GPU language identifier listens to six windows of the file (about 10 ms). Mixed-language files are handled by a cascade: uncertain passages are re-checked and re-transcribed with the right model, so each phrase gets its own language.
- **Any audio or video:** 16 kHz mono WAV is read directly, everything else is decoded by ffmpeg in parallel with recognition.
- **Word timings and subtitles:** TXT, SRT, VTT, JSON.
- **Server mode:** CUDA context, weights and buffers stay ready between files; VRAM is released after a configurable idle time.
- **Optional web client** (`web/`): drag a file, play it with the current word highlighted, search, export. Audio is extracted in the browser, so a 1.2 GB video uploads as ~110 MB.

## Screenshot

![Web client: a player with the current word highlighted, search and export](docs/screenshot.png)

*The optional web client on a public-domain LibriVox recording.*

## API examples

Both APIs answer on the same port. With `--api-key <key>` (or the `TACHYSCRIBE_API_KEY` variable) every API call needs `Authorization: Bearer <key>`.

```sh
# OpenAI API: plain text back
curl -F file=@talk.mp3 http://127.0.0.1:8081/v1/audio/transcriptions
curl -F file=@talk.mp3 -F response_format=verbose_json -F language=auto http://127.0.0.1:8081/v1/audio/transcriptions
# whisper.cpp server API: segments, words and per-phrase language
curl -F file=@talk.mp3 -F response_format=verbose_json -F language=auto http://127.0.0.1:8081/inference
# models and health
curl http://127.0.0.1:8081/v1/models
curl http://127.0.0.1:8081/health
```

With the OpenAI Python library (nothing is sent to OpenAI):

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8081/v1", api_key="local")
with open("talk.mp3", "rb") as f:
    print(client.audio.transcriptions.create(model="whisper-1", file=f).text)
```

More languages: `python scripts/get-models.py fr-de pl-cs-sk`, then start the server with `--models fr-de,pl-cs-sk` and send `language=de`, `language=pl` or `language=auto`.

## Command line

```
tachyscribe <audio or video> <model.tzf> <silero_vad.onnx> <output> [options]
tachyscribe --serve <model.tzf> <silero_vad.onnx> --http host:port [options]
tachyscribe-cli <audio or video> <output> [more outputs] | --ping | --stop     # client of a running server
```

The output format follows the extension: `.txt`, `.srt`, `.vtt`, `.json`. `tachyscribe --help` lists every option. Main ones:

| Option | Meaning |
|---|---|
| `--models a,b` | Extra models in the pool (`fr-de`, `pl-cs-sk`, …) |
| `--lang <code>\|auto` | Language of a single file; in server mode it comes with the request |
| `--http host:port` | Serve the HTTP API (OpenAI and whisper.cpp) |
| `--api-key <key>` | Require `Authorization: Bearer <key>` (or set `TACHYSCRIBE_API_KEY`) |
| `--max-upload <MB>` | Refuse larger uploads (0 — no limit) |
| `--web <dir>` | Also serve the web client on `127.0.0.1:8090` |
| `--keep <s>` | Keep VRAM for this long after a file (default 5; `-1` — always) |
| `--http-old <cmd>` | Command that starts another whisper server for languages outside the pool |
| `--planes 22 --fe 22` | W8A8 instead of W4A4: WER 23.3% → 22.1% on the audiobook and 31.2% → 30.3% on calls, about 40–50% slower |

## Requirements

- An NVIDIA GPU with tensor cores and int4. Tested only on a laptop RTX 2070 Super. Other RTX 20xx, RTX 30xx / 40xx, T4, A10, L4 and A100 should work but the engine has not been run on them. GTX 16xx has no tensor cores and is not expected to work; Hopper and Blackwell are untested (int4 MMA may be unavailable).
- Driver for CUDA 12.x. About 1.8 GB of VRAM while a file is processed, ~100 MB when idle.
- Windows 10/11 or Linux (x86-64 with AVX2).
- AMD: Vega 8 on Linux, see [below](#amd-vega-8).
- To build: CUDA Toolkit 12.x, CMake 3.20+, MSVC 2019+ (Windows) or GCC 9+ (Linux), Python 3 for the scripts.
- [ffmpeg](https://ffmpeg.org/) in `PATH` for anything other than 16 kHz mono WAV.

## Limitations

- Quality is that of tinyasr models in int4: 0.7–1.4 points of word error rate above the CPU reference on our two human-transcribed sets (audiobook 23.3% against 22.0%, calls 31.2% against 30.5%). `--planes 22 --fe 22` closes the gap (22.1% / 30.3%) and is about 40–50% slower. German differs from the CPU reference more than other languages (15% of words in W4A4, 9% in W8A8, two-minute samples).
- Language switches inside a phrase (without a pause) are not split; the smallest unit is a phrase between pauses.
- No streaming mode yet: whole files only.
- Scripts without spaces between words (Chinese, Khmer) are not supported by the subtitle builder.
- The server speaks plain HTTP. When you open it to the network (`--http 0.0.0.0:8081`), always give it `--api-key` and consider `--max-upload`; across untrusted networks put a TLS reverse proxy in front.
- Not verified: Linux with an NVIDIA card is only partially verified, and the web client has not been tried in Firefox. CI builds the engine for Linux, Windows and Vega 8 (HIP) but has no GPU, so recognition itself is not run there.

## AMD Vega 8

There is a HIP port for the Vega 8 integrated GPU (gfx90c), tested on that chip only and on Linux only. It needs ROCm, its own or in a container:

```sh
docker run --rm -v "$PWD":/w -w /w rocm/dev-ubuntu-24.04:6.3.4 bash scripts/build/build_vega.sh
```

Same command line and API. On a Vega 8 limited to 12 W the 3.5-hour audiobook takes 39 s (about 320 × real time).

## Tests

```sh
python scripts/test.py
```

Downloads public-domain samples (LibriVox German, Polish, Czech; the JFK sample from whisper.cpp), then checks the command line, every output format, text against `tests/expected/`, the server, language detection and a mixed-language file.

Messages and the web client are in English. Russian: set `TACHYSCRIBE_LANG=ru` for the program, use the switch in the page header for the web client. Source comments are in Russian.

## Documentation

- [docs/FAQ.md](docs/FAQ.md) — common questions
- [docs/API.md](docs/API.md) — HTTP API
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — how it works
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — method and numbers
- [CHANGELOG.md](CHANGELOG.md) — release notes
- [CONTRIBUTING.md](CONTRIBUTING.md) — bug reports and pull requests

## Credits

- [tinyasr](https://github.com/dkaraush/tinyasr) by dkaraush — models, model format and the reference implementation this engine follows. The models are not ours; they were trained mostly on [YODAS](https://huggingface.co/datasets/espnet/yodas3) (ESPnet, CC BY).
- [Silero VAD](https://github.com/snakers4/silero-vad) (MIT) — voice activity detection.
- [whisper.cpp](https://github.com/ggml-org/whisper.cpp) (MIT) — the HTTP API and the built-in page are modelled on its server.
- [cpp-httplib](https://github.com/yhirose/cpp-httplib) (MIT), [miniaudio](https://miniaud.io/) (public domain / MIT-0), [stb_vorbis](https://github.com/nothings/stb) (public domain / MIT).

See [NOTICE](NOTICE).

## License

[GPL-3.0-or-later](LICENSE), the same as tinyasr.
