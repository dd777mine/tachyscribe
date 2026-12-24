# Changelog

## 0.9.0 — 2026-12-24

First public version.

- OpenAI-compatible `POST /v1/audio/transcriptions` and `GET /v1/models`; access key (`--api-key`), upload limit (`--max-upload`).
- Experimental AMD Vega 8 (gfx90c) build through HIP.
- One-command start: `scripts/start.py`; on Windows also `start.bat`: double-click starts the server and opens the web client, and downloads the models on the first run.
- English messages and web interface; Russian with `TACHYSCRIBE_LANG=ru` and the switch in the page header.
- GPU engine for tinyasr models (Zipformer2 + TDT): VAD, fbank, encoder and decoder on the GPU, int4 weights and activations on tensor cores; 8-bit modes (`--planes 22`, `--a8`).
- Single-file mode with TXT / SRT / VTT / JSON outputs; any audio or video through ffmpeg, decoded in parallel with recognition.
- Resident server: local client `tachyscribe-cli`, whisper.cpp-compatible HTTP API, VRAM released after `--keep` seconds, fallback to another whisper server for unsupported languages (`--http-old`).
- Model pool (`--models`): several language models in VRAM, chosen per request; `GET /languages`.
- Automatic language detection on the GPU (tinylid format) and a cascade for mixed-language files: each phrase gets the right model, `segments[].language` in `verbose_json`.
- Optional web client (`web/`): in-browser audio extraction, player with word highlighting, search, export; language list from the server.
- Windows and Linux; CMake build for Turing, Ampere and Ada GPUs; `--help`, `--version`, clear errors for missing models, unsupported GPUs and missing ffmpeg.
- `docs/FAQ.md`, project page (`site/`); playlists are refused over HTTP, models are pinned to a tested upstream version.
- `scripts/get-models.py` (checksums), `scripts/test.py` (public-domain samples, one command).
