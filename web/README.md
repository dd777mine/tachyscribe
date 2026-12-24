# Tachyscribe web client

Optional. The server (engine) is an API; if you do not need a page, run the server and send requests yourself.

A few static files, no installation and no build step: `index.html`, `app.css`, `i18n.js`, `app.js`, `extract.js`. It needs a modern browser (Chrome/Edge; Firefox and Safari where WebCodecs exists). The interface is in English; the switch in the header turns on Russian.

## Running

The easiest way is `python scripts/start.py` from the project root. Or let the engine serve the page on its own port, for this computer only:

```powershell
build\tachyscribe.exe --serve models\en-ru-uk.tzf models\silero_vad.onnx --http 127.0.0.1:8081 --web web --web-port 8090
```

Then open `http://127.0.0.1:8090/`. On Linux drop `.exe` and use `/`.

Without `--web` (the engine is already running) open `web/index.html` from disk. If the browser asks for permission to reach the local network, allow it.

The engine address is set in Settings (remembered) or with a parameter: `index.html?engine=http://127.0.0.1:8081`. A page served by a third-party site cannot reach `localhost`: browsers block that.

If the server runs with `--api-key`, enter the key in Settings; it is stored in this browser only.

## What it does

- Drop or choose audio or video. The language list comes from the engine (`GET /languages`): its own models and, if there is a fallback server, the rest. "auto" handles mixed-language files, with a language tag on phrases in another language.
- **Audio is extracted in the browser** (`extract.js`): its own container parsers (mkv/webm, mp4/mov/m4a including fragmented, wav), decoding through WebCodecs (AAC, Opus, Vorbis, FLAC, MP3), a 7.5 kHz filter and 16 kHz mono 16-bit WAV, which the engine reads without ffmpeg. The file is read in chunks, long recordings are split between Web Workers. One hour of 1.2 GB video takes about 4 s and uploads as 110 MB; the page uses about 20 MB of memory.
- Sound timing follows the container timestamps, like a player: codec priming is trimmed and gaps are filled with silence, so the text does not drift from the video.
- Compressed audio without video is already small and is uploaded as is; so is anything the browser cannot decode. Extraction can be turned off in Settings.
- Player from the local file (nothing is uploaded twice): the current word is highlighted, a click on a word or a phrase time seeks to it. A small player stays on top while you scroll.
- Text search: Enter / ↓ next, Shift+Enter / ↑ previous, Esc clears.
- Export to TXT, SRT, VTT, JSON.

## What it needs from the engine

Any server with the whisper.cpp API that returns `verbose_json` with words (`segments[].words[]`: `word`, `start`, `end`) and `Access-Control-Allow-Origin: *`.
