# HTTP API

The server speaks two APIs on one port: OpenAI's transcription API and the API of the `whisper.cpp` server (`examples/server`). Start it with `--http host:port`.

## Access key and limits

With `--api-key <key>` (or the `TACHYSCRIBE_API_KEY` environment variable) `/inference`, `/v1/*`, `/languages` and `/load` require `Authorization: Bearer <key>` and answer `401` otherwise. `/health` and the web client files stay open; the web client asks for the key in its settings. The minimal page at `/` cannot send a key. The server speaks plain HTTP: put it behind a TLS proxy before exposing it to the internet.

`--max-upload <MB>` refuses larger requests with `413`. No limit by default.

## `POST /v1/audio/transcriptions` (OpenAI)

`multipart/form-data`:

| Field | Default | Meaning |
|---|---|---|
| `file` | — | Audio or video |
| `model` | — | A model group from `GET /v1/models` selects that model; any other name (`whisper-1`, …) is accepted and ignored |
| `language` | `auto` | As for `/inference` |
| `response_format` | `json` | `json`, `text`, `srt`, `vtt`, `verbose_json` |
| `timestamp_granularities[]` | `segment` | `word` adds a top-level `words` list to `verbose_json` |
| `temperature`, `prompt` | — | Accepted; decoding is greedy and takes no prompt |
| `stream` | false | Not supported: `400` |

Errors use OpenAI's shape: `{"error": {"message": "...", "type": "..."}}`. `GET /v1/models` lists `whisper-1` and the loaded model groups. There is no translation endpoint.

## `POST /inference`

`multipart/form-data`. Fields:

| Field | Default | Meaning |
|---|---|---|
| `file` | — | Audio or video. 16 kHz mono 16-bit WAV is read directly; anything else goes through ffmpeg. Files over 32 MB are spooled to disk, not kept in memory. |
| `language` | `auto` | Code (`ru`, `de`, …), Whisper name (`russian`, `german`, …) or a group name from `GET /languages` (`en-ru-uk`). `auto` — detect; mixed-language files are split by phrase. A group — one model only: the language is detected among its languages, no switching to other models. |
| `response_format` | `json` | `json`, `verbose_json`, `text`, `srt`, `vtt` |
| `offset_t`, `duration` | 0 | Recognise only `[offset_t, offset_t + duration)` ms of the file |
| `max_len` | 0 | Maximum segment length in characters (0 — sentence up to 30 s) |
| `offset_n` | 0 | First SRT cue number minus one |
| `no_timestamps` | false | No segment times in `verbose_json` |
| `token_timestamps` | true | Word times in `verbose_json` |
| `detect_language` | false | Language only, no text |
| `no_language_probabilities` | false | Omit language probabilities in `verbose_json` |
| `temperature` | 0 | Echoed back; decoding is greedy |
| `translate`, `diarize` | false | Not supported by tinyasr models: forwarded to the fallback server (`--http-old`) if there is one |

A language outside the loaded models is forwarded to the fallback server (`--http-old <command>`, started on demand, stopped after 2 minutes idle). Without one, the closest loaded language is used.

### Responses

`json`: `{"text": "..."}`

`verbose_json`:

```json
{
  "task": "transcribe",
  "language": "german",
  "duration": 109.4,
  "text": "...",
  "segments": [
    {
      "id": 0, "text": " ...", "start": 0.0, "end": 4.2,
      "language": "polish",
      "tokens": [], "words": [{"word": " Ein", "start": 0.32, "end": 0.5, "t_dtw": -1, "probability": 1.0}],
      "temperature": 0.0, "avg_logprob": 0.0, "no_speech_prob": 0.0
    }
  ],
  "detected_language": "german",
  "detected_language_probability": 0.94,
  "language_probabilities": {"de": 0.94, "fr": 0.02}
}
```

`segments[].language` is present only for phrases that were re-transcribed by a model of another language (mixed files); other phrases are in the top-level `language`. A segment is a sentence, at most 30 s; segments never span a pause over 0.8 s.

`srt`, `vtt`: subtitles; `text`: plain text, one segment per line.

Header `X-Processing-Ms` — recognition time without upload and queueing. It is exposed to browsers (`Access-Control-Expose-Headers`); CORS is open.

Errors: `400 {"error": "failed to read audio data"}` for undecodable audio, `400` for a request without `file`, `500` otherwise.

## `GET /health`

`200 {"status":"ok"}` when ready, `503 {"status":"loading model"}` while models load. Header `X-Engine: tachyscribe` tells clients that compressed audio can be sent as is.

`POST /load` (model switching in whisper.cpp) answers `400 {"error":"model is fixed"}`: models are chosen at start (`--models`).

## `GET /languages`

Not in whisper.cpp. Languages of the loaded models:

```json
{"languages": [{"code": "ru", "name": "russian"}, {"code": "de", "name": "german"}], "groups": [{"name": "en-ru-uk", "languages": ["en", "ru", "uk"]}, {"name": "fr-de", "languages": ["fr", "de"]}], "fallback": true, "mixed": true}
```

`groups` — one per loaded model; `name` goes to the `language` field. `fallback` — other languages go to the fallback server; `mixed` — `auto` splits mixed-language files (more than one model and the language identifier are loaded).

## `GET /`

A minimal upload page, as in whisper.cpp. The full web client is `web/` (`--web <dir>`).

## Local client

`tachyscribe-cli <audio> <out.txt|.srt|.vtt|.json> [more outputs]` sends a file path to a running server over a local channel (a named pipe on Windows, a Unix socket on Linux) and returns when the outputs are written. `tachyscribe-cli --ping`, `tachyscribe-cli --stop`. The channel name can be changed with `TACHYSCRIBE_PIPE` to run several servers.
