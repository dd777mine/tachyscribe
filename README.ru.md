# Tachyscribe

**Распознавание речи на видеокартах NVIDIA: аудиокнига на 3.5 часа — за 1.25 секунды, от запуска до выхода процесса, на ноутбучной RTX 2070 Super.**

Tachyscribe (от греческого «тахис» — быстрый) — свой движок на CUDA для моделей [tinyasr](https://github.com/dkaraush/tinyasr) (энкодер Zipformer2 + трансдьюсер TDT). Весь путь — на видеокарте: поиск речи, признаки, энкодер, декодер, время слов. Понимает два API: распознавания OpenAI (`/v1/audio/transcriptions`) и сервера `whisper.cpp`, так что готовым клиентам нужно только сменить адрес. Всё считается на своей машине.

[English version](README.md)

![Веб-клиент: плеер с подсветкой текущего слова, поиск и выгрузка](docs/screenshot.png)

*Необязательный веб-клиент на открытой записи LibriVox.*

| | Этот движок (W4A4, GPU) | Эталон tinyasr (CPU, 8 потоков) |
|---|---|---|
| Аудиокнига на русском, 3.5 ч | **1.25 с** (≈ в 10 000 раз быстрее реального времени) | 267 с |
| Телефонные звонки, 4.6 ч | **1.40 с** | — |
| 25 с речи через HTTP | **32 мс** | — |
| WER, книга / звонки | 23.2% / 31.2% | 22.0% / 30.5% |

Ноутбук с RTX 2070 Super (115 Вт), время всего процесса: контекст CUDA, веса, звук, VAD, признаки, энкодер, декодер. Методика и другие числа: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Что умеет

- **Маленький:** одна программа (~18 МБ под все четыре поколения карт, ~8 МБ под одну) и 38 МБ модели на группу языков; ни Python, ни PyTorch ставить не нужно.
- **Быстро:** веса и активации int4 на тензорных ядрах (`mma.m8n8k32.s4`), внимание без матрицы оценок в памяти, весь файл пачками, все куски декодируются сразу.
- **Совместим с OpenAI:** `POST /v1/audio/transcriptions` и `GET /v1/models`; официальные библиотеки OpenAI работают, если указать им наш `base_url`.
- **Замена сервера whisper.cpp:** `POST /inference` с теми же полями и ответами `json` / `verbose_json` / `text` / `srt` / `vtt`, `GET /health`.
- **Языки:** английский, русский, украинский сразу; немецкий, французский, польский, чешский, словацкий — дополнительными моделями. Можно загрузить несколько моделей, запрос выбирает нужную по языку.
- **Определение языка** (`language=auto`): маленький определитель на видеокарте слушает шесть окон файла (около 7 мс). Смешанные файлы разбирает каскад: неуверенные места проверяются и пересчитываются нужной моделью, у каждой фразы — свой язык.
- **Любой звук и видео:** wav 16 кГц моно читается сразу, остальное раскодирует ffmpeg параллельно с распознаванием.
- **Время слов и субтитры:** TXT, SRT, VTT, JSON.
- **Режим сервера:** контекст CUDA, веса и буферы готовы между файлами; видеопамять отдаётся после заданного простоя.
- **Необязательный веб-клиент** (`web/`): перетащить файл, слушать с подсветкой текущего слова, искать, выгружать. Звук достаётся в браузере: видео 1.2 ГБ уходит как ~110 МБ.

## Требования

- Видеокарта NVIDIA Turing или новее с int4-тензорными ядрами: RTX 20xx / 30xx / 40xx, GTX 16xx, T4, A10, L4, A100. Hopper и Blackwell не проверены (int4-MMA там может не быть).
- Драйвер для CUDA 12.x. Видеопамять: ~1.8 ГБ во время файла, ~100 МБ в простое.
- Windows 10/11 или Linux (x86-64).
- AMD — экспериментально, см. [ниже](#amd-экспериментально).
- Для сборки: CUDA Toolkit 12.x, CMake 3.20+, MSVC 2019+ (Windows) или GCC 9+ (Linux), Python 3 для скриптов.
- [ffmpeg](https://ffmpeg.org/) в `PATH` — для всего, кроме wav 16 кГц моно.

## Быстрый старт

Собрать, а дальше одна команда скачает модели, поднимет сервер и откроет веб-клиент:

```sh
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
python scripts/start.py            # --all — восемь языков; --lan --key СЕКРЕТ — открыть в сети
```

То же по шагам:

```sh
python scripts/get-models.py                    # en-ru-uk + Silero VAD + определитель языка

# один файл
build/tachyscribe talk.mp3 models/en-ru-uk.tzf models/silero_vad.onnx talk.txt --out talk.srt

# сервер (только этот компьютер; в сеть — 0.0.0.0 вместе с --api-key)
build/tachyscribe --serve models/en-ru-uk.tzf models/silero_vad.onnx --http 127.0.0.1:8081
curl -F file=@talk.mp3 http://127.0.0.1:8081/v1/audio/transcriptions
curl -F file=@talk.mp3 -F response_format=verbose_json http://127.0.0.1:8081/inference
```

С библиотекой OpenAI для Python (в сам OpenAI ничего не уходит):

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8081/v1", api_key="local")
with open("talk.mp3", "rb") as f:
    print(client.audio.transcriptions.create(model="whisper-1", file=f).text)
```

На Windows команды запускаются из «x64 Native Tools Command Prompt», у программ — `.exe`. Сборка только под свою карту быстрее: `-DCMAKE_CUDA_ARCHITECTURES=native`.

Другие языки: `python scripts/get-models.py fr-de pl-cs-sk`, сервер с `--models fr-de,pl-cs-sk`, в запросе `language=de`, `language=pl` или `language=auto`.

## Запуск

```
tachyscribe <звук или видео> <модель.tzf> <silero_vad.onnx> <выход> [ключи]
tachyscribe --serve <модель.tzf> <silero_vad.onnx> --http host:port [ключи]
tachyscribe-cli <звук или видео> <выход> [ещё выходы] | --ping | --stop     # клиент запущенного сервера
```

Вид выхода — по расширению: `.txt`, `.srt`, `.vtt`, `.json`. Все ключи — `tachyscribe --help`. Главные:

| Ключ | Что делает |
|---|---|
| `--models a,b` | Ещё модели в пул (`fr-de`, `pl-cs-sk`, …) |
| `--lang <код>\|auto` | Язык одного файла; в сервере язык приходит в запросе |
| `--http host:port` | HTTP API (OpenAI и whisper.cpp) |
| `--api-key <ключ>` | Пускать только с `Authorization: Bearer <ключ>` (или `TACHYSCRIBE_API_KEY`) |
| `--max-upload <МБ>` | Не принимать файлы больше (0 — без предела) |
| `--web <папка>` | Ещё и веб-клиент на `127.0.0.1:8090` |
| `--keep <с>` | Сколько держать видеопамять после файла (5; `-1` — всегда) |
| `--http-old <команда>` | Чем поднять другой whisper-сервер для языков вне пула |
| `--planes 22` | W8A8 вместо W4A4: WER ниже ~на 1 пп, на ~40% медленнее |

Вопросы и ответы (по-английски): [docs/FAQ.md](docs/FAQ.md). HTTP API: [docs/API.md](docs/API.md). Как устроено: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## AMD (экспериментально)

Есть порт на HIP для встроенной графики Vega 8 (gfx90c): проверен только на этом чипе и только на Linux. Нужен ROCm, свой или в контейнере:

```sh
docker run --rm -v "$PWD":/w -w /w rocm/dev-ubuntu-24.04:6.3.4 bash scripts/build/build_vega.sh
```

Ключи и API те же. На Vega 8 с лимитом 12 Вт аудиокнига на 3.5 часа распознаётся за 39 с (около 320× реального времени).

## Тесты

```sh
python scripts/test.py
```

Скачивает открытые записи (LibriVox на немецком, польском, чешском; пример JFK из whisper.cpp) и проверяет ключи, все виды выхода, текст против `tests/expected/`, сервер, определение языка и смешанный файл.

Сообщения программы и веб-клиент по умолчанию на английском. Русский: переменная `TACHYSCRIBE_LANG=ru` для программы, переключатель в шапке для веб-клиента.

## Ограничения

- Качество — как у моделей tinyasr в int4: немецкий расходится с CPU-эталоном сильнее других языков (13% слов в W4A4, 9% в W8A8).
- Смена языка внутри фразы без паузы не делится: самая мелкая единица — фраза между паузами.
- Потокового режима пока нет: только готовые файлы.
- Письмо без пробелов между словами (китайский, кхмерский) субтитры пока не поддерживают.

## Благодарности

- [tinyasr](https://github.com/dkaraush/tinyasr) (dkaraush) — модели, формат и эталонная реализация, по которой сделан движок. Модели обучены в основном на [YODAS](https://huggingface.co/datasets/espnet/yodas3) (ESPnet, CC BY).
- [Silero VAD](https://github.com/snakers4/silero-vad) (MIT) — поиск речи.
- [whisper.cpp](https://github.com/ggml-org/whisper.cpp) (MIT) — HTTP API и встроенная страница повторяют его сервер.
- [cpp-httplib](https://github.com/yhirose/cpp-httplib) (MIT), [miniaudio](https://miniaud.io/) (общественное достояние / MIT-0), [stb_vorbis](https://github.com/nothings/stb) (общественное достояние / MIT).

См. [NOTICE](NOTICE). Лицензия: [GPL-3.0-or-later](LICENSE), как у tinyasr.
