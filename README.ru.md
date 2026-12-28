![Tachyscribe — распознавание речи на вашей видеокарте NVIDIA](docs/cover.svg)

*[English version](README.md)*

[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](LICENSE)
[![Platforms: Windows, Linux](https://img.shields.io/badge/platforms-Windows%20%7C%20Linux-lightgrey.svg)](#требования)
[![build](https://github.com/dd777mine/tachyscribe/actions/workflows/build.yml/badge.svg?branch=main)](https://github.com/dd777mine/tachyscribe/actions/workflows/build.yml)

**Распознавание речи на видеокартах NVIDIA: русская аудиокнига на 3,5 часа распознаётся за 1,12 секунды — от запуска процесса до выхода — на ноутбучной RTX 2070 Super в схеме питания «Silent» от сети.**

Tachyscribe (от греческого «тахис» — быстрый) — свой движок на CUDA для моделей [tinyasr](https://github.com/dkaraush/tinyasr) (энкодер Zipformer2 + трансдьюсер TDT). Модели tinyasr, не наши: `scripts/get-models.py` скачивает их из репозитория tinyasr. Весь путь — на видеокарте: поиск речи, признаки, энкодер, декодер, время слов. Движок понимает два API: распознавания OpenAI (`/v1/audio/transcriptions`) и сервера `whisper.cpp`, так что готовым клиентам нужно только сменить адрес. Всё считается на своей машине. Есть порт на HIP для встроенной графики AMD Vega 8 (gfx90c, Linux) — см. [ниже](#amd-vega-8).

## Скорость и точность

| | Этот движок (W4A4, GPU) | Эталон tinyasr (CPU, 8 потоков) |
|---|---|---|
| Аудиокнига на русском, 3,5 ч | **1,12 с** (≈ в 11 300 раз быстрее реального времени) | 325 с |
| Телефонные звонки, 4,6 ч | **1,16 с** (≈ в 14 200 раз быстрее реального времени) | — |
| 25 с речи через HTTP | **27 мс** счёта, 46 мс запрос | — |
| WER, книга / звонки | 23,3% / 31,2% | 22,0% / 30,5% |

Ноутбучная RTX 2070 Super (115 Вт), Windows 11, драйвер 596.21, схема питания «Silent», от сети. Аудиокнига и звонки: время всего процесса, медиана 5 прогонов, видеокарта остывает до ≤ 55 °C перед каждым прогоном. HTTP: медиана 10 запросов (видеокарта остывает перед серией), счёт — заголовок `X-Processing-Ms`. WER — против человеческих расшифровок. Методика и другие числа: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Быстрый старт

Собрать, а дальше одна команда скачает модели, поднимет сервер и откроет веб-клиент:

```sh
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
python scripts/start.py            # --all — восемь языков; --lan --key СЕКРЕТ — открыть в сети
```

Или один файл и запрос curl вручную:

```sh
python scripts/get-models.py                    # en-ru-uk + Silero VAD + определитель языка
build/tachyscribe talk.mp3 models/en-ru-uk.tzf models/silero_vad.onnx talk.txt --out talk.srt
build/tachyscribe --serve models/en-ru-uk.tzf models/silero_vad.onnx --http 127.0.0.1:8081
curl -F file=@talk.mp3 http://127.0.0.1:8081/v1/audio/transcriptions
```

На Windows команды запускаются из «x64 Native Tools Command Prompt», у программ — `.exe`. Сборка только под свою карту быстрее: `-DCMAKE_CUDA_ARCHITECTURES=native`.

**Архив для Windows:** распакуйте и запустите двойным кликом `start.bat` — он поднимет сервер, загрузит модель по умолчанию и откроет веб-клиент в браузере (в первый раз модели скачиваются, для этого нужен Python 3; дальше Python не нужен). `start.bat all` добавит немецкий, французский, польский, чешский и словацкий. `start.bat` из корня проекта после сборки работает так же.

## Что умеет

- **Маленький:** одна программа (~18 МБ под четыре цели: Turing, Ampere, Ada, Hopper; ~8 МБ под одну) и ~38 МБ модели на группу языков; ни Python, ни PyTorch ставить не нужно.
- **Быстро:** веса и активации int4 на тензорных ядрах (`mma.m8n8k32.s4`), внимание без матрицы оценок в памяти, весь файл пачками, все куски декодируются сразу.
- **Совместим с OpenAI:** `POST /v1/audio/transcriptions` и `GET /v1/models`; официальные библиотеки OpenAI работают, если указать им наш `base_url`.
- **Замена сервера whisper.cpp:** `POST /inference` с теми же полями и ответами `json` / `verbose_json` / `text` / `srt` / `vtt`, `GET /health`.
- **Языки:** английский, русский, украинский сразу; немецкий, французский, польский, чешский, словацкий — дополнительными моделями. Можно загрузить несколько моделей, запрос выбирает нужную по языку.
- **Определение языка** (`language=auto`): маленький определитель на видеокарте слушает шесть окон файла (около 10 мс). Смешанные файлы разбирает каскад: неуверенные места проверяются и пересчитываются нужной моделью, у каждой фразы — свой язык.
- **Любой звук и видео:** wav 16 кГц моно читается сразу, остальное раскодирует ffmpeg параллельно с распознаванием.
- **Время слов и субтитры:** TXT, SRT, VTT, JSON.
- **Режим сервера:** контекст CUDA, веса и буферы готовы между файлами; видеопамять отдаётся после заданного простоя.
- **Необязательный веб-клиент** (`web/`): перетащить файл, слушать с подсветкой текущего слова, искать, выгружать. Звук достаётся в браузере: видео 1,2 ГБ уходит как ~110 МБ.

## Снимок экрана

![Веб-клиент: плеер с подсветкой текущего слова, поиск и выгрузка](docs/screenshot.png)

*Необязательный веб-клиент на открытой записи LibriVox.*

## Примеры API

Оба API отвечают на одном порту. С `--api-key <ключ>` (или переменной `TACHYSCRIBE_API_KEY`) каждый запрос к API требует `Authorization: Bearer <ключ>`.

```sh
# API OpenAI: обратно просто текст
curl -F file=@talk.mp3 http://127.0.0.1:8081/v1/audio/transcriptions
curl -F file=@talk.mp3 -F response_format=verbose_json -F language=auto http://127.0.0.1:8081/v1/audio/transcriptions
# API сервера whisper.cpp: фразы, слова и язык каждой фразы
curl -F file=@talk.mp3 -F response_format=verbose_json -F language=auto http://127.0.0.1:8081/inference
# модели и здоровье
curl http://127.0.0.1:8081/v1/models
curl http://127.0.0.1:8081/health
```

С библиотекой OpenAI для Python (в сам OpenAI ничего не уходит):

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8081/v1", api_key="local")
with open("talk.mp3", "rb") as f:
    print(client.audio.transcriptions.create(model="whisper-1", file=f).text)
```

Другие языки: `python scripts/get-models.py fr-de pl-cs-sk`, сервер с `--models fr-de,pl-cs-sk`, в запросе `language=de`, `language=pl` или `language=auto`.

## Командная строка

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
| `--planes 22 --fe 22` | W8A8 вместо W4A4: WER 23,3% → 22,1% на аудиокниге и 31,2% → 30,3% на звонках, примерно на 40–50% медленнее |

## Требования

- Видеокарта NVIDIA с тензорными ядрами и int4. Проверена только ноутбучная RTX 2070 Super. Должны подойти остальные RTX 20xx, RTX 30xx / 40xx, T4, A10, L4, A100 — на них движок не запускался. У GTX 16xx тензорных ядер нет, на них движок, скорее всего, не заработает; Hopper и Blackwell не проверены (int4-MMA там может не быть).
- Драйвер для CUDA 12.x. Видеопамять: ~1,8 ГБ во время файла, ~100 МБ в простое.
- Windows 10/11 или Linux (x86-64 с AVX2).
- AMD — Vega 8 на Linux, см. [ниже](#amd-vega-8).
- Для сборки: CUDA Toolkit 12.x, CMake 3.20+, MSVC 2019+ (Windows) или GCC 9+ (Linux), Python 3 для скриптов.
- [ffmpeg](https://ffmpeg.org/) в `PATH` — для всего, кроме wav 16 кГц моно.

## Ограничения

- Качество — как у моделей tinyasr в int4: на 0,7–1,4 пункта WER хуже эталона на процессоре на наших двух наборах с человеческими расшифровками (аудиокнига 23,3% против 22,0%, звонки 31,2% против 30,5%). `--planes 22 --fe 22` закрывает разрыв (22,1% / 30,3%) и работает примерно на 40–50% медленнее. Немецкий расходится с эталоном на процессоре сильнее других языков (15% слов в W4A4, 9% в W8A8, выборки по две минуты).
- Смена языка внутри фразы без паузы не делится: самая мелкая единица — фраза между паузами.
- Потокового режима пока нет: только готовые файлы.
- Письмо без пробелов между словами (китайский, кхмерский) субтитры пока не поддерживают.
- Сервер говорит по простому HTTP. Если открываете его в сеть (`--http 0.0.0.0:8081`), всегда задавайте `--api-key` и подумайте про `--max-upload`; через недоверенные сети ставьте спереди TLS-прокси.
- Не проверено: Linux с картой NVIDIA проверен лишь частично, веб-клиент не проверялся в Firefox. CI собирает движок под Linux, Windows и Vega 8 (HIP), но видеокарты у него нет, поэтому само распознавание там не запускается.

## AMD Vega 8

Есть порт на HIP для встроенной графики Vega 8 (gfx90c): проверен только на этом чипе и только на Linux. Нужен ROCm, свой или в контейнере:

```sh
docker run --rm -v "$PWD":/w -w /w rocm/dev-ubuntu-24.04:6.3.4 bash scripts/build/build_vega.sh
```

Ключи и API те же. На Vega 8 с лимитом 12 Вт аудиокнига на 3,5 часа распознаётся за 39 с (около 320 × реального времени).

## Тесты

```sh
python scripts/test.py
```

Скачивает открытые записи (LibriVox на немецком, польском, чешском; пример JFK из whisper.cpp) и проверяет ключи, все виды выхода, текст против `tests/expected/`, сервер, определение языка и смешанный файл.

Сообщения программы и веб-клиент по умолчанию на английском. Русский: переменная `TACHYSCRIBE_LANG=ru` для программы, переключатель в шапке для веб-клиента. Комментарии в исходниках — на русском.

## Документация

- [docs/FAQ.md](docs/FAQ.md) — частые вопросы (по-английски)
- [docs/API.md](docs/API.md) — HTTP API
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — как устроено
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — методика и числа
- [CHANGELOG.md](CHANGELOG.md) — что в релизе
- [CONTRIBUTING.md](CONTRIBUTING.md) — как сообщить об ошибке и прислать правку

## Благодарности

- [tinyasr](https://github.com/dkaraush/tinyasr) (dkaraush) — модели, формат и эталонная реализация, по которой сделан движок. Модели не наши; обучены в основном на [YODAS](https://huggingface.co/datasets/espnet/yodas3) (ESPnet, CC BY).
- [Silero VAD](https://github.com/snakers4/silero-vad) (MIT) — поиск речи.
- [whisper.cpp](https://github.com/ggml-org/whisper.cpp) (MIT) — HTTP API и встроенная страница повторяют его сервер.
- [cpp-httplib](https://github.com/yhirose/cpp-httplib) (MIT), [miniaudio](https://miniaud.io/) (общественное достояние / MIT-0), [stb_vorbis](https://github.com/nothings/stb) (общественное достояние / MIT).

См. [NOTICE](NOTICE).

## Лицензия

[GPL-3.0-or-later](LICENSE), как у tinyasr.
