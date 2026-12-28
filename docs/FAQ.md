# FAQ

**Does anything leave my computer?**
No. Recognition runs on your GPU. The network is used once, by `scripts/get-models.py`, to download the models from the tinyasr repository.

**Which GPUs work?**
NVIDIA cards with tensor cores and int4. The engine is built and measured on a laptop RTX 2070 Super only; other RTX 20xx–40xx cards, T4, A10, L4 and A100 should work but have not been tried. GTX 16xx has no tensor cores; Hopper and Blackwell are untested and may lack int4 matrix instructions. There is also a port for the AMD Vega 8 (Linux), see the README.

**How much video memory does it need?**
About 1.8 GB while a file is processed, ~100 MB when the server is idle. `--keep <s>` sets how long memory is held after a file, `--keep -1` holds it permanently.

**Why is the first run slow?**
The engine converts the model into its GPU layout and saves it next to the model (`<model>.tzf.gpu…`). This takes a few seconds once; later starts read the cache.

**Which languages?**
English, Russian and Ukrainian with the default model; German and French (`fr-de`); Polish, Czech and Slovak (`pl-cs-sk`). Download with `python scripts/get-models.py fr-de pl-cs-sk`, start the server with `--models fr-de,pl-cs-sk`.

**A file mixes two languages. Is that handled?**
Yes, with `language=auto` and several models loaded: each phrase between pauses gets its own language. A switch inside a phrase is not split.

**Which formats can I send?**
16 kHz mono 16-bit WAV is read directly and is the fastest. Everything else needs `ffmpeg` in `PATH`. Playlists (HLS, DASH, ffconcat, SDP) are refused by the server: they point to other files instead of containing sound.

**Can I open the server to my network?**
Use `--http 0.0.0.0:8081 --api-key <key>` (or the `TACHYSCRIBE_API_KEY` variable) and consider `--max-upload`. The traffic is plain HTTP; across untrusted networks put a TLS reverse proxy in front.

**The port or the pipe is busy.**
Another server is already running. Stop it with `tachyscribe-cli --stop`, or give a second one its own `--http` port and `TACHYSCRIBE_PIPE` name.

**"not enough video memory"**
Another program holds the GPU. The server waits and retries; if it still fails, close that program or lower `--rows`.

**Is there streaming recognition?**
No, whole files only.

**How accurate is it?**
As accurate as the tinyasr models in int4: 0.7–1.4 points of word error rate worse than the CPU reference on our two human-transcribed sets (audiobook 23.3% against 22.0%, calls 31.2% against 30.5%). `--planes 22 --fe 22` closes the gap (22.1% / 30.3%) and is about 40–50% slower. See [BENCHMARKS.md](BENCHMARKS.md).

**Messages in Russian?**
Set `TACHYSCRIBE_LANG=ru`; the web client has a switch in the header.
