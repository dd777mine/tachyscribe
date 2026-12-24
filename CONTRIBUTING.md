# Contributing

Bug reports and pull requests are welcome.

**A bug report** needs the output of `tachyscribe --version`, the GPU and driver, the command line, and what the program printed. If a particular recording triggers it, say what format and length it is; attach it only if you may share it.

**Before a pull request:**

1. `python scripts/test.py` passes on the platform you changed (it downloads public-domain samples).
2. `python scripts/release/scan.py` reports nothing: no local paths, addresses or personal data.
3. A change to a CUDA kernel must not change the recognised text unless that is the point; say which recordings you compared and how fast it was before and after.

Build and source map: [README.md](README.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Source comments are in Russian; English is fine in issues and pull requests.

Contributions are accepted under [GPL-3.0-or-later](LICENSE).
