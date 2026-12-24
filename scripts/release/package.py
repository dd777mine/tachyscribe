#!/usr/bin/env python3
# [tachyscribe] Архив релиза: программы из build/cm (или build/), веб-клиент, скрипты моделей и запуска, документы.
#   python scripts/release/package.py  → build/dist/tachyscribe-<версия>-<система>-x64.zip и его sha256
# Моделей в архиве нет: scripts/start.py качает их при первом запуске.
import hashlib, os, re, sys, zipfile

R = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
EXE = '.exe' if os.name == 'nt' else ''
FILES = ['LICENSE', 'NOTICE', 'README.md', 'README.ru.md', 'CHANGELOG.md', 'start.bat', 'docs', 'web', 'scripts/start.py', 'scripts/get-models.py']


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    ver = re.search(r'TA_VERSION\s+"([^"]+)"', open(os.path.join(R, 'src', 'version.h'), encoding='utf-8').read()).group(1)
    name = 'tachyscribe-%s-%s-x64' % (ver, 'windows' if os.name == 'nt' else 'linux')
    bins = []
    for n in ('tachyscribe', 'tachyscribe-cli'):
        p = next((q for q in (os.path.join(R, d, n + EXE) for d in (os.path.join('build', 'cm'), 'build')) if os.path.isfile(q)), None)
        if not p:
            sys.exit('[tachyscribe] no %s: build with CMake first' % n)
        bins.append((p, n + EXE))
        newest = max(os.path.getmtime(os.path.join(d, x)) for d, _, xs in os.walk(os.path.join(R, 'src')) for x in xs)
        if os.path.getmtime(p) < newest and n == 'tachyscribe':
            sys.exit('[tachyscribe] %s is older than the sources: build it again' % p)
    out = os.path.join(R, 'build', 'dist')
    os.makedirs(out, exist_ok=True)
    z = os.path.join(out, name + '.zip')
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as a:
        for p, n in bins:
            a.write(p, name + '/' + n)
        for f in FILES:
            p = os.path.join(R, f)
            for q in ([p] if os.path.isfile(p) else sorted(os.path.join(d, x) for d, _, xs in os.walk(p) for x in xs)):
                a.write(q, name + '/' + os.path.relpath(q, R).replace(os.sep, '/'))
    h = hashlib.sha256(open(z, 'rb').read()).hexdigest()
    open(z + '.sha256', 'w', newline='\n').write('%s  %s\n' % (h, name + '.zip'))
    print('[tachyscribe] %s (%.1f MB)\n  sha256 %s' % (z, os.path.getsize(z) / 1e6, h))


main()
