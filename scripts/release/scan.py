# [tachyscribe] Проверка перед выкладкой: в публичных файлах нет личного (пути, адреса, имена, почта, соседние проекты).
#   python scripts/release/scan.py        — пустой вывод и код 0 = можно выкладывать
# Публичное — то, что не попадает под .gitignore; список правил читается из него же (простые шаблоны: папка/, *.ext, имя).
import os, re, sys, fnmatch

R = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
# общие признаки личного; свои слова (имена, проекты, машины) — в scripts/private/scan_words.txt, он в репозиторий не идёт
BAD = [r'[\w.+-]+@(gmail|yandex|mail|outlook|hotmail)\.', r'192\.168\.\d', r'\b10\.\d+\.\d+\.\d+', r'[A-Za-z]:[\\/]+Users[\\/]', r'/home/\w+', r'/root/']
SKIP = ('third_party/', 'scripts/release/scan.py')          # чужой код как есть; сам список шаблонов
BIN = {'.exe', '.obj', '.lib', '.exp', '.wav', '.mp3', '.png', '.jpg', '.ico', '.tzf', '.onnx', '.bin', '.gz'}


def rules():
    p = os.path.join(R, '.gitignore')
    if not os.path.exists(p):
        sys.exit('[tachyscribe] no .gitignore')
    with open(p, encoding='utf-8') as f:
        return [s.strip() for s in f if s.strip() and not s.startswith('#')]


def ignored(rel, rs):
    parts = rel.split('/')
    for r in rs:
        if r.endswith('/'):
            d = r.strip('/')
            if '/' in d or r.startswith('/'):
                if rel.startswith(d + '/'):
                    return True
            elif d in parts[:-1]:
                return True
        elif '/' in r:
            if fnmatch.fnmatch(rel, r.lstrip('/')):
                return True
        elif fnmatch.fnmatch(parts[-1], r):
            return True
    return False


def main():
    sys.stdout.reconfigure(encoding='utf-8'); sys.stderr.reconfigure(encoding='utf-8')
    own = os.path.join(R, 'scripts', 'private', 'scan_words.txt')
    if os.path.exists(own):
        with open(own, encoding='utf-8') as f:
            BAD.extend(s.strip() for s in f if s.strip() and not s.startswith('#'))
    rs, pat, hits, n = rules(), re.compile('|'.join(BAD), re.I), 0, 0
    for d, ds, fs in os.walk(R):
        ds[:] = [x for x in ds if x != '.git' and not ignored(os.path.relpath(os.path.join(d, x), R).replace(os.sep, '/') + '/x', rs)]
        for f in fs:
            rel = os.path.relpath(os.path.join(d, f), R).replace(os.sep, '/')
            if ignored(rel, rs) or rel.startswith(SKIP) or os.path.splitext(f)[1].lower() in BIN:
                continue
            n += 1
            with open(os.path.join(d, f), encoding='utf-8', errors='replace') as h:
                for i, line in enumerate(h, 1):
                    m = pat.search(line)
                    if m:
                        hits += 1
                        print('%s:%d: %s' % (rel, i, m.group(0)))
    print('[tachyscribe] public files: %d, findings: %d' % (n, hits), file=sys.stderr)
    sys.exit(1 if hits else 0)


main()
