#!/usr/bin/env python3
# [tachyscribe] Скачать модели tinyasr (GPL-3.0-or-later, github.com/dkaraush/tinyasr) в models/.
#   python scripts/get-models.py                     — en-ru-uk + Silero VAD + tinylid (определитель языка)
#   python scripts/get-models.py fr-de pl-cs-sk      — ещё модели в пул (имена — как в models/ апстрима, без .tzf.gz)
#   python scripts/get-models.py --list              — какие модели есть у апстрима
# Файлы с известной контрольной суммой проверяются; у остальных сумма печатается. Уже скачанное не качается заново.
import gzip, hashlib, json, os, sys, urllib.request

REPO = 'dkaraush/tinyasr'
# версия апстрима, с которой движок проверен: обновления там не ломают установку
COMMIT = '27a9038d667b49350b529dfcadb45c210f98be75'
RAW = 'https://raw.githubusercontent.com/%s/%s/models/' % (REPO, COMMIT)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models')
# sha256 распакованных файлов, проверенных с этим движком
KNOWN = {
    'en-ru-uk.tzf': '78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69',
    'fr-de.tzf': '18d414e8063fc51930fde88790432d1072043f8a23962c494371471d3cdbb4dc',
    'pl-cs-sk.tzf': '85fe86f3c4dd21c290d8e564def1b3c0b45c92590a39f17baf3205d16189ca84',
    'silero_vad.onnx': 'f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31',
    'tinylid.bin': '866dcbc28e0c02df2ef06bed564d0b94ccb7c680baa835fcc3f06ab01e7c123b',
}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def get(name):
    dst = os.path.join(OUT, name)
    if os.path.exists(dst) and (name not in KNOWN or sha(dst) == KNOWN[name]):
        print('[tachyscribe] already there: %s' % name)
        return True
    url = RAW + name + '.gz'
    print('[tachyscribe] downloading %s' % url, flush=True)
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            data = gzip.decompress(r.read())
    except Exception as e:
        print('[tachyscribe] cannot download %s: %s' % (name, e), file=sys.stderr)
        return False
    tmp = dst + '.part'
    with open(tmp, 'wb') as f:
        f.write(data)
    h = sha(tmp)
    if name in KNOWN and h != KNOWN[name]:
        os.remove(tmp)
        print('[tachyscribe] %s: checksum mismatch (did upstream update the file?): %s' % (name, h), file=sys.stderr)
        return False
    os.replace(tmp, dst)
    print('[tachyscribe] %s: %.1f MB, sha256 %s%s' % (name, len(data) / 1e6, h, '' if name in KNOWN else ' (not tested with the engine)'))
    return True


def listing():
    url = 'https://api.github.com/repos/%s/contents/models' % REPO
    with urllib.request.urlopen(url, timeout=30) as r:
        for x in json.load(r):
            if x['name'].endswith('.tzf.gz'):
                print('  %-24s %5.1f MB (compressed)' % (x['name'][:-7], x['size'] / 2 ** 20))


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    args = sys.argv[1:]
    if '--list' in args:
        return listing()
    os.makedirs(OUT, exist_ok=True)
    names = ['en-ru-uk.tzf', 'silero_vad.onnx', 'tinylid.bin'] + [a if a.endswith('.tzf') else a + '.tzf' for a in args]
    bad = [n for n in names if not get(n)]
    sys.exit(1 if bad else 0)


main()
