#!/usr/bin/env python3
# [tachyscribe] Проверка сборки одной командой, на открытых записях (скачиваются сами, с проверкой суммы):
#   python scripts/test.py              — все проверки; нужны build/ и models/ (python scripts/get-models.py fr-de pl-cs-sk)
#   python scripts/test.py --update     — переписать эталонные тексты tests/expected/ текущей сборкой
# Текст сверяется с эталоном по словам: на другой карте (другая архитектура) допускается расхождение до 5% слов.
import difflib, hashlib, json, os, shutil, socket, subprocess, sys, time, urllib.error, urllib.request

R = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA, EXP, OUT = os.path.join(R, 'tests', 'data'), os.path.join(R, 'tests', 'expected'), os.path.join(R, 'build', 'test-out')
MOD = os.path.join(R, 'models')
EXE = '.exe' if os.name == 'nt' else ''
# открытые записи: имя, адрес, sha256, сколько байт взять (0 — весь файл), язык
AUDIO = [
    ('jfk.wav', 'https://raw.githubusercontent.com/ggml-org/whisper.cpp/master/samples/jfk.wav',
     '59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e', 0, 'en'),
    ('de1.mp3', 'https://archive.org/download/einfabelbuch_2508_librivox/fabelbuch_01_etzel_64kb.mp3',
     '57f2e59f3a115ebb00a834003fb1aff7eaae4a20a74cf8e4d4f9b250643e4c14', 0, 'de'),
    ('pl1.mp3', 'https://archive.org/download/listy_z_podrozy_po_ameryce_2207_librivox/listyzpodrozypoameryce_01_sienkiewicz_64kb.mp3',
     '6daebbc21437da73f814310ee86f35c05c47a84eadf5b65d8e921cf0f3b303c4', 1024000, 'pl'),
    ('cs4.mp3', 'https://archive.org/download/krysar_2007_librivox/krysar_04_dyk_64kb.mp3',
     'e60611b3c4d3d692796912023c9694478447805249ac016e7fccf86c67abc2bb', 0, 'cs'),
]
bad = skipped = 0


def ok(name, cond, note=''):
    global bad
    bad += not cond
    print('%-6s %s %s' % ('ok' if cond else 'FAIL', name, note), flush=True)


def skip(name, why):
    global skipped
    skipped += 1
    print('%-6s %s (%s)' % ('skip', name, why), flush=True)


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def fetch():
    os.makedirs(DATA, exist_ok=True)
    for name, url, h, size, _ in AUDIO:
        p = os.path.join(DATA, name)
        if os.path.exists(p) and sha(p) == h:
            continue
        print('[tachyscribe] downloading %s' % url, flush=True)
        q = urllib.request.Request(url, headers={'Range': 'bytes=0-%d' % (size - 1)} if size else {})
        with urllib.request.urlopen(q, timeout=120) as r:
            d = r.read()
        d = d[:size] if size else d
        if hashlib.sha256(d).hexdigest() != h:
            sys.exit('[tachyscribe] %s: checksum mismatch' % name)
        with open(p, 'wb') as f:
            f.write(d)


def binary(n):
    for d in ('build', os.path.join('build', 'cm'), os.path.join('build', 'Release')):
        p = os.path.join(R, d, n + EXE)
        if os.path.exists(p):
            return p
    sys.exit('[tachyscribe] no %s: build first (cmake -B build && cmake --build build)' % n)


def words(t):
    return t.replace('\n', ' ').split()


def similar(a, b):
    return difflib.SequenceMatcher(None, words(a), words(b), autojunk=False).ratio()


def free_port():
    s = socket.socket()
    s.bind(('127.0.0.1', 0))
    p = s.getsockname()[1]
    s.close()
    return p


def stop(C, env, srv):
    subprocess.run([C, '--stop'], env=env, capture_output=True)
    try:
        srv.wait(30)
    except subprocess.TimeoutExpired:
        srv.kill()


def call(url, fields=(), file=None, key=None):
    """Request to the server: (status, body). fields - (name, value) pairs, file - path of the file to send."""
    import uuid
    head, body = {}, None
    if fields or file:
        b = uuid.uuid4().hex
        body = b''.join(('--%s\r\nContent-Disposition: form-data; name="%s"\r\n\r\n%s\r\n' % (b, k, v)).encode() for k, v in fields)
        if file:
            body += ('--%s\r\nContent-Disposition: form-data; name="file"; filename="%s"\r\n\r\n' % (b, os.path.basename(file))).encode()
            body += open(file, 'rb').read() + b'\r\n'
        body += ('--%s--\r\n' % b).encode()
        head['Content-Type'] = 'multipart/form-data; boundary=' + b
    if key:
        head['Authorization'] = 'Bearer ' + key
    try:
        with urllib.request.urlopen(urllib.request.Request(url, body, head), timeout=300) as r:
            return r.status, r.read().decode('utf-8')
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode('utf-8', 'replace')
    except OSError as e:  # сервер отверг запрос, не дочитав тело: соединение обрывается раньше ответа
        return 0, str(e)


def openai_api(G, C, tzf, vad):
    """OpenAI API, access key and upload limit, on a separate server with --api-key and --max-upload."""
    port, pipe = free_port(), 'tachyscribe-test-key-%d' % os.getpid()
    env = dict(os.environ, TACHYSCRIBE_PIPE=pipe)
    key = 'test-key'
    srv = subprocess.Popen([G, '--serve', tzf, vad, '--http', '127.0.0.1:%d' % port, '--api-key', key, '--max-upload', '1'],
                           env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = 'http://127.0.0.1:%d' % port
    wav = os.path.join(DATA, 'jfk.wav')
    stt = url + '/v1/audio/transcriptions'
    try:
        up = False
        for _ in range(180):
            st, _b = call(url + '/health')
            up = st == 200
            if up:
                break
            time.sleep(1)
        ok('server with a key: /health is open', up)
        if not up:
            return
        st, b = call(stt, file=wav)
        ok('no key: 401', st == 401 and 'API key' in b, str(st))
        ok('wrong key: 401', call(url + '/v1/models', key='wrong')[0] == 401)
        st, b = call(url + '/v1/models', key=key)
        ok('/v1/models', st == 200 and 'whisper-1' in b)
        st, b = call(stt, [('model', 'whisper-1')], wav, key)
        ok('v1: json', st == 200 and 'Americans' in json.loads(b).get('text', ''), str(st))
        st, b = call(stt, [('response_format', 'verbose_json'), ('timestamp_granularities[]', 'word'),
                           ('timestamp_granularities[]', 'segment')], wav, key)
        d = json.loads(b) if st == 200 else {}
        ok('v1: verbose_json with words', all(k in d for k in ('task', 'language', 'duration', 'text', 'segments', 'words'))
           and d['words'] and {'word', 'start', 'end'} <= set(d['words'][0]), str(st))
        st, b = call(stt, [('response_format', 'verbose_json')], wav, key)
        ok('v1: verbose_json has no words by default', st == 200 and 'words' not in json.loads(b))
        st, b = call(stt, [('response_format', 'srt')], wav, key)
        ok('v1: srt', st == 200 and b.startswith('1\n'))
        st, b = call(stt, [('stream', 'true')], wav, key)
        ok('v1: streaming gives a clear error', st == 400 and 'streaming' in json.loads(b)['error']['message'], b[:80])
        st, b = call(stt, [('temperature', 'abc')], wav, key)
        ok('v1: not a number in a field: 400', st == 400 and 'temperature' in b, str(st))
        ok('/inference: not a number in a field: 400', call(url + '/inference', [('offset_t', '1x')], wav, key)[0] == 400)
        ok('/inference with a key', call(url + '/inference', file=wav, key=key)[0] == 200)
        big = os.path.join(OUT, 'big.bin')
        open(big, 'wb').write(bytes(3 << 20))
        st, b = call(stt, file=big, key=key)
        ok('a file above --max-upload is refused', st in (413, 0), str(st))
        ok('the server survives the refusal', call(url + '/health')[0] == 200)
    finally:
        stop(C, env, srv)
    print('[tachyscribe] FAILURES: %d, skipped: %d' % (bad, skipped))


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    update = '--update' in sys.argv
    G, C = binary('tachyscribe'), binary('tachyscribe-cli')
    tzf, vad = os.path.join(MOD, 'en-ru-uk.tzf'), os.path.join(MOD, 'silero_vad.onnx')
    if not (os.path.exists(tzf) and os.path.exists(vad)):
        sys.exit('[tachyscribe] no models: python scripts/get-models.py fr-de pl-cs-sk')
    pool = [m for m in ('fr-de', 'pl-cs-sk') if os.path.exists(os.path.join(MOD, m + '.tzf'))]
    ff = shutil.which('ffmpeg') is not None
    fetch()
    os.makedirs(OUT, exist_ok=True)
    run = lambda *a: subprocess.run([G, *a], capture_output=True, text=True, encoding='utf-8', errors='replace')

    # ключи и ошибки
    v = run('--version')
    ok('--version', v.returncode == 0 and 'tachyscribe' in v.stdout, v.stdout.strip())
    ok('--help', run('--help').returncode == 0)
    # у сборки под AMD свои ядра и чуть другие числа — и свои эталоны
    exp = os.path.join(EXP, 'vega') if 'HIP' in v.stdout else EXP
    os.makedirs(exp, exist_ok=True)
    e = run(os.path.join(DATA, 'jfk.wav'), os.path.join(MOD, 'nope.tzf'), vad, os.path.join(OUT, 'x.txt'))
    ok('missing model gives a clear error', e.returncode == 1 and 'nope.tzf' in e.stderr)
    e = run(os.path.join(DATA, 'jfk.wav'), tzf, vad, os.path.join(OUT, 'x.txt'), '--bogus', '1')
    ok('unknown option gives a clear error', e.returncode == 1 and '--bogus' in e.stderr)

    # один файл: текст против эталона, выходы всех видов
    for name, _, _, _, lang in AUDIO:
        if not name.endswith('.wav') and not ff:
            skip(name, 'no ffmpeg in PATH')
            continue
        need = {'de': 'fr-de', 'pl': 'pl-cs-sk', 'cs': 'pl-cs-sk'}.get(lang)
        if need and need not in pool:
            skip(name, 'no model %s' % need)
            continue
        base = os.path.join(OUT, name.split('.')[0])
        extra = ['--models', ','.join(pool), '--lang', lang] if need else []
        r = run(os.path.join(DATA, name), tzf, vad, base + '.txt', '--out', base + '.srt', '--out', base + '.vtt', '--out', base + '.json', *extra)
        if r.returncode:
            ok(name, False, r.stderr.strip()[-300:])
            continue
        got = open(base + '.txt', encoding='utf-8').read()
        ep = os.path.join(exp, name.split('.')[0] + '.txt')
        if update or not os.path.exists(ep):
            open(ep, 'w', encoding='utf-8', newline='\n').write(got)
        sim = similar(got, open(ep, encoding='utf-8').read())
        ok('%s: text (%s)' % (name, lang), sim >= 0.95, 'match %.1f%%' % (sim * 100))
        srt, vtt = open(base + '.srt', encoding='utf-8').read(), open(base + '.vtt', encoding='utf-8').read()
        js = json.load(open(base + '.json', encoding='utf-8'))
        ok('%s: srt / vtt / json' % name, srt.startswith('1\n') and vtt.startswith('WEBVTT') and len(js) > 0)
        if name == 'de1.mp3':  # мелкие пачки (здесь их несколько) дают тот же текст байт в байт
            r = run(os.path.join(DATA, name), tzf, vad, base + '.rows.txt', '--rows', '2048', *extra)
            ok('%s: the same text with --rows 2048' % name, r.returncode == 0 and open(base + '.rows.txt', encoding='utf-8').read() == got,
               r.stderr.strip()[-200:])

    # сервер: HTTP как у whisper.cpp, автоязык, смешанный файл
    port, pipe = free_port(), 'tachyscribe-test-%d' % os.getpid()
    env = dict(os.environ, TACHYSCRIBE_PIPE=pipe)
    args = [G, '--serve', tzf, vad, '--http', '127.0.0.1:%d' % port] + (['--models', ','.join(pool)] if pool else [])
    srv = subprocess.Popen(args, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = 'http://127.0.0.1:%d' % port
    try:
        up = False
        for _ in range(180):
            try:
                up = urllib.request.urlopen(url + '/health', timeout=2).status == 200
            except Exception:
                pass
            if up:
                break
            time.sleep(1)
        ok('server started', up)
        if not up:
            return
        ok('client: --ping', subprocess.run([C, '--ping'], env=env, capture_output=True).returncode == 0)
        langs = json.load(urllib.request.urlopen(url + '/languages'))
        ok('/languages', {'ru', 'uk', 'en'} <= {x['code'] for x in langs['languages']}, ' '.join(x['code'] for x in langs['languages']))

        def ask(name, **f):
            import uuid
            b = uuid.uuid4().hex
            body = b''.join(b'--%s\r\nContent-Disposition: form-data; name="%s"\r\n\r\n%s\r\n' % (b.encode(), k.encode(), str(x).encode())
                            for k, x in f.items())
            data = open(os.path.join(DATA, name), 'rb').read()
            body += b'--%s\r\nContent-Disposition: form-data; name="file"; filename="%s"\r\n\r\n' % (b.encode(), name.encode()) + data
            body += b'\r\n--%s--\r\n' % b.encode()
            q = urllib.request.Request(url + '/inference', body, {'Content-Type': 'multipart/form-data; boundary=' + b})
            return json.load(urllib.request.urlopen(q, timeout=300))

        d = ask('jfk.wav', response_format='verbose_json', language='en')
        seg = d.get('segments') or [{}]
        ok('HTTP verbose_json: whisper.cpp fields', all(k in d for k in ('task', 'language', 'duration', 'text', 'segments'))
           and all(k in seg[0] for k in ('start', 'end', 'text', 'words')), d.get('text', '')[:60])
        if ff and 'fr-de' in pool:
            d = ask('de1.mp3', response_format='verbose_json')
            ok('auto: German detected', d.get('language') == 'german', d.get('language', '?'))
        else:
            skip('auto: German', 'no ffmpeg or fr-de')
        if ff and len(pool) == 2:
            mix = os.path.join(OUT, 'mix.wav')  # склейка de + pl + cs с паузами 1.5 с
            parts = [os.path.join(DATA, n) for n in ('de1.mp3', 'pl1.mp3', 'cs4.mp3')]
            flt = ''.join('[%d:a]aresample=16000,aformat=channel_layouts=mono,apad=pad_dur=1.5[a%d];' % (i, i) for i in range(3))
            subprocess.run(['ffmpeg', '-v', 'quiet', '-y', *sum([['-i', p] for p in parts], []), '-filter_complex',
                            flt + '[a0][a1][a2]concat=n=3:v=0:a=1', '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', mix], check=True)
            shutil.copy(mix, os.path.join(DATA, 'mix.wav'))
            p1 = ask('pl1.mp3', response_format='json', language='pl').get('text')
            d = ask('mix.wav', response_format='verbose_json')
            seen = {d.get('language')} | {s.get('language') for s in d.get('segments', []) if s.get('language')}
            ok('mixed file: language per phrase', {'german', 'polish', 'czech'} <= seen, ', '.join(sorted(x for x in seen if x)))
            # длинный файл другой моделью пула не должен менять ответы на следующие запросы
            p2 = ask('pl1.mp3', response_format='json', language='pl').get('text')
            ok('server: the answer does not depend on earlier requests', p1 == p2)
        else:
            skip('mixed file', 'needs ffmpeg and both pool models')
    finally:
        stop(C, env, srv)
    openai_api(G, C, tzf, vad)


main()
sys.exit(1 if bad else 0)
