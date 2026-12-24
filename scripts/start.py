#!/usr/bin/env python3
# [tachyscribe] Запуск одной командой: докачать модели, поднять сервер с веб-клиентом и открыть его в браузере.
#   python scripts/start.py                  — английский, русский, украинский; только для этого компьютера
#   python scripts/start.py --all            — все восемь языков
#   python scripts/start.py --lan            — открыть и для других компьютеров сети (лучше вместе с --key)
#   python scripts/start.py --key СЕКРЕТ     — пускать к API только с ключом
# Остановить — Ctrl+C. Движок берётся из build/ (или из папки выше, если это распакованный релиз).
import argparse, os, subprocess, sys, time, urllib.request, webbrowser

R = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
EXE = '.exe' if os.name == 'nt' else ''


def engine():
    for d in ('', 'build', os.path.join('build', 'cm'), os.path.join('build', 'Release'), 'bin'):
        p = os.path.join(R, d, 'tachyscribe' + EXE)
        if os.path.isfile(p):
            return p
    sys.exit('[tachyscribe] no tachyscribe%s: build it (cmake -B build && cmake --build build) or download a release' % EXE)


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    a = argparse.ArgumentParser(description='tachyscribe: server and web client with one command')
    a.add_argument('--all', action='store_true', help='all languages (adds fr, de, pl, cs, sk)')
    a.add_argument('--lan', action='store_true', help='listen on the network, not only on this computer')
    a.add_argument('--port', type=int, default=8081, help='API port (8081)')
    a.add_argument('--web-port', type=int, default=8090, help='web client port (8090)')
    a.add_argument('--key', default=os.environ.get('TACHYSCRIBE_API_KEY', ''), help='API key')
    a.add_argument('--no-browser', action='store_true', help='do not open the browser')
    o = a.parse_args()
    G = engine()
    more = ['fr-de', 'pl-cs-sk'] if o.all else []
    need = [os.path.join(R, 'models', n) for n in ['en-ru-uk.tzf', 'silero_vad.onnx'] + [m + '.tzf' for m in more]]
    if not all(os.path.isfile(p) for p in need):
        if subprocess.call([sys.executable, os.path.join(R, 'scripts', 'get-models.py')] + more):
            sys.exit(1)
    host = '0.0.0.0' if o.lan else '127.0.0.1'
    args = [G, '--serve', need[0], need[1], '--http', '%s:%d' % (host, o.port),
            '--web', os.path.join(R, 'web'), '--web-port', str(o.web_port), '--web-host', host]
    if more:
        args += ['--models', ','.join(more)]
    env = dict(os.environ)
    if o.key:
        env['TACHYSCRIBE_API_KEY'] = o.key  # не в командной строке: её видят другие пользователи машины
    elif o.lan:
        print('[tachyscribe] warning: the server is open on the network without a key (--key)', flush=True)
    srv = subprocess.Popen(args, env=env)
    try:
        for _ in range(600):
            if srv.poll() is not None:
                sys.exit(srv.returncode)
            try:
                if urllib.request.urlopen('http://127.0.0.1:%d/health' % o.port, timeout=2).status == 200:
                    break
            except OSError:
                pass
            time.sleep(0.5)
        page = 'http://127.0.0.1:%d/' % o.web_port
        print('[tachyscribe] web: %s   API: http://127.0.0.1:%d/v1/audio/transcriptions   stop: Ctrl+C' % (page, o.port),
              flush=True)
        if not o.no_browser:
            webbrowser.open(page)
        sys.exit(srv.wait())
    except KeyboardInterrupt:
        srv.terminate()
        srv.wait()


main()
