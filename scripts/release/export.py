#!/usr/bin/env python3
# [tachyscribe] Папка для GitHub: копия только того, что не закрыто .gitignore.
#   python scripts/release/export.py [куда]      — по умолчанию ../tachyscribe рядом с проектом
# Папка пересоздаётся целиком; .git в ней (если уже есть) сохраняется.
import os, shutil, subprocess, sys, tempfile

R = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    out = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, '..', 'tachyscribe'))
    if out == R or R.startswith(out + os.sep):
        sys.exit('[tachyscribe] not here: that is the project itself or a folder above it')
    if os.path.isdir(out) and os.listdir(out) and not os.path.isfile(os.path.join(out, 'CMakeLists.txt')):
        sys.exit('[tachyscribe] %s holds something else' % out)
    with tempfile.TemporaryDirectory() as g:
        # временный пустой репозиторий: список файлов по правилам .gitignore, без .git в самом проекте
        subprocess.run(['git', 'init', '-q', '--bare', g], check=True)
        names = subprocess.run(['git', '--git-dir=' + g, '--work-tree=' + R, 'ls-files', '-o', '-z', '--exclude-standard'],
                               check=True, capture_output=True, cwd=R).stdout.decode('utf-8').split('\0')
    names = [n for n in names if n]
    os.makedirs(out, exist_ok=True)
    for x in os.listdir(out):
        p = os.path.join(out, x)
        if x != '.git':
            shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    for n in names:
        d = os.path.join(out, n)
        os.makedirs(os.path.dirname(d), exist_ok=True)
        shutil.copy2(os.path.join(R, n), d)
    print('[tachyscribe] %s: %d files' % (out, len(names)))


main()
