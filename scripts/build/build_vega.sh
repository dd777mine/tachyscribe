#!/bin/bash
# [tachyscribe] Сборка под AMD Vega (gfx90c), экспериментальная. Нужен ROCm (hipcc) — свой или в контейнере:
#   bash scripts/build/build_vega.sh [ключи hipcc]
#   docker run --rm -v "$PWD":/w -w /w rocm/dev-ubuntu-24.04:6.3.4 bash scripts/build/build_vega.sh
# Выход: build/tachyscribe и build/tachyscribe-cli (папка — BUILD_DIR, имя движка — OUT). Единицы сборки компилируются параллельно.
cd "$(dirname "$0")/../.." || exit 1
B=${BUILD_DIR:-build}
command -v hipcc >/dev/null || { echo "[tachyscribe] no hipcc: install ROCm or build in the container (see the top of this file)"; exit 1; }
mkdir -p "$B/o"
H="hipcc -O3 -std=c++17 --offload-arch=gfx90c -Isrc $*"
t0=$(date +%s)
pids=()
names=()
run() {  # имя, команда...
    local n=$1; shift
    ( s=$(date +%s); "$@" > "$B/o/$n.log" 2>&1; c=$?; echo "[tachyscribe] $n: exit $c, $(( $(date +%s) - s )) s" >> "$B/o/$n.log"; exit $c ) &
    pids+=($!); names+=("$n")
}
run http $H -c src/http.cpp -o "$B/o/http.o"
run main $H -x hip -c src/main.cu -o "$B/o/main.o"
run client $H -c src/client.cpp -o "$B/o/client.obj"
for f in src/hip/vk_*.cpp; do
    n=$(basename "$f" .cpp)
    run "$n" $H -x hip -c "$f" -o "$B/o/$n.o"
done
rc=0
for i in "${!pids[@]}"; do
    wait "${pids[$i]}" || rc=1
    tail -1 "$B/o/${names[$i]}.log"
done
if [ $rc = 0 ]; then
    hipcc --offload-arch=gfx90c "$B"/o/*.o -o "$B/${OUT:-tachyscribe}" -lpthread -ldl -lrt > "$B/o/link.log" 2>&1 || rc=1
    hipcc "$B/o/client.obj" -o "$B/tachyscribe-cli" -lpthread >> "$B/o/link.log" 2>&1 || rc=1
fi
[ $rc = 0 ] || cat "$B"/o/*.log | grep -m40 -E 'error' | cut -c1-240
echo "[tachyscribe] total $(( $(date +%s) - t0 )) s, exit $rc"
exit $rc
