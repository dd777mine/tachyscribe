// [tachyscribe] Движок: веса на GPU, энкодер пачками кусков, TDT-декодер на все куски сразу.
#pragma once
#include <chrono>
#include <cstdio>
#include "tzf.h"
#include "hostio.h"
#include <functional>
#include "audio.h"
#include "kernels/gemm.cuh"
#include "kernels/ff.cuh"
#include "kernels/attn.cuh"
#include "kernels/conv.cuh"
#include "kernels/fbank.cuh"
#include "kernels/decoder.cuh"
#include "kernels/vad.cuh"
#ifdef TA_HIP
#include "hip/vk.h"
#include "hip/vvad.h"
#include "hip/vatt.h"
#include "hip/vconv.h"
#endif

struct Lin {
    uint4 * W = nullptr;
    ParH * P = nullptr;
    int N = 0, N32 = 0, KB = 0, K = 0, pa = 2, pw = 2;
    int vg = 0;  // Vega: веса в раскладке V0 (k_vgemm), иначе RTX
};
struct Planes {
    int pa = 1, pw = 1;
};
// группы точности: стек i (0..5) x узел (внимание att, нелинейное внимание nl, self_attn sa, ff1, ff2, ff3, свёрточный модуль cv) -> i * 7
// + t; вход: c7, cnx (ConvNeXt ff), eout
// слитное ядро — одна группа: обе матрицы FF, обе пары sa и cv слоя, вход и выход nl
static constexpr int NG = 45, G_C7 = 42, G_CNX = 43, G_EOUT = 44;
static const char * const GNAME[7] = {"att", "nl", "sa", "ff1", "ff2", "ff3", "cv"};
inline std::string gname(int g) {
    return g == G_C7 ? "c7" : g == G_CNX ? "cnx" : g == G_EOUT ? "eout" : std::to_string(g / 7) + GNAME[g % 7];
}

struct ConvW {
    Lin in, out;
    __half *w, *bs, *kw, *kb, *sc;
};
struct LayerW {
    Lin att, ff[3][2], nin, nout, sin[2], sout[2];
    ConvW cv[2];
    __half * pos;
    float lscale;
};
struct StackW {
    int d, ds, H, K, hid, n;
    LayerW l[3];
    float down[8];
    float * comb;
};

struct Level {
    Blk *b32, *b64;
    int n32, n64;
};  // блоки строк стека с данным даунсэмплингом
struct Sub {
    int r0, r1, b0, nb;
};  // доля пачки для входа: строки [r0, r1) и её блоки в lv[0].b32
struct Batch {
    std::vector<Sub> sub;
    int first, count, rows, ep0;
    Level lv[4];
    int * grp;
    Seq * seq;
    MelSeq * ms;
    int2 * jobs;
    int nj;
    int * keep;
};

// всё, что нужно счёту от модели: простая структура с указателями на один блок в памяти GPU (её целиком хранит кэш, см. load.cuh)
struct Weights {
    // языков в модели не больше; от языка зависят только eout (сдвиг), выход декодера и (TZF6) смещение dproj
    static constexpr int NL = 8;
    // nl — языков в файле; eou — номер токена «конец реплики» (-1 — нет головы eou_head, тогда 12 — кавычка); ldec — есть вектор языка
    // lang_dec
    int nl = 3, eou = 12, ldec = 0;
    char code[NL][8] = {};  // коды языков из файла (lang.K)
    char quo[NL][2][5] = {};  // кавычки языка вместо « » (lang.K.quotes), пусто — как пишет модель
    Planes enc, fe, dec;
    uint8_t gp[48] = {};  // плоскости по группам (1 — A4, 2 — A8), см. NG; задаёт main, по ним собраны веса
    Planes pg(int g) const {
        Planes p;
        p.pa = p.pw = gp[g];
        return p;
    }
    // dproj[k] свой только при ldec, иначе всегда dproj[0]
    StackW s[6];
    Lin c7, pw[2], eout[NL], eproj, jout[NL], hh, dproj[NL];
    float eout_ls;
    uint4 *w0, *w1;
    __half *b0, *b1, *dw7, *dw7b;
    float ow[2];
    __half * ih;
    float * ct[2];
    int * ids[NL];
    int nv[NL];
    float *win, *mw;
    int * m0;
    float2 * tw;
    VadW vad;
    float vad_on, vad_off;
};

struct Engine : Weights {
    static constexpr int FR = 24576;  // строк 50 Гц в доле входа: столько живут широкие буферы c4, c7o, dw
    static constexpr int PMAX = 1700;  // наибольшая длина куска на 50 Гц
    std::vector<std::string> pieces;
    int lang = 1;
    // score — просить у декодера сумму log p выданных токенов (lp): по ней выбирается язык
    bool score = false;
    double lp = 0;
    // conf — ещё и log p каждого токена (tlp, по кускам как токены): по ним каскад ищет неуверенные места
    bool conf = false;
    std::vector<std::vector<float>> tlp;
    // буферы
    __half *mel, *c4, *c7o, *dw, *A, *B, *Q, *Kf, *N, *Z, *V, *O, *G, *G2, *Y[6], *mixc = nullptr, *E, *EP, *T2 = nullptr;
    float * lse;
    size_t vram = 0, nc7 = 0;
    int steps = 0;

    // замер по ядрам (--prof 1): синхронизация после каждого запуска
    int prof = 0;
    std::map<std::string, double> pt;
    std::chrono::steady_clock::time_point last;
    void tick(const char * name, int ds = 0, int g = -1) {  // --prof 2: ещё и время по группам точности (g)
        if (!prof) return;
        CK(cudaDeviceSynchronize());
        const auto n = std::chrono::steady_clock::now();
        const double v = std::chrono::duration<double, std::milli>(n - last).count();
        last = n;
        pt[name] += v;
        if (ds) pt[std::string("  stack ds=") + std::to_string(ds) + " " + name] += v;
        if (prof == 2 && g >= 0) pt["  group " + gname(g)] += v;
    }

    void warm(const char * tzf);  // прогреть кэш весов ещё до контекста CUDA
    // из кэша рядом с моделью или сборкой заново; копию блока весов (wsrc -> wdst) делает вызывающий
    void load(const char * tzf, const char * onnx);
    MapFile cache;
    const uint8_t * wsrc = nullptr;
    uint8_t *wdst = nullptr, *wbase = nullptr;
    size_t wn = 0, wsize = 0;
    std::string cpath;
    void unload();  // отдать видеопамять весов; следующий load возьмёт их из кэша
    void build(const char * tzf, const char * onnx, struct Loader & ld);
    // VAD по частям: ядра на окна [w0, w1) ставятся в очередь, вероятности придут в vp; ready(n) ждёт первых n отсчётов на GPU
    void vad_run(const short * pcm, size_t n, int w0, int w1, const std::function<void(size_t)> & ready);
    // вероятности до окна w1 уже на хосте: дописывает флаги речи по кадрам 40 мс до nf
    void vad_flags(int w1, size_t nf, std::vector<uint8_t> & f);
    float *vp = nullptr, *vpd = nullptr;
    int vd = 0;
    bool von = false;
    void alloc(int rows, int ep_rows);
    void encode(const short * pcm, const Batch & b);
    void layer(const StackW & st, int l, const Level & v, int rows);
    void lin(const Lin & L, LinArg a, int M);
    void ff(const Lin & a1, const Lin & a2, FfArg a, int M, int D);
    void wide(const Lin & L, FfArg a, int M, int D);
    std::vector<std::vector<int>> decode(const std::vector<std::pair<int, int>> & spans);
    // память могли занять другие программы: это ошибка запроса, не процесса
    static void mem(cudaError_t r) {
        if (r == cudaErrorMemoryAllocation) throw Err(TR("not enough video memory", "не хватило видеопамяти"));
        CK(r);
    }
    template <class T>
    T * gpu(size_t n, bool zero = true) {
        T * p;
        mem(cudaMalloc(&p, n * sizeof(T)));
#ifdef TA_NOZERO
        // отладка: без обнуления compute-sanitizer --tool initcheck видит чтения того, что ядра не писали
        zero = false;
#endif
        if (zero) CK(cudaMemset(p, 0, n * sizeof(T)));
        vram += n * sizeof(T);
        own.push_back({p, n * sizeof(T)});
        return p;
    }
    std::vector<std::pair<void *, size_t>> own;  // всё выделенное через gpu(): рабочие буферы без весов
#ifdef TA_HIP
    VScr vs;  // строки A4 для k_vgemm
    __half * c01w = nullptr;  // веса второй свёртки входа в естественной раскладке (src/hip/vconv.h)
    void vgrow(size_t rows, int Kp);
#endif
    uint8_t * dbuf = nullptr;
    size_t dcap = 0;  // буферы декодера одним блоком
    const uint8_t * mixw = nullptr;  // блок весов, по которому посчитана mixc
    void drop() {
        for (auto & q : own) {
            CK(cudaFree(q.first));
            vram -= q.second;
        }
        own.clear();
        mixc = nullptr;
        mixw = nullptr;
        dbuf = nullptr;
        dcap = 0;
#ifdef TA_HIP
        vs = VScr{};
#endif
    }
    void reset() {
        vd = 0;
        von = false;
        steps = 0;
        pt.clear();
    }  // перед новым файлом
};
