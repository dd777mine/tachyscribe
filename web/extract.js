// [tachyscribe] Звук из файла прямо в браузере, потоком и без файла в памяти:
// разбор контейнера (mkv/webm, mp4/mov/m4a, wav) → WebCodecs AudioDecoder → фильтр 7.5 кГц → 16 кГц моно s16 WAV.
// Такой WAV движок читает без ffmpeg. Нет поддержки (другой контейнер, кодек, браузер) — null: уходит исходник.
// Длинная запись делится на части по времени, каждую ведёт свой Web Worker (разбор, декодер, фильтр); на стыках — прогрев 0.5 с.
// Та же функция TinyExtract работает и на странице, и внутри воркера (воркер собирается из её текста, отдельный файл не нужен).
function TinyExtract() {
  'use strict';
  const OUT = 16000, CHUNK_SEC = 30, HIGH = 256, LOW = 64, WARM = 0.5;          // готовое — в Blob по 30 с; очередь декодера; прогрев на стыке частей

  // ---------- чтение файла окнами по 8 МБ: по возрастанию дёшево, пропуски не читаются ----------
  class Reader {
    constructor(f) { this.f = f; this.size = f.size; this.wo = 0; this.w = new Uint8Array(0); }          // f — File/Blob или {url, size}: чтение по адресу кусками (HTTP Range)
    async read(a, b) { return this.f.url ? (await fetch(this.f.url, { headers: { Range: `bytes=${a}-${b - 1}` } })).arrayBuffer() : this.f.slice(a, b).arrayBuffer(); }
    async bytes(off, len) {          // результат живёт до следующего вызова
      if (off >= this.wo && off + len <= this.wo + this.w.length) return this.w.subarray(off - this.wo, off - this.wo + len);
      const n = Math.min(Math.max(len, 8 << 20), this.size - off);
      this.w = new Uint8Array(await this.read(off, off + n)); this.wo = off;
      if (this.w.length < len) throw new Error('truncated file');
      return this.w.subarray(0, len);
    }
    async copy(off, len) { return (await this.bytes(off, len)).slice(); }
  }
  const u16 = (a, p) => (a[p] << 8) | a[p + 1], u32 = (a, p) => ((a[p] << 24) >>> 0) + ((a[p + 1] << 16) | (a[p + 2] << 8) | a[p + 3]);
  const u64 = (a, p) => u32(a, p) * 4294967296 + u32(a, p + 4), str = (a, p, n) => String.fromCharCode(...a.subarray(p, p + n));
  const le16 = (a, p) => a[p] | (a[p + 1] << 8), le32 = (a, p) => (a[p] | (a[p + 1] << 8) | (a[p + 2] << 16)) + a[p + 3] * 16777216;
  const aacCodec = (d) => { let o = d[0] >> 3; if (o === 31) o = 32 + (((d[0] & 7) << 3) | (d[1] >> 5)); return 'mp4a.40.' + o; };

  // ---------- Matroska / WebM ----------
  function vintSync(a, p, keep) {          // EBML-число: {v, n, unk}
    const b = a[p]; let n = 1, m = 0x80; while (n <= 8 && !(b & m)) { ++n; m >>= 1; }
    if (n > 8) throw new Error('mkv: bad number');
    let v = keep ? b : b & (m - 1), unk = (b & (m - 1)) === m - 1;
    for (let i = 1; i < n; ++i) { v = v * 256 + a[p + i]; if (a[p + i] !== 255) unk = false; }
    return { v, n, unk: !keep && unk };
  }
  function* ebml(a, p, end) { while (p < end) { const id = vintSync(a, p, true), sz = vintSync(a, p + id.n, false), d = p + id.n + sz.n; yield { id: id.v, d, e: Math.min(end, d + sz.v) }; p = d + sz.v; } }
  const fnum = (a, d, e) => { let v = 0; for (let i = d; i < e; ++i) v = v * 256 + a[i]; return v; };
  const ffloat = (a, d, e) => { const v = new DataView(a.buffer, a.byteOffset + d, e - d); return e - d === 4 ? v.getFloat32(0) : v.getFloat64(0); };

  async function mkv(r) {
    const ENTER = new Set([0x18538067, 0x1549A966, 0x1F43B675, 0xA0]);          // Segment, Info, Cluster, BlockGroup — заходим внутрь
    let pos = 0, scale = 1e6, dur = NaN, track = null, hasVideo = false;
    const head = async (pos) => {          // заголовок элемента в pos
      const a = await r.bytes(pos, Math.min(16, r.size - pos)); const id = vintSync(a, 0, true), sz = vintSync(a, id.n, false);
      return { id: id.v, d: pos + id.n + sz.n, size: sz.v, unk: sz.unk };
    };
    const tracks = (a) => {
      for (const t of ebml(a, 0, a.length)) if (t.id === 0xAE) {
        const x = {}; for (const f of ebml(a, t.d, t.e)) {
          if (f.id === 0xD7) x.num = fnum(a, f.d, f.e); else if (f.id === 0x83) x.type = fnum(a, f.d, f.e);
          else if (f.id === 0x86) x.codec = str(a, f.d, f.e - f.d).replace(/\0+$/, ''); else if (f.id === 0x63A2) x.priv = a.slice(f.d, f.e); else if (f.id === 0x56AA) x.delay = fnum(a, f.d, f.e);
          else if (f.id === 0xE1) for (const g of ebml(a, f.d, f.e)) { if (g.id === 0xB5) x.rate = ffloat(a, g.d, g.e); else if (g.id === 0x9F) x.ch = fnum(a, g.d, g.e); }
        }
        if (x.type === 1) hasVideo = true;
        if (x.type === 2 && !track) track = x;
      }
    };
    // до первого кластера: Info и Tracks
    while (pos < r.size) {
      const h = await head(pos);
      if (h.id === 0x1F43B675) break;
      if (ENTER.has(h.id)) { pos = h.d; continue; }
      if (h.unk) return null;
      if (h.id === 0x1654AE6B) tracks(await r.copy(h.d, h.size));
      else if (h.id === 0x2AD7B1 || h.id === 0x4489) { const a = await r.bytes(h.d, h.size); if (h.id === 0x2AD7B1) scale = fnum(a, 0, h.size); else dur = ffloat(a, 0, h.size); }
      pos = h.d + h.size;
    }
    if (!track) return null;
    const C = { A_AAC: () => aacCodec(track.priv), A_OPUS: () => 'opus', A_VORBIS: () => 'vorbis', A_FLAC: () => 'flac', 'A_MPEG/L3': () => 'mp3' }[track.codec];
    if (!C || (track.codec === 'A_AAC' && !track.priv)) return null;
    const cfg = { codec: C(), sampleRate: Math.round(track.rate || 48000), numberOfChannels: track.ch || 2 };
    if (track.priv && track.codec !== 'A_MPEG/L3') cfg.description = track.priv;
    const first = pos, dsec = dur * scale / 1e9;
    const NEXT = new Set([0x1F43B675, 0x1C53BB6B, 0x1254C367, 0x1941A469, 0x1043A770, 0xEC]);          // что может идти за кластером: кластер, Cues, Tags, вложения, главы, Void
    const findCluster = async (off) => {          // ближайший настоящий кластер от off: метка 1F 43 B6 75, внутри (после CRC-32/Void) Timecode, за ним — следующий элемент
      for (; off < r.size - 64; off += (1 << 20) - 64) {
        const a = await r.bytes(off, Math.min(1 << 20, r.size - off));
        for (let i = 0; i + 64 < a.length; ++i) if (a[i] === 0x1F && a[i + 1] === 0x43 && a[i + 2] === 0xB6 && a[i + 3] === 0x75) {
          try {
            const sz = vintSync(a, i + 4, false); let q = i + 4 + sz.n;
            while (a[q] === 0xBF || a[q] === 0xEC) { const z = vintSync(a, q + 1, false); q += 1 + z.n + z.v; }          // CRC-32 (так пишут ffmpeg и OBS), Void
            if (a[q] !== 0xE7) continue;
            const ts = vintSync(a, q + 1, false); if (ts.v < 1 || ts.v > 8) continue;
            const at = off + i, end = at + 4 + sz.n + sz.v;
            if (!sz.unk && end + 4 <= r.size) { const nx = await r.bytes(end, 4), id = u32(nx, 0); if (!NEXT.has(id) && nx[0] !== 0xEC) continue; }
            return { at, tc: fnum(a, q + 1 + ts.n, q + 1 + ts.n + ts.v) };
          } catch { continue; }
        }
      }
      return null;
    };
    const seek = async (t) => {          // кластер не позже t: оценка по доле файла, при промахе отступаем вдвое дальше
      if (!(dsec > 0) || t <= 0) return first;
      for (let back = 2 << 20; ; back *= 2) {
        const est = Math.floor(first + (r.size - first) * t / dsec) - back;
        if (est <= first) return first;
        const c = await findCluster(est);
        if (c && c.tc * scale / 1e9 <= t) return c.at;
      }
    };
    async function* packets(from = -Infinity, until = Infinity) {          // from, until — секунды
      let pos = await seek(from), cluster = null;          // до первого Timecode блоки не берём
      while (pos < r.size) {
        const h = await head(pos);
        if (ENTER.has(h.id)) { pos = h.d; continue; }
        if (h.unk) return;
        if (h.id === 0xE7) cluster = fnum(await r.bytes(h.d, h.size), 0, h.size);
        else if (h.id === 0xA3 || h.id === 0xA1) {          // SimpleBlock / Block
          const a = await r.bytes(h.d, Math.min(h.size, 16)), tn = vintSync(a, 0, false);
          if (tn.v === track.num && cluster !== null) {
            const rel = (a[tn.n] << 24 >> 16) | a[tn.n + 1], ts = ((cluster + rel) * scale - (track.delay || 0)) / 1000;          // мкс, без задержки кодека
            if (ts / 1e6 >= until) return;
            if (ts / 1e6 >= from) { const b = await r.copy(h.d, h.size); for (const fr of unlace(b, tn.n + 3, (b[tn.n + 2] >> 1) & 3)) yield { data: fr, ts, at: h.d }; }
          }
        }
        pos = h.d + h.size;
      }
    }
    return { cfg, hasVideo, duration: dsec, packets };
  }
  function unlace(b, p, lace) {
    if (!lace) return [b.subarray(p)];
    const n = b[p++] + 1, sz = [];
    if (lace === 1) for (let i = 0; i < n - 1; ++i) { let s = 0, x; do { x = b[p++]; s += x; } while (x === 255); sz.push(s); }
    else if (lace === 3) { let v = vintSync(b, p, false); p += v.n; sz.push(v.v); for (let i = 1; i < n - 1; ++i) { v = vintSync(b, p, false); p += v.n; sz.push(sz[i - 1] + v.v - (2 ** (7 * v.n - 1) - 1)); } }
    else { const s = (b.length - p) / n; for (let i = 0; i < n - 1; ++i) sz.push(s); }
    sz.push(b.length - p - sz.reduce((x, y) => x + y, 0));
    const out = []; for (const s of sz) { out.push(b.subarray(p, p + s)); p += s; } return out;
  }

  // ---------- MP4 / MOV / M4A: таблицы moov или фрагменты moof ----------
  function* boxes(a, p, end) { while (p + 8 <= end) { let s = u32(a, p), h = 8; if (s === 1) { s = u64(a, p + 8); h = 16; } else if (s === 0) s = end - p; if (s < h) return; yield { t: str(a, p + 4, 4), d: p + h, e: Math.min(end, p + s) }; p += s; } }
  const kid = (a, b, t) => { for (const x of boxes(a, b.d, b.e)) if (x.t === t) return x; return null; };
  const path = (a, b, ...ts) => { for (const t of ts) { b = b && kid(a, b, t); } return b; };

  function sampleEntry(a, e) {          // аудио-запись stsd: {codec, rate, ch, description}
    const ver = u16(a, e.d + 8), ch = u16(a, e.d + 16), rate = u32(a, e.d + 24) >>> 16, kids = e.d + 28 + (ver === 1 ? 16 : ver === 2 ? 36 : 0);
    const box = { d: kids, e: e.e };
    if (e.t === 'Opus') {
      const o = kid(a, box, 'dOps'); if (!o) return null; const q = o.d, n = a[q + 1];
      const h = new Uint8Array(19 + (a[q + 10] ? 2 + n : 0)); h.set([79, 112, 117, 115, 72, 101, 97, 100, 1, n]);
      const dv = new DataView(h.buffer); dv.setUint16(10, u16(a, q + 2), true); dv.setUint32(12, u32(a, q + 4), true); dv.setInt16(16, (a[q + 8] << 24 >> 16) | a[q + 9], true); h[18] = a[q + 10];
      if (a[q + 10]) h.set(a.subarray(q + 11, q + 13 + n), 19);
      return { codec: 'opus', rate: 48000, ch: n, description: h };
    }
    if (e.t === 'fLaC') { const f = kid(a, box, 'dfLa'); if (!f) return null; const d = new Uint8Array(4 + f.e - f.d - 4); d.set([102, 76, 97, 67]); d.set(a.subarray(f.d + 4, f.e), 4); return { codec: 'flac', rate, ch, description: d }; }
    if (e.t !== 'mp4a') return null;
    const es = kid(a, box, 'esds') || path(a, box, 'wave', 'esds'); if (!es) return null;
    let p = es.d + 4, oti = 0, dsi = null;
    const desc = () => { const tag = a[p++]; let len = 0, x; do { x = a[p++]; len = (len << 7) | (x & 127); } while (x & 128); return { tag, len }; };
    for (let g = 0; g < 8 && p < es.e; ++g) {
      const t = desc();
      if (t.tag === 3) { const f = a[p + 2]; p += 3; if (f & 128) p += 2; if (f & 64) p += 1 + a[p]; if (f & 32) p += 2; }
      else if (t.tag === 4) { oti = a[p]; p += 13; }
      else if (t.tag === 5) { dsi = a.slice(p, p + t.len); break; }
      else p += t.len;
    }
    if (oti === 0x40 && dsi) return { codec: aacCodec(dsi), rate, ch, description: dsi };
    if (oti === 0x69 || oti === 0x6B) return { codec: 'mp3', rate, ch };
    return null;
  }

  async function mp4(r) {
    let off = 0, moov = null; const moofs = [];
    while (off + 8 <= r.size) {          // верхний уровень: читаются только заголовки
      const a = await r.bytes(off, Math.min(16, r.size - off)); let s = u32(a, 0); const t = str(a, 4, 4);
      if (s === 1) s = u64(a, 8); else if (s === 0) s = r.size - off;
      if (s < 8) break;
      if (t === 'moov') moov = await r.copy(off, s); else if (t === 'moof') moofs.push(off);
      off += s;
    }
    if (!moov) return null;
    let tr = null, hasVideo = false;
    for (const t of boxes(moov, 8, moov.length)) if (t.t === 'trak') {
      const h = path(moov, t, 'mdia', 'hdlr'), kind = h && str(moov, h.d + 8, 4);
      if (kind === 'vide') hasVideo = true;
      if (kind === 'soun' && !tr) tr = t;
    }
    if (!tr) return null;
    const a = moov, tk = path(a, tr, 'tkhd'), md = path(a, tr, 'mdia', 'mdhd'), st = path(a, tr, 'mdia', 'minf', 'stbl');
    const id = u32(a, tk.d + (a[tk.d] ? 20 : 12)), v1 = a[md.d] === 1, scale = u32(a, md.d + (v1 ? 20 : 12)), dur = v1 ? u64(a, md.d + 24) : u32(a, md.d + 16);
    // edts/elst: пустая правка — задержка дорожки, media_time — сколько срезать с начала (разгон AAC), как делает ffmpeg
    let t0 = 0, delay = 0; const el = path(a, tr, 'edts', 'elst'), mh = kid(a, { d: 8, e: a.length }, 'mvhd'), mscale = mh ? u32(a, mh.d + (a[mh.d] === 1 ? 20 : 12)) : scale;
    if (el) { const v = a[el.d] === 1, n = u32(a, el.d + 4); for (let i = 0, q = el.d + 8; i < n; ++i, q += v ? 20 : 12) { const sdur = v ? u64(a, q) : u32(a, q), mt = v ? u64(a, q + 8) : u32(a, q + 4) | 0; if (mt === -1 || (v && u32(a, q + 8) === 0xFFFFFFFF)) delay += sdur / mscale; else { t0 = mt; break; } } }
    const tsOf = (d) => ((d - t0) / scale + delay) * 1e6;
    const sd = path(a, st, 'stsd'); let se = null; for (const e of boxes(a, sd.d + 8, sd.e)) { se = sampleEntry(a, e); break; }
    if (!se) return null;
    const cfg = { codec: se.codec, sampleRate: se.rate || scale, numberOfChannels: se.ch || 2 }; if (se.description) cfg.description = se.description;

    // таблицы moov (обычный файл); в разбитом на фрагменты они пустые
    const stsz = kid(a, st, 'stsz'), stco = kid(a, st, 'stco'), co64 = kid(a, st, 'co64'), stsc = kid(a, st, 'stsc'), stts = kid(a, st, 'stts');
    const count = stsz ? u32(a, stsz.d + 8) : 0;
    let trex = null; const mvex = kid(a, { d: 8, e: a.length }, 'mvex');
    if (mvex) for (const x of boxes(a, mvex.d, mvex.e)) if (x.t === 'trex' && u32(a, x.d + 4) === id) trex = { dur: u32(a, x.d + 12), size: u32(a, x.d + 16) };

    async function* packets(from = -Infinity, until = Infinity) {          // from, until — секунды; до from данные не читаются
      if (count) {
        const fixed = u32(a, stsz.d + 4), nch = u32(a, (stco || co64).d + 4), nsc = u32(a, stsc.d + 4), nts = u32(a, stts.d + 4);
        let s = 0, sc = 0, ti = 0, tleft = nts ? u32(a, stts.d + 8) : 0, dts = 0;
        for (let c = 0; c < nch; ++c) {
          while (sc + 1 < nsc && u32(a, stsc.d + 8 + (sc + 1) * 12) <= c + 1) ++sc;
          let o = stco ? u32(a, stco.d + 8 + c * 4) : u64(a, co64.d + 8 + c * 8);
          for (let k = u32(a, stsc.d + 12 + sc * 12); k > 0 && s < count; --k, ++s) {
            const z = fixed || u32(a, stsz.d + 12 + s * 4), ts = tsOf(dts);
            if (ts / 1e6 >= until) return;
            if (ts / 1e6 >= from) yield { data: await r.copy(o, z), ts, at: o };
            o += z;
            while (tleft === 0 && ti + 1 < nts) tleft = u32(a, stts.d + 8 + ++ti * 8);
            dts += nts ? u32(a, stts.d + 12 + ti * 8) : 0; --tleft;
          }
        }
        return;
      }
      let dts = 0;
      for (const mo of moofs) {          // фрагменты: moof → traf → tfhd / tfdt / trun
        const hs = await r.bytes(mo, 8), m = await r.copy(mo, u32(hs, 0));
        for (const tf of boxes(m, 8, m.length)) if (tf.t === 'traf') {
          const th = kid(m, tf, 'tfhd'); if (!th || u32(m, th.d + 4) !== id) continue;
          const fl = u32(m, th.d) & 0xFFFFFF; let q = th.d + 8, base = mo, ddur = trex ? trex.dur : 0, dsize = trex ? trex.size : 0;
          if (fl & 1) { base = u64(m, q); q += 8; } if (fl & 2) q += 4; if (fl & 8) { ddur = u32(m, q); q += 4; } if (fl & 16) { dsize = u32(m, q); q += 4; }
          const dt = kid(m, tf, 'tfdt'); if (dt) dts = m[dt.d] === 1 ? u64(m, dt.d + 4) : u32(m, dt.d + 4);
          for (const tn of boxes(m, tf.d, tf.e)) if (tn.t === 'trun') {
            const f = u32(m, tn.d) & 0xFFFFFF, n = u32(m, tn.d + 4); let p = tn.d + 8, o = base;
            if (f & 1) { o = base + (u32(m, p) | 0); p += 4; } if (f & 4) p += 4;
            for (let i = 0; i < n; ++i) {
              let d = ddur, z = dsize;
              if (f & 0x100) { d = u32(m, p); p += 4; } if (f & 0x200) { z = u32(m, p); p += 4; } if (f & 0x400) p += 4; if (f & 0x800) p += 4;
              const ts = tsOf(dts); if (ts / 1e6 >= until) return;
              if (ts / 1e6 >= from) yield { data: await r.copy(o, z), ts, at: o };
              o += z; dts += d;
            }
          }
        }
      }
    }
    return { cfg, hasVideo, duration: dur / scale, packets };
  }

  // ---------- звук → 16 кГц моно: фильтр нижних частот (Баттерворт 4-го порядка, 7.5 кГц, два звена IIR) и отсчёты с шагом sr/16000 ----------
  const lowpass = (f0, Q, sr) => { const w = 2 * Math.PI * f0 / sr, c = Math.cos(w), al = Math.sin(w) / (2 * Q), a0 = 1 + al; return [(1 - c) / 2 / a0, (1 - c) / a0, (1 - c) / 2 / a0, -2 * c / a0, (1 - al) / a0]; };
  class Sink {          // выход j — отсчёт 16 кГц номер j от начала записи; хранятся только j из [j0, j1)
    constructor(sr, j0 = 0, j1 = Infinity) {
      this.sr = sr; this.step = sr / OUT; this.j0 = j0; this.j1 = j1; this.inTotal = null; this.out = 0; this.count = 0; this.prev = 0; this.parts = [];
      this.buf = new Int16Array(OUT * CHUNK_SEC); this.k = 0;
      this.bq = sr > OUT ? [...lowpass(7500, 0.5412, sr), ...lowpass(7500, 1.3066, sr)] : null; this.z = [0, 0, 0, 0];          // без наложения частот
    }
    flush() { if (this.k) { this.parts.push(new Blob([this.buf.slice(0, this.k)])); this.k = 0; } }          // готовое — в Blob (браузер может держать его на диске)
    store(v) { if (this.out >= this.j0) { this.buf[this.k++] = v >= 1 ? 32767 : v <= -1 ? -32768 : Math.round(v * 32767); ++this.count; if (this.k === this.buf.length) this.flush(); } ++this.out; }
    full() { return this.out >= this.j1; }
    feed(m, us) {          // раскрытый кусок со временем начала в мкс: место — по времени, как у плеера; до нуля — разгон кодека, разрыв — тишина, наложение — срез
      let want = Math.round(us * this.sr / 1e6);
      if (want < 0) { if (-want >= m.length) return; m = m.subarray(-want); want = 0; }
      if (this.inTotal === null) { this.inTotal = this.j0 === 0 ? 0 : want; this.out = Math.ceil(this.inTotal / this.step); }
      const d = want - this.inTotal, tol = this.sr * 0.002;          // допуск 2 мс: метки mkv округлены до 1 мс
      if (d > tol) this.push(new Float32Array(d));
      else if (d < -tol) { if (-d >= m.length) return; m = m.subarray(-d); }
      this.push(m);
    }
    push(x) {          // x меняется на месте
      if (this.bq) {
        const [b0, b1, b2, a1, a2, c0, c1, c2, d1, d2] = this.bq; let [z1, z2, w1, w2] = this.z;
        for (let i = 0; i < x.length; ++i) { const v = x[i], y = b0 * v + z1; z1 = b1 * v - a1 * y + z2; z2 = b2 * v - a2 * y; const u = c0 * y + w1; w1 = c1 * y - d1 * u + w2; w2 = c2 * y - d2 * u; x[i] = u; }
        this.z = [z1, z2, w1, w2];
      }
      const base = this.inTotal, end = base + x.length - 1, step = this.step;
      while (this.out < this.j1) {          // точка j·step, линейно между соседними отсчётами (при целом шаге — ровно отсчёт)
        const p = this.out * step, i = Math.floor(p), f = p - i;
        if (i > end || (f && i + 1 > end)) break;
        const a = i < base ? this.prev : x[i - base];
        this.store(f ? a + (x[i + 1 - base] - a) * f : a);
      }
      this.inTotal += x.length; if (x.length) this.prev = x[x.length - 1];
    }
    finish(last) { for (const t = last ? Math.round((this.inTotal || 0) / this.step) : this.j1; this.out < t;) this.store(this.prev); this.flush(); }
    wav() { return wavBlob(this.count, this.parts); }
  }
  function wavBlob(count, parts) {
      const h = new DataView(new ArrayBuffer(44)), w = (o, s) => [...s].forEach((c, i) => h.setUint8(o + i, c.charCodeAt(0))), n = count * 2;
      w(0, 'RIFF'); h.setUint32(4, 36 + n, true); w(8, 'WAVE'); w(12, 'fmt '); h.setUint32(16, 16, true); h.setUint16(20, 1, true); h.setUint16(22, 1, true);
      h.setUint32(24, OUT, true); h.setUint32(28, OUT * 2, true); h.setUint16(32, 2, true); h.setUint16(34, 16, true); w(36, 'data'); h.setUint32(40, n, true);
      return new Blob([h, ...parts], { type: 'audio/wav' });
  }

  // ---------- WAV: уже 16 кГц моно s16 — шлём как есть, иначе перегоняем потоком ----------
  async function wav(r, progress, stop) {
    const a = await r.copy(0, Math.min(r.size, 1 << 16)); let p = 12, fmt = null, data = null;
    while (p + 8 <= a.length) { const id = str(a, p, 4), s = le32(a, p + 4); if (id === 'fmt ') fmt = p + 8; if (id === 'data') { data = { d: p + 8, e: Math.min(r.size, p + 8 + s) }; break; } p += 8 + s + (s & 1); }
    if (fmt == null || !data) return null;
    let tag = le16(a, fmt); const ch = le16(a, fmt + 2), sr = le32(a, fmt + 4), al = le16(a, fmt + 12), bits = le16(a, fmt + 14);
    if (tag === 0xFFFE) tag = le16(a, fmt + 24);
    if (tag === 1 && ch === 1 && sr === OUT && bits === 16) return null;
    if (!((tag === 1 && [8, 16, 24, 32].includes(bits)) || (tag === 3 && [32, 64].includes(bits)))) return null;
    const sink = new Sink(sr), bs = bits / 8, step = al * Math.floor((4 << 20) / al);
    for (let o = data.d; o + al <= data.e; o += step) {
      if (stop()) throw new Error('Cancelled.');
      const b = await r.bytes(o, Math.min(step, data.e - o) - (Math.min(step, data.e - o) % al)), dv = new DataView(b.buffer, b.byteOffset, b.length), n = b.length / al, m = new Float32Array(n);
      for (let i = 0; i < n; ++i) {
        let s = 0; for (let c = 0; c < ch; ++c) {
          const q = i * al + c * bs;
          s += tag === 3 ? (bits === 32 ? dv.getFloat32(q, true) : dv.getFloat64(q, true)) : bits === 16 ? dv.getInt16(q, true) / 32768 : bits === 8 ? (b[q] - 128) / 128 : bits === 24 ? ((b[q] | (b[q + 1] << 8) | (b[q + 2] << 16)) << 8 >> 8) / 8388608 : dv.getInt32(q, true) / 2147483648;
        }
        m[i] = s / ch;
      }
      if (sink.inTotal === null) sink.inTotal = 0;
      sink.push(m); progress((o - data.d) / (data.e - data.d));
    }
    sink.finish(true); return sink.wav();
  }

  // ---------- одна часть записи [t0, t1) секунд: разбор → декодер → фильтр; на странице или в воркере ----------
  const open = async (r) => { const h = await r.copy(0, Math.min(r.size, 12)); if (h.length < 12) return null; return u32(h, 0) === 0x1A45DFA3 ? mkv(r) : str(h, 4, 4) === 'ftyp' || ['moov', 'mdat', 'free', 'wide'].includes(str(h, 4, 4)) ? mp4(r) : null; };
  async function segment(file, t0, t1, last, progress, stop) {
    const src = await open(new Reader(file)); if (!src) throw new Error('unknown container');
    const j0 = t0 > 0 ? Math.round(t0 * OUT) : 0, j1 = last ? Infinity : Math.round(t1 * OUT), span = (isFinite(t1) ? t1 : src.duration) - t0;
    let sink = null, err = null;
    const dec = new AudioDecoder({
      output: (d) => {
        try {
          if (!sink) sink = new Sink(d.sampleRate, j0, j1);
          const n = d.numberOfFrames, ch = d.numberOfChannels, m = new Float32Array(n);
          if (ch === 1) d.copyTo(m, { planeIndex: 0, format: 'f32-planar' });
          else { const t = new Float32Array(n); for (let c = 0; c < ch; ++c) { d.copyTo(t, { planeIndex: c, format: 'f32-planar' }); for (let i = 0; i < n; ++i) m[i] += t[i]; } for (let i = 0; i < n; ++i) m[i] /= ch; }
          sink.feed(m, d.timestamp);
        } catch (e) { err = e; } finally { d.close(); }
      },
      error: (e) => { err = e; },
    });
    dec.configure(src.cfg);
    let prev = null, step = 0, gap0 = 0;          // step — шаг меток, признан после двух одинаковых промежутков подряд
    try {
      for await (const p of src.packets(t0 > 0 ? t0 - WARM : -Infinity, last ? Infinity : t1 + 0.2)) {
        if (stop()) throw new Error('Cancelled.');
        if (err || (sink && sink.full())) break;
        if (prev !== null && p.ts !== prev) {          // скачок меток (выпавшие или лишние кадры): декодер считает время сам от первого пакета, поэтому сбрасываем его — дальше место по новой метке
          const d = p.ts - prev;
          if (step && (d > step * 1.5 + 1000 || d < step * 0.5 - 1000)) await dec.flush();
          else if (Math.abs(d - gap0) <= 1000) step = d;
          gap0 = d;
        }
        prev = p.ts;
        dec.decode(new EncodedAudioChunk({ type: 'key', timestamp: Math.round(p.ts), data: p.data }));
        if (dec.decodeQueueSize > HIGH) while (dec.decodeQueueSize > LOW && !err && dec.state === 'configured') await new Promise((ok) => dec.addEventListener('dequeue', ok, { once: true }));          // пачками, а не по пакету
        progress(span > 0 ? Math.min(1, Math.max(0, (p.ts / 1e6 - t0) / span)) : p.at / file.size);
      }
      if (!err) await dec.flush().catch((e) => { err = e; });
    } finally { if (dec.state !== 'closed') dec.close(); }
    if (err) throw err;
    if (!sink) throw new Error('no audio');
    sink.finish(last); progress(1);
    return { blob: new Blob(sink.parts), count: sink.count };
  }

  // воркер: та же функция, собранная из текста; ведёт одну часть
  if (typeof document === 'undefined' && typeof postMessage === 'function') {
    self.onmessage = async (e) => {
      const { file, t0, t1, last } = e.data; let at = 0;
      try { postMessage({ done: await segment(file, t0, t1, last, (x) => { const n = Date.now(); if (n - at > 200) { at = n; postMessage({ progress: x }); } }, () => false) }); }
      catch (x) { postMessage({ error: String((x && x.message) || x) }); }
    };
    return null;
  }
  let url = null, noWorkers = false;
  function runSeg(file, t0, t1, last, progress, stop) {
    let w = null;
    if (!noWorkers) try { url = url || URL.createObjectURL(new Blob([`(${TinyExtract.toString()})()`], { type: 'text/javascript' })); w = new Worker(url); } catch { noWorkers = true; }
    if (!w) return segment(file, t0, t1, last, progress, stop);
    return new Promise((ok, fail) => {
      let alive = false; const end = () => { clearInterval(iv); w.terminate(); };
      const iv = setInterval(() => { if (stop()) { end(); fail(new Error('Cancelled.')); } }, 200);
      w.onmessage = (e) => { alive = true; const m = e.data; if (m.progress != null) return progress(m.progress); end(); m.error ? fail(new Error(m.error)) : ok(m.done); };
      w.onerror = (e) => { e.preventDefault(); end(); if (alive) return fail(new Error('worker: ' + (e.message || 'failure'))); noWorkers = true; segment(file, t0, t1, last, progress, stop).then(ok, fail); };          // воркеры недоступны (например, страница с диска) — считаем на странице
      w.postMessage({ file, t0, t1, last });
    });
  }

  // ---------- главный вход ----------
  // file → Blob WAV 16 кГц моно или null (обрабатывать в браузере нельзя/невыгодно). progress(0..1), stop() — отмена.
  async function run(file, report = () => {}, stop = () => false) {
    let at = 0; const progress = (x) => { const n = Date.now(); if (n - at > 150 || x >= 1) { at = n; report(x); } };          // не чаще ~7 раз в секунду
    const r = new Reader(file), h = await r.copy(0, Math.min(file.size, 12));
    if (h.length < 12) return null;
    if (str(h, 0, 4) === 'RIFF' && str(h, 8, 4) === 'WAVE') return wav(r, progress, stop);
    if (typeof AudioDecoder === 'undefined') return null;
    const src = await open(r);
    if (!src) return null;
    if (!src.hasVideo && isFinite(src.duration) && src.duration * OUT * 2 >= file.size * 0.8) return null;          // сжатый звук без видео и так меньше WAV
    if (!(await AudioDecoder.isConfigSupported(src.cfg).catch(() => ({}))).supported) { console.warn('[tachyscribe] the browser cannot decode', src.cfg.codec); return null; }
    const dur = src.duration, N = isFinite(dur) && dur > 120 ? Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 4) >> 1, Math.floor(dur / 60))) : 1;
    const T = (k) => (k >= N ? Infinity : k ? dur * k / N : 0), got = new Array(N).fill(0);
    try {
      const parts = await Promise.all([...Array(N)].map((_, k) => runSeg(file, T(k), T(k + 1), k === N - 1, (x) => { got[k] = x; progress(got.reduce((a, b) => a + b) / N); }, stop)));
      return wavBlob(parts.reduce((a, p) => a + p.count, 0), parts.map((p) => p.blob));
    } catch (e) {
      if (stop()) throw new Error('Cancelled.');
      console.warn('[tachyscribe] could not extract audio in the browser, uploading the original:', e); return null;
    }
  }
  return { run, _parts: { Reader, mkv, mp4, Sink, segment } };          // _parts — для замеров и проверок
}
const Extract = TinyExtract();
