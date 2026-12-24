// [tachyscribe] Веб-клиент: файл → (сжатие в браузере) → POST /inference → плеер с текстом, поиск, выгрузка.
// Без библиотек и сборки. Движок — любой сервер с API whisper.cpp (verbose_json со словами); X-Processing-Ms — по желанию.
'use strict';
const $ = (id) => document.getElementById(id);
// страницу отдал сам движок (engine.js): API — на том же хосте; иначе (файл с диска) — локальный 8081
const KEY = 'tachyscribe.engine', DEF = window.TACHYSCRIBE_ENGINE_PORT && location.protocol.startsWith('http')
  ? `${location.protocol}//${location.hostname}:${window.TACHYSCRIBE_ENGINE_PORT}` : 'http://127.0.0.1:8081';

let engine = DEF, xhr = null, cancelled = false;
let file = null, raw = '', data = null, words = [], now = -1, hits = [], hit = -1, media = null;

// ключ доступа (сервер с --api-key): хранится только в этом браузере
const AKEY = 'tachyscribe.key';
let apiKey = localStorage.getItem(AKEY) || '';
const auth = () => (apiKey ? { Authorization: 'Bearer ' + apiKey } : {});
$('apiKey').value = apiKey;
$('apiKey').addEventListener('change', (e) => { apiKey = e.target.value.trim(); localStorage.setItem(AKEY, apiKey); langsFrom = null; health(); });

// ---------- адрес движка ----------
function setEngine(u) { engine = (u || DEF).trim().replace(/\/+$/, ''); $('engineUrl').value = engine; localStorage.setItem(KEY, engine); health(); }
{
  const p = new URLSearchParams(location.search).get('engine');
  engine = (p || localStorage.getItem(KEY) || DEF).replace(/\/+$/, '');
  $('engineUrl').value = engine;
  $('engineUrl').addEventListener('change', (e) => setEngine(e.target.value));
}

async function health() {
  const b = $('engine'), ac = new AbortController(), t = setTimeout(() => ac.abort(), 3000);
  try {
    const r = await fetch(engine + '/health', { signal: ac.signal, cache: 'no-store' });
    const who = r.headers.get('X-Engine');          // видно, только если движок открыл заголовок (Expose-Headers) или страница с того же адреса
    if (r.ok) { b.className = 'badge ok'; b.textContent = tr('engine ready', 'движок готов') + (who ? ` (${who})` : ''); if (langsFrom !== engine) langs(); return true; }
    b.className = 'badge'; b.textContent = r.status === 503 ? tr('the engine is loading the model…', 'движок загружает модель…') : tr(`the engine answered ${r.status}`, `движок ответил ${r.status}`); return r.status === 503;
  } catch {
    b.className = 'badge down'; b.textContent = tr('the engine is not reachable', 'движок недоступен'); return false;
  } finally { clearTimeout(t); }
}
// ---------- языки ----------
// код, имя в API whisper (оно же по-английски), по-русски. Список своих языков даёт движок (GET /languages); старый движок его не знает — тогда ru/uk/en
const LANGS = [['ru', 'russian', 'русский'], ['uk', 'ukrainian', 'украинский'], ['en', 'english', 'английский'], ['de', 'german', 'немецкий'],
  ['pl', 'polish', 'польский'], ['cs', 'czech', 'чешский'], ['sk', 'slovak', 'словацкий'], ['fr', 'french', 'французский'],
  ['sr', 'serbian', 'сербский'], ['hr', 'croatian', 'хорватский'], ['bs', 'bosnian', 'боснийский'], ['sl', 'slovenian', 'словенский'],
  ['mk', 'macedonian', 'македонский'], ['bg', 'bulgarian', 'болгарский'], ['be', 'belarusian', 'белорусский'], ['kk', 'kazakh', 'казахский'],
  ['es', 'spanish', 'испанский'], ['it', 'italian', 'итальянский'], ['pt', 'portuguese', 'португальский'], ['nl', 'dutch', 'нидерландский']];
const title = (e) => e[0].toUpperCase() + e.slice(1);
const LANG = Object.fromEntries(LANGS.flatMap(([c, e, r]) => [[c, tr(title(e), r)], [e, tr(title(e), r)]]));          // код или имя API → название
const LKEY = 'tachyscribe.lang';
let langsFrom = null;          // с какого адреса движка уже взят список

// groups — модели движка (GET /languages → groups): одна строка на модель, язык внутри неё движок определит сам;
// движок без групп — по строке на язык, как раньше
function fillLangs(own, fallback, mixed, groups) {
  const sel = $('lang'), keep = localStorage.getItem(LKEY) || sel.value;
  sel.textContent = '';
  const opt = (box, c, t) => { const o = document.createElement('option'); o.value = c; o.textContent = t; box.append(o); };
  opt(sel, 'auto', mixed ? tr('auto (mixed files too)', 'авто (и смешанные файлы)') : tr('auto', 'авто'));
  const mine = document.createElement('optgroup'); mine.label = tr('Own models — fast', 'Свои модели — быстро');
  const rank = (c) => { const i = LANGS.findIndex((x) => x[0] === c); return i < 0 ? LANGS.length : i; };          // привычный порядок: ru, uk, en, de, …
  if (Array.isArray(groups) && groups.length) {
    const gs = groups.map((g) => ({ name: g.name, ls: [...(g.languages || [])].sort((a, b) => rank(a) - rank(b)) }))
      .filter((g) => g.ls.length).sort((a, b) => rank(a.ls[0]) - rank(b.ls[0]));
    for (const g of gs) opt(mine, g.name, g.ls.map((c) => LANG[c] || c).join(', '));
  } else {
    for (const l of [...own].sort((a, b) => rank(a.code) - rank(b.code))) opt(mine, l.code, LANG[l.code] || l.name || l.code);
  }
  sel.append(mine);
  if (fallback) {          // остальное движок отдаёт прежнему whisper-server — медленнее
    const old = document.createElement('optgroup'); old.label = tr('Via whisper-server — slower', 'Через whisper-server — медленнее');
    for (const [c] of LANGS) if (!own.some((l) => l.code === c)) opt(old, c, LANG[c]);
    sel.append(old);
  }
  sel.value = [...sel.options].some((o) => o.value === keep) ? keep : 'auto';
}

async function langs() {
  const from = engine;
  try {
    const r = await fetch(from + '/languages', { cache: 'no-store', headers: auth() });
    if (from !== engine) return;
    if (r.status === 401) { $('engine').className = 'badge down'; $('engine').textContent = tr('API key required (see Settings)', 'нужен ключ доступа («Настройки»)'); return; }
    if (r.ok) { const d = await r.json(); if (Array.isArray(d.languages) && d.languages.length) fillLangs(d.languages, !!d.fallback, !!d.mixed, d.groups); }
    else fillLangs([{ code: 'ru' }, { code: 'uk' }, { code: 'en' }], false, false);          // старый движок без /languages
    langsFrom = from;
  } catch { /* движок недоступен — спросим снова, когда оживёт */ }
}
$('lang').addEventListener('change', (e) => localStorage.setItem(LKEY, e.target.value));

health(); setInterval(health, 15000);

// ---------- выбор файла ----------
const drop = $('drop');
['dragenter', 'dragover'].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', (ev) => { const f = ev.dataTransfer.files[0]; if (f) run(f); });
window.addEventListener('dragover', (ev) => ev.preventDefault());          // мимо зоны браузер не открывает файл вместо страницы
window.addEventListener('drop', (ev) => { ev.preventDefault(); const f = ev.dataTransfer?.files[0]; if (f) run(f); });
$('file').addEventListener('change', (e) => { const f = e.target.files[0]; e.target.value = ''; if (f) run(f); });
$('cancel').addEventListener('click', () => { cancelled = true; if (xhr) xhr.abort(); });

function showError(msg) { const e = $('error'); e.textContent = msg; e.hidden = !msg; }
function stage(text, frac) { $('busy').hidden = false; $('stage').textContent = text; const b = $('bar'); if (frac == null) b.removeAttribute('value'); else b.value = frac; }
const mb = (n) => (n / 1024 ** 2).toFixed(n < 10 * 1024 ** 2 ? 1 : 0) + tr(' MB', ' МБ');
const isVideo = (f) => f.type.startsWith('video/') || /\.(mkv|mp4|mov|webm|avi|m4v|flv|ts)$/i.test(f.name);

async function run(f) {
  if (xhr) return;
  showError(''); cancelled = false; file = f;
  try {
    let body = f, note = tr('original file', 'исходный файл');
    if ($('shrink').checked) {          // звук достаётся в браузере потоком (extract.js); нельзя или невыгодно — уходит исходник
      const t0 = performance.now();
      stage(tr('Extracting audio in the browser…', 'Достаю звук в браузере…'), 0);
      const s = await Extract.run(f, (x) => stage(tr('Extracting audio in the browser: ', 'Достаю звук в браузере: ') + Math.round(x * 100) + '%', x), () => cancelled);
      if (s) { body = s; const took = ((performance.now() - t0) / 1000).toFixed(1); note = tr(`audio extracted in the browser in ${took} s`, `звук из браузера за ${took} с`); }
    }
    if (cancelled) throw new Error(tr('Cancelled.', 'Отменено.'));
    const r = await send(body, f.name, note);
    raw = r.text; data = JSON.parse(raw);
    show(f, data, r, body.size, note);
  } catch (e) {
    showError(cancelled ? tr('Cancelled.', 'Отменено.') : e.message || String(e));
  } finally { xhr = null; $('busy').hidden = true; }
}

// ---------- отправка ----------
function send(body, name, note) {
  return new Promise((ok, fail) => {
    const fd = new FormData();
    fd.append('file', body, body === file ? name : name.replace(/\.[^.]*$/, '') + '.wav');
    fd.append('response_format', 'verbose_json');
    fd.append('language', $('lang').value);
    const t0 = performance.now();
    xhr = new XMLHttpRequest();
    xhr.open('POST', engine + '/inference');
    for (const [k, v] of Object.entries(auth())) xhr.setRequestHeader(k, v);
    xhr.upload.onprogress = (e) => { if (e.lengthComputable) stage(tr(`Uploading (${note}): ${mb(e.loaded)} of ${mb(e.total)}`, `Отправка (${note}): ${mb(e.loaded)} из ${mb(e.total)}`), e.loaded / e.total); };
    xhr.upload.onload = () => stage(tr('Transcribing…', 'Распознаю…'), null);
    xhr.onload = () => {
      const total = performance.now() - t0, ms = /^x-processing-ms:/im.test(xhr.getAllResponseHeaders()) ? parseFloat(xhr.getResponseHeader('X-Processing-Ms')) : NaN;          // закрытый заголовок браузер не отдаёт и ругается в консоли
      if (xhr.status === 200) return ok({ text: xhr.responseText, ms, total });
      if (xhr.status === 401) return fail(new Error(tr('The server requires an API key: enter it in Settings.', 'Сервер требует ключ доступа: впишите его в «Настройках».')));
      let why = xhr.responseText; try { why = JSON.parse(why).error || why; } catch {}
      fail(new Error(tr(`The engine returned error ${xhr.status}: ${why}`, `Движок вернул ошибку ${xhr.status}: ${why}`) + (xhr.status === 400 ? tr('\nThe file format may be unsupported.', '\nВозможно, формат файла не поддерживается.') : '')));
    };
    xhr.onerror = () => { health(); fail(new Error(tr(`No answer from the engine at ${engine}.\nCheck that the server is running and the address in Settings.`, `Движок не отвечает по адресу ${engine}.\nПроверьте, что сервер запущен, и адрес в «Настройках».`))); };
    xhr.onabort = () => fail(new Error(tr('Cancelled.', 'Отменено.')));
    stage(tr(`Uploading (${note})…`, `Отправка (${note})…`), 0);
    xhr.send(fd);
  });
}

// ---------- результат ----------
const clock = (t, sep = ',', full = true) => {
  const ms = Math.max(0, Math.round(t * 1000)), h = Math.floor(ms / 3600000), m = Math.floor(ms / 60000) % 60, s = Math.floor(ms / 1000) % 60;
  const p = (v, k = 2) => String(v).padStart(k, '0');
  return full ? `${p(h)}:${p(m)}:${p(s)}${sep}${p(ms % 1000, 3)}` : (h ? `${h}:${p(m)}:${p(s)}` : `${m}:${p(s)}`);
};

function show(f, d, r, sent, note) {
  // плеер из локального файла: ничего второй раз не отправляется
  if (media) { media.pause(); URL.revokeObjectURL(media.src); media.remove(); }
  const box = $('mediaBox'); box.textContent = '';
  media = document.createElement(isVideo(f) ? 'video' : 'audio'); media.controls = true; media.preload = 'metadata'; media.src = URL.createObjectURL(f);
  media.onerror = () => { const n = document.createElement('p'); n.className = 'note'; n.textContent = tr('This browser cannot play the format; the text and downloads are still available.', 'Браузер не умеет воспроизводить этот формат — текст и выгрузка доступны.'); box.append(n); };
  box.append(media);
  ['timeupdate', 'seeked', 'play'].forEach((e) => media.addEventListener(e, tick));
  ['play', 'pause', 'ended', 'durationchange', 'loadedmetadata', 'timeupdate', 'seeked'].forEach((e) => media.addEventListener(e, mini));
  mini(); pin();

  const facts = $('facts'); facts.textContent = '';
  const add = (k, v) => { if (facts.childNodes.length) facts.append(' · '); facts.append(k + ' '); const b = document.createElement('b'); b.textContent = v; facts.append(b); };
  add(tr('Duration', 'Длительность'), clock(d.duration || 0, '', false));
  const other = [...new Set((d.segments || []).map((s) => s.language).filter((l) => l && l !== d.language))];          // смешанный файл: куски, пересчитанные моделью другого языка
  add(other.length ? tr('languages', 'языки') : tr('language', 'язык'), [d.language, ...other].map((l) => LANG[l] || l || '?').join(', '));
  if (isFinite(r.ms)) add(tr('compute', 'счёт'), (r.ms / 1000).toFixed(2) + tr(' s', ' с'));
  else add(tr('total with upload', 'всего с отправкой'), (r.total / 1000).toFixed(2) + tr(' s', ' с'));          // X-Processing-Ms закрыт для чужого адреса — честно показываем полное время
  add(tr('uploaded', 'отправлено'), `${mb(sent)} (${note})`);

  // текст: фраза — абзац, слово — span с временем
  $('q').value = ''; search();          // снять отметки поиска со старых слов до их замены
  const art = $('text'); art.textContent = ''; words = []; now = -1;
  for (const s of d.segments || []) {
    const p = document.createElement('p'), ts = document.createElement('span');
    ts.className = 'ts'; ts.textContent = clock(s.start || 0, '', false); ts.onclick = () => seek(s.start || 0, true); p.append(ts);
    if (s.language && s.language !== d.language) { const lg = document.createElement('span'); lg.className = 'lg'; lg.textContent = LANG[s.language] || s.language; p.append(lg); }
    const ws = s.words && s.words.length ? s.words : [{ word: s.text, start: s.start, end: s.end }];
    for (const w of ws) {
      const e = document.createElement('span'); e.className = 'w'; e.textContent = w.word.trim(); e.dataset.i = words.length;
      words.push({ t: e.textContent, a: +w.start || 0, b: +w.end || 0, el: e });
      p.append(e, ' ');
    }
    art.append(p);
  }
  $('result').hidden = false;
}

$('text').addEventListener('click', (e) => { const i = e.target.dataset?.i; if (i != null) seek(words[i].a, true); });
function seek(t, play) { if (!media) return; media.currentTime = t; if (play) media.play().catch(() => {}); }

// подсветка текущего слова: последнее начавшееся, гаснет через секунду после конца
function at(t) { let lo = 0, hi = words.length - 1, k = -1; while (lo <= hi) { const m = (lo + hi) >> 1; if (words[m].a <= t) { k = m; lo = m + 1; } else hi = m - 1; } return k >= 0 && t <= words[k].b + 1 ? k : -1; }
let loop = false;
function tick() {          // один цикл кадров на всё время игры; timeupdate и seeked только обновляют
  if (!loop && !media.paused) { loop = true; requestAnimationFrame(frame); }
  mark();
}
function frame() { mark(); if (media && !media.paused) requestAnimationFrame(frame); else loop = false; }
function mark() {
  const k = at(media.currentTime);
  if (k !== now) {
    if (now >= 0) words[now].el.classList.remove('now');
    now = k;
    if (k >= 0) {
      const e = words[k].el; e.classList.add('now');
      if ($('follow').checked && !media.paused) { const r = e.getBoundingClientRect(); if (r.top < $('tools').getBoundingClientRect().bottom + 10 || r.bottom > innerHeight - 20) e.scrollIntoView({ block: 'center', behavior: 'smooth' }); }
    }
  }
}

// ---------- мини-плеер: виден в липкой панели, только когда настоящий плеер ушёл вверх за экран ----------
let dragging = false;
function mini() {
  if (!media) return;
  const d = isFinite(media.duration) ? media.duration : 0, t = media.currentTime || 0;
  $('mPlay').textContent = media.paused ? '▶' : '❚❚';
  $('mTime').textContent = `${clock(t, '', false)} / ${clock(d, '', false)}`;
  if (!dragging) $('mSeek').value = d ? Math.round(t / d * 1000) : 0;
}
$('mPlay').onclick = () => { if (!media) return; if (media.paused) media.play().catch(() => {}); else media.pause(); };
$('mBack').onclick = () => { if (media) media.currentTime = Math.max(0, media.currentTime - 5); };
$('mFwd').onclick = () => { if (media) media.currentTime = Math.min(media.duration || 0, media.currentTime + 5); };
$('mSeek').addEventListener('input', () => { dragging = true; if (media && isFinite(media.duration)) $('mTime').textContent = `${clock($('mSeek').value / 1000 * media.duration, '', false)} / ${clock(media.duration, '', false)}`; });
$('mSeek').addEventListener('change', () => { dragging = false; if (media && isFinite(media.duration)) media.currentTime = $('mSeek').value / 1000 * media.duration; });
function pin() { $('mini').hidden = !media || $('result').hidden || $('mediaBox').getBoundingClientRect().bottom > 0; }
addEventListener('scroll', pin, { passive: true }); addEventListener('resize', pin);

// ---------- поиск: подстрока по всему тексту, совпадение может захватить несколько слов ----------
let qTimer = 0;
$('q').addEventListener('input', () => { clearTimeout(qTimer); qTimer = setTimeout(search, 150); });
$('q').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); jump(e.shiftKey || e.key === 'ArrowUp' ? -1 : 1); }
  if (e.key === 'Escape') { e.target.value = ''; search(); }
});
$('next').onclick = () => jump(1); $('prev').onclick = () => jump(-1);

function search() {
  for (const [a, b] of hits) for (let i = a; i <= b; ++i) words[i].el.classList.remove('hit', 'cur');
  hits = []; hit = -1;
  const q = $('q').value.trim().toLowerCase().replace(/\s+/g, ' ');
  if (q) {
    const starts = []; let full = '';
    for (const w of words) { starts.push(full.length); full += w.t.toLowerCase() + ' '; }
    const idx = (c) => { let lo = 0, hi = starts.length - 1; while (lo < hi) { const m = (lo + hi + 1) >> 1; if (starts[m] <= c) lo = m; else hi = m - 1; } return lo; };
    for (let c = full.indexOf(q); c >= 0; c = full.indexOf(q, c + 1)) {
      const a = idx(c), b = idx(c + q.length - 1);
      if (!hits.length || hits[hits.length - 1][1] < a) hits.push([a, b]);
    }
    for (const [a, b] of hits) for (let i = a; i <= b; ++i) words[i].el.classList.add('hit');
  }
  $('hits').textContent = q ? (hits.length ? `0 / ${hits.length}` : tr('none', 'нет')) : '';
}

function jump(dir) {
  if (!hits.length) return;
  if (hit >= 0) for (let i = hits[hit][0]; i <= hits[hit][1]; ++i) words[i].el.classList.remove('cur');
  hit = (hit + dir + hits.length) % hits.length;
  const [a, b] = hits[hit];
  for (let i = a; i <= b; ++i) words[i].el.classList.add('cur');
  words[a].el.scrollIntoView({ block: 'center', behavior: 'smooth' });
  seek(words[a].a, false);
  $('hits').textContent = `${hit + 1} / ${hits.length}`;
}

// ---------- выгрузка: отрезки те же, что у движка (фраза до 30 с) ----------
document.querySelectorAll('.export button').forEach((b) => b.addEventListener('click', () => save(b.dataset.fmt)));
function save(fmt) {
  if (!data) return;
  const seg = data.segments || [], line = (s) => s.text.trim();
  const cue = (sep) => seg.map((s, i) => `${sep === ',' ? i + 1 + '\n' : ''}${clock(s.start, sep)} --> ${clock(s.end, sep)}\n${line(s)}\n`).join('\n');
  const out = { txt: () => seg.map(line).join('\n') + '\n', srt: () => cue(','), vtt: () => 'WEBVTT\n\n' + cue('.'), json: () => raw }[fmt]();
  const type = { txt: 'text/plain', srt: 'application/x-subrip', vtt: 'text/vtt', json: 'application/json' }[fmt];
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([out], { type: type + ';charset=utf-8' }));
  a.download = file.name.replace(/\.[^.]*$/, '') + '.' + fmt;
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}
