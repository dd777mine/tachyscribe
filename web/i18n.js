// [tachyscribe] Язык страницы: английский по умолчанию, русский — переключателем в шапке (запоминается в браузере).
// В разметке английский текст, русский — в data-ru / data-ru-title / data-ru-placeholder; в коде — tr('english', 'русский').
'use strict';
const UI_KEY = 'tachyscribe.ui';
const UI_RU = (new URLSearchParams(location.search).get('ui') || localStorage.getItem(UI_KEY)) === 'ru';
const tr = (en, ru) => (UI_RU ? ru : en);
if (UI_RU) {
  document.documentElement.lang = 'ru';
  document.title = 'Tachyscribe — расшифровка';
  for (const e of document.querySelectorAll('[data-ru]')) e.textContent = e.dataset.ru;
  for (const e of document.querySelectorAll('[data-ru-title]')) e.title = e.dataset.ruTitle;
  for (const e of document.querySelectorAll('[data-ru-placeholder]')) e.placeholder = e.dataset.ruPlaceholder;
  for (const e of document.querySelectorAll('[data-ru-label]')) e.setAttribute('aria-label', e.dataset.ruLabel);
}
{
  const s = document.getElementById('ui');
  s.value = UI_RU ? 'ru' : 'en';
  s.addEventListener('change', () => {
    localStorage.setItem(UI_KEY, s.value);
    const u = new URL(location.href); u.searchParams.delete('ui'); location.replace(u);
  });
}
