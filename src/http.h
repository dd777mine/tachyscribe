// [tachyscribe] HTTP как у whisper.cpp server: тот же адрес, те же поля и ответы. Разбор и вид ответа — http.cpp (без CUDA), счёт —
// Server::hear.
#pragma once
#include "words.h"
#include <atomic>
#include <functional>

// lang — код языка ответа, p — вероятности языков; ms — весь запрос на сервере, run — только счёт: без разбора файла и ожидания очереди
struct Heard {
    std::string foreign;
    std::vector<Word> w;
    double sec = 0;
    std::string lang = "ru";
    std::vector<std::pair<std::string, float>> p;
    double ms = 0, run = 0;
};
// присланный файл: до 32 МБ — в памяти, больше — во временном файле, который исчезает вместе с запросом
struct Sound {
    // path — UTF-8; пусто — всё в d
    static constexpr size_t RAM = (size_t)32 << 20;
    std::string d, path;
    FILE * f = nullptr;
    bool bad = false;
    Sound() = default;
    Sound(const Sound &) = delete;
    Sound & operator=(const Sound &) = delete;
    ~Sound();
    bool add(const char * p, size_t n);
    bool end();  // false — не записать на диск
};
struct Http {
    // old — команда, которая поднимает прежний whisper-server на порту OLD: для языков и режимов, которых у нашей модели нет
    std::string host = "0.0.0.0";
    int port = 0;
    std::string old;
    // ключ доступа (Authorization: Bearer …), пусто — без него; предел размера присланного в байтах, 0 — без предела
    std::string key;
    size_t max_upload = 0;
    // папка страницы и её порт на 127.0.0.1; страница — только файлы, к счёту она ходит по HTTP сама
    std::string web;
    int web_port = 0;
    std::string web_host = "127.0.0.1";  // где слушает страница; на сервере — 0.0.0.0
    // lang — код языка из langs или пусто (определить); fwd — язык не из пула можно отдать прежнему серверу: тогда Heard::foreign не пуст и
    // счёта нет
    // grp — номер группы (модели пула) из groups, если клиент выбрал группу: язык определяется только внутри неё; иначе -1
    std::function<Heard(const Sound & file, const std::string & lang, int off_ms, int dur_ms, bool fwd, int grp)> hear;
    std::vector<std::string> langs;  // языки пула моделей; остальные — прежнему серверу
    std::vector<std::pair<std::string, std::vector<std::string>>> groups;  // по моделям пула: имя (en-ru-uk) и языки
    // auto разбирает смешанные файлы (каскад: моделей больше одной и есть tinylid)
    bool mixed = false;
    std::atomic<bool> ready{false};
    bool start();  // занять порт и слушать в фоне; false — порт занят
};
struct BadAudio : Err {
    using Err::Err;
};  // звук не разобрать: ответ 400, остальные ошибки — 500
