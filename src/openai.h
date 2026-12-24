// [tachyscribe] То, что отличает API OpenAI (/v1/audio/transcriptions) от API whisper.cpp: вид verbose_json, ошибки, список
// моделей и проверка ключа. Приём файла и счёт — общие (http.cpp). Подключается только из http.cpp.
#pragma once

namespace oa {
inline bool path(const std::string & p) {
    return p.rfind("/v1/", 0) == 0;
}
// {"error": {...}} — так ошибку разбирают библиотеки OpenAI
inline std::string error(const char * why, const char * type = "invalid_request_error") {
    return std::string("{\"error\":{\"message\":\"") + why + "\",\"type\":\"" + type + "\",\"param\":null,\"code\":null}}";
}
// ключ нужен счёту и спискам; /health и файлы страницы открыты
inline bool closed(const std::string & p) {
    return p == "/inference" || p == "/load" || p == "/languages" || path(p);
}
// сравнение за одно и то же время при любом числе совпавших букв
inline bool allowed(const std::string & header, const std::string & key) {
    const std::string want = "Bearer " + key;
    unsigned d = header.size() != want.size();
    for (size_t i = 0; i < want.size(); ++i) d |= (unsigned char)want[i] ^ (unsigned char)(i < header.size() ? header[i] : 0);
    return !d;
}
// verbose_json как у OpenAI: отрезки, а слова — отдельным списком и только по просьбе (timestamp_granularities[]=word)
inline void verbose(const Heard & h, const std::vector<Cue> & c, const std::string & text, const char * full, double temp, bool segments,
                    bool words, httplib::Response & res) {
    Text o;
    auto js = [&](const std::string & s) {
        for (size_t i = 0, e; i <= s.size(); i = e + 1) {
            e = std::min(s.size(), s.find('\n', i));
            o.str(s.substr(i, e - i));
            if (e < s.size()) o.s += "\\n";
        }
    };
    o.s = std::string("{\"task\":\"transcribe\",\"language\":\"") + full + "\",\"duration\":";
    real(o.s, h.sec);
    o.s += ",\"text\":\"";
    js(text);
    o.s += '"';
    if (segments) {
        o.s += ",\"segments\":[";
        for (size_t k = 0; k < c.size(); ++k) {
            o.s += k ? ",{\"id\":" : "{\"id\":";
            o.num((int)k, 1);
            o.s += ",\"seek\":0,\"start\":";
            o.sec(c[k].a);
            o.s += ",\"end\":";
            o.sec(c[k].b);
            o.s += ",\"text\":\"";
            js(say(h.w, c[k]));
            o.s += "\",\"tokens\":[],\"temperature\":";
            real(o.s, temp);
            o.s += ",\"avg_logprob\":0.0,\"compression_ratio\":1.0,\"no_speech_prob\":0.0}";
        }
        o.s += ']';
    }
    if (words) {
        o.s += ",\"words\":[";
        for (size_t i = 0; i < h.w.size(); ++i) {
            o.s += i ? ",{\"word\":\"" : "{\"word\":\"";
            o.str(h.w[i].t);
            o.s += "\",\"start\":";
            o.sec(h.w[i].a);
            o.s += ",\"end\":";
            o.sec(h.w[i].b);
            o.s += '}';
        }
        o.s += ']';
    }
    o.s += '}';
    res.set_content(o.s, "application/json");
}
// id — группы пула (их можно послать в поле model) и whisper-1, которое шлют клиенты по умолчанию
inline std::string models(const std::vector<std::pair<std::string, std::vector<std::string>>> & groups) {
    std::string o = "{\"object\":\"list\",\"data\":[{\"id\":\"whisper-1\",\"object\":\"model\",\"created\":0,\"owned_by\":\"tachyscribe\"}";
    for (auto & g : groups) o += ",{\"id\":\"" + g.first + "\",\"object\":\"model\",\"created\":0,\"owned_by\":\"tachyscribe\"}";
    return o + "]}";
}
}
