// Minimal strict JSON parser (RFC 8259 subset: objects, arrays, strings with escapes, numbers, true/false/null) for the
// shared files tests/tolerance.json, tests/d2_expect.json and tests/golden/**/manifest.json. Throws std::runtime_error on
// malformed input, so a format change on the producer side fails loudly instead of being missed by a text search.
#pragma once
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace mxb { namespace json {

struct Value {
    enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
    bool b = false; double num = 0; std::string str;
    std::vector<Value> arr; std::map<std::string, Value> obj;
    bool has(const std::string& k) const { return type == Obj && obj.count(k); }
    const Value& at(const std::string& k) const {
        auto it = obj.find(k); if (type != Obj || it == obj.end()) throw std::runtime_error("json: missing key '" + k + "'"); return it->second; }
    double number() const { if (type != Num) throw std::runtime_error("json: number expected"); return num; }
    const std::string& string() const { if (type != Str) throw std::runtime_error("json: string expected"); return str; }
    bool boolean() const { if (type != Bool) throw std::runtime_error("json: bool expected"); return b; }
};

class Parser {
    const std::string& s; size_t p = 0;
    [[noreturn]] void fail(const char* m) const { throw std::runtime_error(std::string("json parse error at byte ") + std::to_string(p) + ": " + m); }
    void ws() { while (p < s.size() && (s[p] == ' ' || s[p] == '\n' || s[p] == '\t' || s[p] == '\r')) ++p; }
    bool lit(const char* t) { size_t n = std::char_traits<char>::length(t); if (s.compare(p, n, t) == 0) { p += n; return true; } return false; }
    std::string str_() {
        if (s[p] != '"') fail("string expected");
        ++p; std::string o;
        while (p < s.size() && s[p] != '"') {
            char c = s[p++];
            if (c != '\\') { o += c; continue; }
            if (p >= s.size()) fail("bad escape");
            char e = s[p++];
            switch (e) { case '"': o += '"'; break; case '\\': o += '\\'; break; case '/': o += '/'; break; case 'b': o += '\b'; break;
                case 'f': o += '\f'; break; case 'n': o += '\n'; break; case 'r': o += '\r'; break; case 't': o += '\t'; break;
                case 'u': { if (p + 4 > s.size()) fail("bad \\u"); o += (char)strtol(s.substr(p, 4).c_str(), nullptr, 16); p += 4; break; }
                default: fail("bad escape"); }
        }
        if (p >= s.size()) fail("unterminated string");
        ++p; return o;
    }
public:
    explicit Parser(const std::string& text) : s(text) {}
    Value value() {
        ws(); if (p >= s.size()) fail("unexpected end");
        Value v;
        if (s[p] == '{') {
            v.type = Value::Obj; ++p; ws();
            if (s[p] == '}') { ++p; return v; }
            for (;;) { ws(); std::string k = str_(); ws(); if (s[p++] != ':') fail("':' expected"); v.obj[k] = value(); ws();
                if (s[p] == ',') { ++p; continue; } if (s[p] == '}') { ++p; break; } fail("',' or '}' expected"); }
        } else if (s[p] == '[') {
            v.type = Value::Arr; ++p; ws();
            if (s[p] == ']') { ++p; return v; }
            for (;;) { v.arr.push_back(value()); ws(); if (s[p] == ',') { ++p; continue; } if (s[p] == ']') { ++p; break; } fail("',' or ']' expected"); }
        } else if (s[p] == '"') { v.type = Value::Str; v.str = str_(); }
        else if (lit("true")) { v.type = Value::Bool; v.b = true; }
        else if (lit("false")) { v.type = Value::Bool; v.b = false; }
        else if (lit("null")) { v.type = Value::Null; }
        else { char* e = nullptr; v.num = strtod(s.c_str() + p, &e); if (e == s.c_str() + p) fail("value expected"); p = e - s.c_str(); v.type = Value::Num; }
        return v;
    }
    Value document() { Value v = value(); ws(); if (p != s.size()) fail("trailing characters"); return v; }
};

inline Value parse(const std::string& text) { return Parser(text).document(); }
inline Value load(const std::string& path) {
    std::ifstream f(path); if (!f) throw std::runtime_error("json: cannot open " + path);
    std::string t((std::istreambuf_iterator<char>(f)), {}); return parse(t);
}

}}  // namespace mxb::json
