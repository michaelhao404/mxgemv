// Shared helpers for run_tests (host + device parts).
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

inline bool read_file(const std::string& path, std::vector<uint8_t>* out) {
    std::ifstream f(path, std::ios::binary); if (!f) return false;
    out->assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()); return true;
}
template <class T> inline std::vector<T> as(const std::vector<uint8_t>& b) {
    std::vector<T> v(b.size() / sizeof(T)); if (!b.empty()) memcpy(v.data(), b.data(), v.size() * sizeof(T)); return v;
}
inline std::string slurp(const std::string& p) { std::ifstream f(p); return std::string(std::istreambuf_iterator<char>(f), {}); }
inline long jint(const std::string& s, const char* key) {
    size_t p = s.find(std::string("\"") + key + "\""); if (p == std::string::npos) return -1;
    return atol(s.c_str() + s.find(':', p) + 1);
}
inline std::string jstr(const std::string& s, const char* key) {
    size_t p = s.find(std::string("\"") + key + "\""); if (p == std::string::npos) return "";
    size_t a = s.find('"', s.find(':', p)) + 1; return s.substr(a, s.find('"', a) - a);
}
inline bool same_bits(double a, double b) { return (std::isnan(a) && std::isnan(b)) || memcmp(&a, &b, 8) == 0; }

