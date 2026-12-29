// SPDX-License-Identifier: Apache-2.0
// Author: Dr. Hicham Badri
// Minimal zero-dependency RFC 8259 JSON parser and serializer for GemLite PTX.
#pragma once

#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <istream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace gemlite_ptx {

namespace detail {
template <class T> struct is_std_vector : std::false_type {};
template <class T, class A> struct is_std_vector<std::vector<T, A>> : std::true_type {};

template <class T> struct is_std_set : std::false_type {};
template <class T, class C, class A> struct is_std_set<std::set<T, C, A>> : std::true_type {};

template <class T> struct is_std_array : std::false_type {};
template <class T, size_t N> struct is_std_array<std::array<T, N>> : std::true_type {};
}  // namespace detail

class Json {
public:
    using Array = std::vector<Json>;
    using Object = std::map<std::string, Json>;
    using Storage = std::variant<std::nullptr_t, bool, int64_t, uint64_t, double, std::string, Array, Object>;

    static constexpr size_t kDefaultMaxParseBytes = 4u << 20;
    static constexpr int kDefaultMaxParseDepth = 64;

private:
    Storage data_;

    static bool is_object_init(std::initializer_list<Json> init) noexcept {
        if (init.size() == 0) return false;
        for (const auto& el : init) {
            if (!el.is_array() || el.as_array().size() != 2 || !el.as_array()[0].is_string())
                return false;
        }
        return true;
    }

    const Array& as_array() const {
        if (auto* p = std::get_if<Array>(&data_)) return *p;
        throw std::runtime_error("JSON value is not an array");
    }
    Array& as_array() {
        if (auto* p = std::get_if<Array>(&data_)) return *p;
        throw std::runtime_error("JSON value is not an array");
    }
    const Object& as_object() const {
        if (auto* p = std::get_if<Object>(&data_)) return *p;
        throw std::runtime_error("JSON value is not an object");
    }
    Object& as_object() {
        if (auto* p = std::get_if<Object>(&data_)) return *p;
        throw std::runtime_error("JSON value is not an object");
    }

public:
    Json() noexcept : data_(nullptr) {}
    Json(std::nullptr_t) noexcept : data_(nullptr) {}
    Json(bool v) noexcept : data_(v) {}
    Json(int v) noexcept : data_(v >= 0 ? Storage(uint64_t(v)) : Storage(int64_t(v))) {}
    Json(long v) noexcept : data_(v >= 0 ? Storage(uint64_t(v)) : Storage(int64_t(v))) {}
    Json(long long v) noexcept : data_(v >= 0 ? Storage(uint64_t(v)) : Storage(int64_t(v))) {}
    Json(unsigned v) noexcept : data_(uint64_t(v)) {}
    Json(unsigned long v) noexcept : data_(uint64_t(v)) {}
    Json(unsigned long long v) noexcept : data_(uint64_t(v)) {}
    Json(float v) noexcept : data_(double(v)) {}
    Json(double v) noexcept : data_(v) {}
    Json(const char* s) : data_(s ? std::string(s) : std::string()) {}
    Json(std::string s) noexcept : data_(std::move(s)) {}
    Json(std::string_view s) : data_(std::string(s)) {}
    Json(Array a) noexcept : data_(std::move(a)) {}
    Json(Object o) noexcept : data_(std::move(o)) {}

    Json(std::initializer_list<Json> init) {
        if (is_object_init(init)) {
            Object obj;
            for (const auto& el : init) {
                const auto& pair = el.as_array();
                obj[pair[0].get_ref<const std::string&>()] = pair[1];
            }
            data_ = std::move(obj);
        } else {
            data_ = Array(init.begin(), init.end());
        }
    }

    static Json object() { return Json(Object{}); }
    static Json array(std::initializer_list<Json> init = {}) {
        return Json(Array(init.begin(), init.end()));
    }

    bool is_null() const noexcept { return std::holds_alternative<std::nullptr_t>(data_); }
    bool is_boolean() const noexcept { return std::holds_alternative<bool>(data_); }
    bool is_number_integer() const noexcept {
        return std::holds_alternative<int64_t>(data_) || std::holds_alternative<uint64_t>(data_);
    }
    bool is_number_unsigned() const noexcept {
        if (std::holds_alternative<uint64_t>(data_)) return true;
        if (auto* p = std::get_if<int64_t>(&data_)) return *p >= 0;
        return false;
    }
    bool is_number_float() const noexcept { return std::holds_alternative<double>(data_); }
    bool is_number() const noexcept { return is_number_integer() || is_number_float(); }
    bool is_string() const noexcept { return std::holds_alternative<std::string>(data_); }
    bool is_array() const noexcept { return std::holds_alternative<Array>(data_); }
    bool is_object() const noexcept { return std::holds_alternative<Object>(data_); }

    size_t size() const {
        if (auto* a = std::get_if<Array>(&data_)) return a->size();
        if (auto* o = std::get_if<Object>(&data_)) return o->size();
        if (is_null()) return 0;
        return 1;
    }
    bool empty() const { return size() == 0; }

    bool contains(const std::string& key) const noexcept {
        auto* o = std::get_if<Object>(&data_);
        return o && o->find(key) != o->end();
    }

    const Json& at(const std::string& key) const {
        const auto& o = as_object();
        auto it = o.find(key);
        if (it == o.end()) throw std::out_of_range("Missing JSON key: " + key);
        return it->second;
    }
    Json& at(const std::string& key) {
        auto& o = as_object();
        auto it = o.find(key);
        if (it == o.end()) throw std::out_of_range("Missing JSON key: " + key);
        return it->second;
    }
    const Json& at(size_t idx) const {
        const auto& a = as_array();
        if (idx >= a.size()) throw std::out_of_range("JSON array index out of range");
        return a[idx];
    }
    Json& at(size_t idx) {
        auto& a = as_array();
        if (idx >= a.size()) throw std::out_of_range("JSON array index out of range");
        return a[idx];
    }
    const Json& front() const {
        const auto& a = as_array();
        if (a.empty()) throw std::out_of_range("JSON array is empty");
        return a.front();
    }
    Json& front() {
        auto& a = as_array();
        if (a.empty()) throw std::out_of_range("JSON array is empty");
        return a.front();
    }
    const Json& back() const {
        const auto& a = as_array();
        if (a.empty()) throw std::out_of_range("JSON array is empty");
        return a.back();
    }
    Json& back() {
        auto& a = as_array();
        if (a.empty()) throw std::out_of_range("JSON array is empty");
        return a.back();
    }

    Json& operator[](const std::string& key) {
        if (is_null()) data_ = Object{};
        return as_object()[key];
    }
    Json& operator[](const char* key) { return (*this)[std::string(key)]; }
    const Json& operator[](size_t idx) const { return at(idx); }
    Json& operator[](size_t idx) { return at(idx); }

    void push_back(Json val) {
        if (is_null()) data_ = Array{};
        as_array().push_back(std::move(val));
    }

    void update(const Json& other) {
        if (is_null()) data_ = Object{};
        auto& dst = as_object();
        for (const auto& [k, v] : other.as_object()) dst[k] = v;
    }

    const Object& items() const { return as_object(); }
    Object& items() { return as_object(); }

    template <class T>
    T get() const {
        if constexpr (std::is_same_v<T, Json>) {
            return *this;
        } else if constexpr (std::is_same_v<T, bool>) {
            if (auto* p = std::get_if<bool>(&data_)) return *p;
            throw std::runtime_error("JSON value is not a boolean");
        } else if constexpr (std::is_same_v<T, std::string>) {
            if (auto* p = std::get_if<std::string>(&data_)) return *p;
            throw std::runtime_error("JSON value is not a string");
        } else if constexpr (std::is_integral_v<T>) {
            if (auto* p = std::get_if<uint64_t>(&data_)) {
                if constexpr (std::is_signed_v<T>) {
                    if (*p > uint64_t(std::numeric_limits<T>::max()))
                        throw std::runtime_error("JSON integer overflow");
                } else {
                    if (*p > std::numeric_limits<T>::max())
                        throw std::runtime_error("JSON unsigned integer overflow");
                }
                return static_cast<T>(*p);
            }
            if (auto* p = std::get_if<int64_t>(&data_)) {
                if constexpr (std::is_unsigned_v<T>) {
                    if (*p < 0 || uint64_t(*p) > std::numeric_limits<T>::max())
                        throw std::runtime_error("JSON unsigned integer overflow");
                } else {
                    if (*p < std::numeric_limits<T>::min() || *p > std::numeric_limits<T>::max())
                        throw std::runtime_error("JSON integer overflow");
                }
                return static_cast<T>(*p);
            }
            throw std::runtime_error("JSON value is not an integer");
        } else if constexpr (std::is_floating_point_v<T>) {
            if (auto* p = std::get_if<double>(&data_)) return static_cast<T>(*p);
            if (auto* p = std::get_if<int64_t>(&data_)) return static_cast<T>(*p);
            if (auto* p = std::get_if<uint64_t>(&data_)) return static_cast<T>(*p);
            throw std::runtime_error("JSON value is not a number");
        } else if constexpr (detail::is_std_vector<T>::value) {
            using Elem = typename T::value_type;
            const auto& a = as_array();
            T out;
            out.reserve(a.size());
            for (const auto& el : a) out.push_back(el.get<Elem>());
            return out;
        } else if constexpr (detail::is_std_set<T>::value) {
            using Elem = typename T::value_type;
            const auto& a = as_array();
            T out;
            for (const auto& el : a) out.insert(el.get<Elem>());
            return out;
        } else if constexpr (detail::is_std_array<T>::value) {
            using Elem = typename T::value_type;
            constexpr size_t N = std::tuple_size<T>::value;
            const auto& a = as_array();
            if (a.size() != N) throw std::runtime_error("JSON array length mismatch");
            T out{};
            for (size_t i = 0; i < N; ++i) out[i] = a[i].get<Elem>();
            return out;
        } else {
            static_assert(!std::is_same_v<T, T>, "Unsupported Json::get<T>() type");
        }
    }

    template <class Ref>
    Ref get_ref() const {
        if constexpr (std::is_same_v<Ref, const std::string&>) {
            if (auto* p = std::get_if<std::string>(&data_)) return *p;
            throw std::runtime_error("JSON value is not a string");
        } else {
            static_assert(!std::is_same_v<Ref, Ref>, "Unsupported Json::get_ref<Ref>() type");
        }
    }

    template <class T>
    auto value(const std::string& key, T default_val) const {
        const auto& o = as_object();
        auto it = o.find(key);
        if constexpr (std::is_same_v<std::decay_t<T>, const char*> || std::is_same_v<std::decay_t<T>, char*>) {
            return it == o.end() ? std::string(default_val) : it->second.get<std::string>();
        } else {
            return it == o.end() ? default_val : it->second.get<std::decay_t<T>>();
        }
    }

    operator bool() const { return get<bool>(); }
    operator int() const { return get<int>(); }
    operator unsigned() const { return get<unsigned>(); }
    operator int64_t() const { return get<int64_t>(); }
    operator uint64_t() const { return get<uint64_t>(); }
    operator std::string() const { return get<std::string>(); }

    // Unified random-access/bidirectional iterator over Array or Object (supports .key(), .value(), *, +, !=, ==).
    template <bool IsConst>
    class Iter {
    public:
        using Val = std::conditional_t<IsConst, const Json, Json>;
        using ArrIt = std::conditional_t<IsConst, Array::const_iterator, Array::iterator>;
        using ObjIt = std::conditional_t<IsConst, Object::const_iterator, Object::iterator>;
        using iterator_category = std::forward_iterator_tag;
        using value_type = Val;
        using difference_type = std::ptrdiff_t;
        using pointer = Val*;
        using reference = Val&;

        bool is_obj_ = false;
        ArrIt ait_{};
        ObjIt oit_{};

        Iter() = default;
        explicit Iter(ArrIt it) : is_obj_(false), ait_(it) {}
        explicit Iter(ObjIt it) : is_obj_(true), oit_(it) {}

        reference operator*() const { return is_obj_ ? oit_->second : *ait_; }
        pointer operator->() const { return &(**this); }
        const std::string& key() const {
            if (!is_obj_) throw std::runtime_error("JSON iterator is not an object iterator");
            return oit_->first;
        }
        reference value() const { return **this; }

        Iter& operator++() {
            if (is_obj_) ++oit_;
            else ++ait_;
            return *this;
        }
        Iter operator++(int) { auto tmp = *this; ++(*this); return tmp; }
        Iter operator+(std::ptrdiff_t n) const {
            if (is_obj_) throw std::runtime_error("Random access not supported on JSON object");
            return Iter(ait_ + n);
        }
        bool operator==(const Iter& o) const {
            if (is_obj_ != o.is_obj_) return false;
            return is_obj_ ? (oit_ == o.oit_) : (ait_ == o.ait_);
        }
        bool operator!=(const Iter& o) const { return !(*this == o); }
    };

    using iterator = Iter<false>;
    using const_iterator = Iter<true>;

    iterator begin() {
        if (auto* a = std::get_if<Array>(&data_)) return iterator(a->begin());
        if (auto* o = std::get_if<Object>(&data_)) return iterator(o->begin());
        throw std::runtime_error("JSON value is not iterable");
    }
    iterator end() {
        if (auto* a = std::get_if<Array>(&data_)) return iterator(a->end());
        if (auto* o = std::get_if<Object>(&data_)) return iterator(o->end());
        throw std::runtime_error("JSON value is not iterable");
    }
    const_iterator begin() const {
        if (auto* a = std::get_if<Array>(&data_)) return const_iterator(a->begin());
        if (auto* o = std::get_if<Object>(&data_)) return const_iterator(o->begin());
        throw std::runtime_error("JSON value is not iterable");
    }
    const_iterator end() const {
        if (auto* a = std::get_if<Array>(&data_)) return const_iterator(a->end());
        if (auto* o = std::get_if<Object>(&data_)) return const_iterator(o->end());
        throw std::runtime_error("JSON value is not iterable");
    }

    const_iterator find(const std::string& key) const {
        const auto& o = as_object();
        return const_iterator(o.find(key));
    }
    iterator find(const std::string& key) {
        auto& o = as_object();
        return iterator(o.find(key));
    }
    iterator insert(iterator pos, Json val) {
        if (pos.is_obj_) throw std::runtime_error("Positional insert requires JSON array");
        return iterator(as_array().insert(pos.ait_, std::move(val)));
    }

    // Exact value comparisons matching nlohmann::json numeric/string/bool semantics.
    static bool equal_impl(const Json& a, const Json& b) noexcept {
        if (a.data_.index() == b.data_.index()) return a.data_ == b.data_;
        if (a.is_number() && b.is_number()) {
            if (auto* au = std::get_if<uint64_t>(&a.data_)) {
                if (auto* bi = std::get_if<int64_t>(&b.data_)) return *bi >= 0 && *au == uint64_t(*bi);
                if (auto* bd = std::get_if<double>(&b.data_)) return double(*au) == *bd;
            } else if (auto* ai = std::get_if<int64_t>(&a.data_)) {
                if (auto* bu = std::get_if<uint64_t>(&b.data_)) return *ai >= 0 && uint64_t(*ai) == *bu;
                if (auto* bd = std::get_if<double>(&b.data_)) return double(*ai) == *bd;
            } else if (auto* ad = std::get_if<double>(&a.data_)) {
                if (auto* bu = std::get_if<uint64_t>(&b.data_)) return *ad == double(*bu);
                if (auto* bi = std::get_if<int64_t>(&b.data_)) return *ad == double(*bi);
            }
        }
        return false;
    }

    friend bool operator==(const Json& a, const Json& b) noexcept { return equal_impl(a, b); }
    friend bool operator!=(const Json& a, const Json& b) noexcept { return !equal_impl(a, b); }

    friend bool operator==(const Json& a, const char* s) noexcept {
        auto* p = std::get_if<std::string>(&a.data_);
        return p && s && *p == s;
    }
    friend bool operator!=(const Json& a, const char* s) noexcept { return !(a == s); }
    friend bool operator==(const char* s, const Json& a) noexcept { return a == s; }
    friend bool operator!=(const char* s, const Json& a) noexcept { return !(a == s); }

    friend bool operator==(const Json& a, const std::string& s) noexcept {
        auto* p = std::get_if<std::string>(&a.data_);
        return p && *p == s;
    }
    friend bool operator!=(const Json& a, const std::string& s) noexcept { return !(a == s); }
    friend bool operator==(const std::string& s, const Json& a) noexcept { return a == s; }
    friend bool operator!=(const std::string& s, const Json& a) noexcept { return !(a == s); }

    friend bool operator==(const Json& a, bool v) noexcept {
        auto* p = std::get_if<bool>(&a.data_);
        return p && *p == v;
    }
    friend bool operator!=(const Json& a, bool v) noexcept { return !(a == v); }
    friend bool operator==(bool v, const Json& a) noexcept { return a == v; }
    friend bool operator!=(bool v, const Json& a) noexcept { return !(a == v); }

    template <class Int, std::enable_if_t<std::is_integral_v<Int> && !std::is_same_v<Int, bool>, int> = 0>
    friend bool operator==(const Json& a, Int v) noexcept { return equal_impl(a, Json(v)); }
    template <class Int, std::enable_if_t<std::is_integral_v<Int> && !std::is_same_v<Int, bool>, int> = 0>
    friend bool operator!=(const Json& a, Int v) noexcept { return !equal_impl(a, Json(v)); }
    template <class Int, std::enable_if_t<std::is_integral_v<Int> && !std::is_same_v<Int, bool>, int> = 0>
    friend bool operator==(Int v, const Json& a) noexcept { return equal_impl(Json(v), a); }
    template <class Int, std::enable_if_t<std::is_integral_v<Int> && !std::is_same_v<Int, bool>, int> = 0>
    friend bool operator!=(Int v, const Json& a) noexcept { return !equal_impl(Json(v), a); }

    static int cmp_num(const Json& a, const Json& b) {
        if (auto* au = std::get_if<uint64_t>(&a.data_)) {
            if (auto* bu = std::get_if<uint64_t>(&b.data_)) return (*au < *bu) ? -1 : (*au > *bu ? 1 : 0);
            if (auto* bi = std::get_if<int64_t>(&b.data_)) return (*bi < 0) ? 1 : ((*au < uint64_t(*bi)) ? -1 : (*au > uint64_t(*bi) ? 1 : 0));
            if (auto* bd = std::get_if<double>(&b.data_)) return (double(*au) < *bd) ? -1 : (double(*au) > *bd ? 1 : 0);
        } else if (auto* ai = std::get_if<int64_t>(&a.data_)) {
            if (auto* bi = std::get_if<int64_t>(&b.data_)) return (*ai < *bi) ? -1 : (*ai > *bi ? 1 : 0);
            if (auto* bu = std::get_if<uint64_t>(&b.data_)) return (*ai < 0) ? -1 : ((uint64_t(*ai) < *bu) ? -1 : (uint64_t(*ai) > *bu ? 1 : 0));
            if (auto* bd = std::get_if<double>(&b.data_)) return (double(*ai) < *bd) ? -1 : (double(*ai) > *bd ? 1 : 0);
        } else if (auto* ad = std::get_if<double>(&a.data_)) {
            double bv = b.get<double>();
            return (*ad < bv) ? -1 : (*ad > bv ? 1 : 0);
        }
        throw std::runtime_error("JSON ordering comparison requires numbers");
    }

    friend bool operator<(const Json& a, const Json& b) { return cmp_num(a, b) < 0; }
    friend bool operator<=(const Json& a, const Json& b) { return cmp_num(a, b) <= 0; }
    friend bool operator>(const Json& a, const Json& b) { return cmp_num(a, b) > 0; }
    friend bool operator>=(const Json& a, const Json& b) { return cmp_num(a, b) >= 0; }

    template <class Int, std::enable_if_t<std::is_integral_v<Int> && !std::is_same_v<Int, bool>, int> = 0>
    friend bool operator<(const Json& a, Int v) { return cmp_num(a, Json(v)) < 0; }
    template <class Int, std::enable_if_t<std::is_integral_v<Int> && !std::is_same_v<Int, bool>, int> = 0>
    friend bool operator<=(const Json& a, Int v) { return cmp_num(a, Json(v)) <= 0; }
    template <class Int, std::enable_if_t<std::is_integral_v<Int> && !std::is_same_v<Int, bool>, int> = 0>
    friend bool operator>(const Json& a, Int v) { return cmp_num(a, Json(v)) > 0; }
    template <class Int, std::enable_if_t<std::is_integral_v<Int> && !std::is_same_v<Int, bool>, int> = 0>
    friend bool operator>=(const Json& a, Int v) { return cmp_num(a, Json(v)) >= 0; }
    template <class Int, std::enable_if_t<std::is_integral_v<Int> && !std::is_same_v<Int, bool>, int> = 0>
    friend bool operator<(Int v, const Json& a) { return cmp_num(Json(v), a) < 0; }
    template <class Int, std::enable_if_t<std::is_integral_v<Int> && !std::is_same_v<Int, bool>, int> = 0>
    friend bool operator<=(Int v, const Json& a) { return cmp_num(Json(v), a) <= 0; }
    template <class Int, std::enable_if_t<std::is_integral_v<Int> && !std::is_same_v<Int, bool>, int> = 0>
    friend bool operator>(Int v, const Json& a) { return cmp_num(Json(v), a) > 0; }
    template <class Int, std::enable_if_t<std::is_integral_v<Int> && !std::is_same_v<Int, bool>, int> = 0>
    friend bool operator>=(Int v, const Json& a) { return cmp_num(Json(v), a) >= 0; }

    // RFC 8259 serializer
    std::string dump() const {
        std::string out;
        dump_to(out);
        return out;
    }

private:
    static void dump_string(std::string& out, const std::string& s) {
        out.push_back('"');
        for (unsigned char c : s) {
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20) {
                        char hex[7];
                        std::snprintf(hex, sizeof(hex), "\\u%04x", unsigned(c));
                        out += hex;
                    } else {
                        out.push_back(char(c));
                    }
            }
        }
        out.push_back('"');
    }

    void dump_to(std::string& out) const {
        if (is_null()) {
            out += "null";
        } else if (auto* b = std::get_if<bool>(&data_)) {
            out += *b ? "true" : "false";
        } else if (auto* i = std::get_if<int64_t>(&data_)) {
            char buf[32];
            auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), *i);
            if (ec == std::errc()) out.append(buf, ptr);
        } else if (auto* u = std::get_if<uint64_t>(&data_)) {
            char buf[32];
            auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), *u);
            if (ec == std::errc()) out.append(buf, ptr);
        } else if (auto* d = std::get_if<double>(&data_)) {
            if (!std::isfinite(*d)) {
                out += "null";
            } else {
                char buf[64];
                auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), *d, std::chars_format::general, 17);
                if (ec == std::errc()) out.append(buf, ptr);
                else out += "null";
            }
        } else if (auto* s = std::get_if<std::string>(&data_)) {
            dump_string(out, *s);
        } else if (auto* a = std::get_if<Array>(&data_)) {
            out.push_back('[');
            for (size_t i = 0; i < a->size(); ++i) {
                if (i) out.push_back(',');
                (*a)[i].dump_to(out);
            }
            out.push_back(']');
        } else if (auto* o = std::get_if<Object>(&data_)) {
            out.push_back('{');
            bool first = true;
            for (const auto& [k, v] : *o) {
                if (!first) out.push_back(',');
                first = false;
                dump_string(out, k);
                out.push_back(':');
                v.dump_to(out);
            }
            out.push_back('}');
        }
    }

    // RFC 8259 recursive-descent parser with size + depth guards
    struct Parser {
        std::string_view sv;
        size_t pos = 0;
        int max_depth = kDefaultMaxParseDepth;

        void skip_ws() noexcept {
            while (pos < sv.size()) {
                char c = sv[pos];
                if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++pos;
                else break;
            }
        }
        char peek() const {
            if (pos >= sv.size()) throw std::runtime_error("Unexpected end of JSON input");
            return sv[pos];
        }
        void expect(char c) {
            if (pos >= sv.size() || sv[pos] != c)
                throw std::runtime_error(std::string("JSON parse error: expected '") + c + "'");
            ++pos;
        }
        static void append_utf8(std::string& out, uint32_t cp) {
            if (cp <= 0x7F) {
                out.push_back(char(cp));
            } else if (cp <= 0x7FF) {
                out.push_back(char(0xC0 | (cp >> 6)));
                out.push_back(char(0x80 | (cp & 0x3F)));
            } else if (cp <= 0xFFFF) {
                out.push_back(char(0xE0 | (cp >> 12)));
                out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
                out.push_back(char(0x80 | (cp & 0x3F)));
            } else if (cp <= 0x10FFFF) {
                out.push_back(char(0xF0 | (cp >> 18)));
                out.push_back(char(0x80 | ((cp >> 12) & 0x3F)));
                out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
                out.push_back(char(0x80 | (cp & 0x3F)));
            } else {
                throw std::runtime_error("Invalid Unicode code point in JSON");
            }
        }
        uint32_t parse_hex4() {
            if (pos + 4 > sv.size()) throw std::runtime_error("Truncated \\u escape in JSON");
            uint32_t v = 0;
            for (int i = 0; i < 4; ++i) {
                char c = sv[pos++];
                v <<= 4;
                if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
                else if (c >= 'a' && c <= 'f') v |= uint32_t(c - 'a' + 10);
                else if (c >= 'A' && c <= 'F') v |= uint32_t(c - 'A' + 10);
                else throw std::runtime_error("Invalid hex digit in \\u escape");
            }
            return v;
        }
        std::string parse_string() {
            expect('"');
            std::string out;
            size_t span = pos;
            while (pos < sv.size()) {
                unsigned char c = static_cast<unsigned char>(sv[pos]);
                if (c >= 0x20 && c < 0x80 && c != '"' && c != '\\') {
                    ++pos;
                    continue;
                }
                if (pos > span) out.append(sv.data() + span, pos - span);
                if (c == '"') {
                    ++pos;
                    return out;
                }
                if (c < 0x20) throw std::runtime_error("Unescaped control character in JSON string");
                if (c >= 0x80) {
                    // Validate RFC 3629 UTF-8 multi-byte sequence
                    size_t need = 0;
                    uint32_t cp = 0;
                    if ((c & 0xE0) == 0xC0) { need = 2; cp = c & 0x1F; }
                    else if ((c & 0xF0) == 0xE0) { need = 3; cp = c & 0x0F; }
                    else if ((c & 0xF8) == 0xF0) { need = 4; cp = c & 0x07; }
                    else throw std::runtime_error("Invalid UTF-8 lead byte in JSON string");
                    if (pos + need > sv.size())
                        throw std::runtime_error("Truncated UTF-8 sequence in JSON string");
                    for (size_t i = 1; i < need; ++i) {
                        unsigned char b = static_cast<unsigned char>(sv[pos + i]);
                        if ((b & 0xC0) != 0x80)
                            throw std::runtime_error("Invalid UTF-8 continuation byte in JSON string");
                        cp = (cp << 6) | (b & 0x3F);
                    }
                    if ((need == 2 && cp < 0x80) ||
                        (need == 3 && (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF))) ||
                        (need == 4 && (cp < 0x10000 || cp > 0x10FFFF)))
                        throw std::runtime_error("Invalid UTF-8 code point in JSON string");
                    out.append(sv.data() + pos, need);
                    pos += need;
                    span = pos;
                    continue;
                }
                // c == '\\'
                ++pos;
                if (pos >= sv.size()) throw std::runtime_error("Truncated escape in JSON string");
                char e = sv[pos++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            if (pos + 2 > sv.size() || sv[pos] != '\\' || sv[pos + 1] != 'u')
                                throw std::runtime_error("Missing low surrogate in JSON string");
                            pos += 2;
                            uint32_t lo = parse_hex4();
                            if (lo < 0xDC00 || lo > 0xDFFF)
                                throw std::runtime_error("Invalid low surrogate in JSON string");
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                            throw std::runtime_error("Unexpected low surrogate in JSON string");
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        throw std::runtime_error("Invalid escape sequence in JSON string");
                }
                span = pos;
            }
            throw std::runtime_error("Unterminated JSON string");
        }
        Json parse_number() {
            const size_t start = pos;
            bool neg = false;
            if (sv[pos] == '-') { neg = true; ++pos; }
            if (pos >= sv.size()) throw std::runtime_error("Invalid JSON number");
            if (sv[pos] == '0') {
                ++pos;
            } else if (sv[pos] >= '1' && sv[pos] <= '9') {
                while (pos < sv.size() && sv[pos] >= '0' && sv[pos] <= '9') ++pos;
            } else {
                throw std::runtime_error("Invalid JSON number");
            }
            bool is_float = false;
            if (pos < sv.size() && sv[pos] == '.') {
                is_float = true;
                ++pos;
                if (pos >= sv.size() || sv[pos] < '0' || sv[pos] > '9')
                    throw std::runtime_error("Invalid JSON fraction");
                while (pos < sv.size() && sv[pos] >= '0' && sv[pos] <= '9') ++pos;
            }
            if (pos < sv.size() && (sv[pos] == 'e' || sv[pos] == 'E')) {
                is_float = true;
                ++pos;
                if (pos < sv.size() && (sv[pos] == '+' || sv[pos] == '-')) ++pos;
                if (pos >= sv.size() || sv[pos] < '0' || sv[pos] > '9')
                    throw std::runtime_error("Invalid JSON exponent");
                while (pos < sv.size() && sv[pos] >= '0' && sv[pos] <= '9') ++pos;
            }
            std::string_view tok = sv.substr(start, pos - start);
            if (!is_float) {
                if (neg) {
                    int64_t val = 0;
                    auto [p, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), val);
                    if (ec == std::errc() && p == tok.data() + tok.size()) return Json(val);
                } else {
                    uint64_t val = 0;
                    auto [p, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), val);
                    if (ec == std::errc() && p == tok.data() + tok.size()) return Json(val);
                }
            }
            double d = 0.0;
            auto [p, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), d);
            if (ec == std::errc::result_out_of_range && p == tok.data() + tok.size()) {
                // std::from_chars leaves d unmodified on out_of_range; distinguish underflow (< 0) from overflow (> 0).
                size_t exp_pos = tok.find_first_of("eE");
                size_t mant_end = (exp_pos == std::string_view::npos) ? tok.size() : exp_pos;
                size_t dot_pos = tok.substr(0, mant_end).find('.');
                if (dot_pos == std::string_view::npos) dot_pos = mant_end;
                size_t first_nz = std::string_view::npos;
                for (size_t i = (neg ? 1 : 0); i < mant_end; ++i) {
                    if (tok[i] >= '1' && tok[i] <= '9') { first_nz = i; break; }
                }
                if (first_nz == std::string_view::npos) return Json(neg ? -0.0 : 0.0);
                int64_t mag = (first_nz < dot_pos) ? int64_t(dot_pos - first_nz - 1) : -int64_t(first_nz - dot_pos);
                int64_t exp_val = 0;
                if (exp_pos != std::string_view::npos) {
                    size_t ei = exp_pos + 1;
                    bool eneg = false;
                    if (ei < tok.size() && (tok[ei] == '+' || tok[ei] == '-')) { eneg = (tok[ei] == '-'); ++ei; }
                    for (; ei < tok.size(); ++ei) {
                        if (exp_val < 10000000) exp_val = exp_val * 10 + (tok[ei] - '0');
                    }
                    if (eneg) exp_val = -exp_val;
                }
                if (mag + exp_val < 0) return Json(neg ? -0.0 : 0.0);
                throw std::runtime_error("JSON floating-point number overflow");
            }
            if (ec != std::errc() || p != tok.data() + tok.size() || !std::isfinite(d))
                throw std::runtime_error("Invalid JSON floating-point number");
            return Json(d);
        }
        Json parse_value(int depth) {
            if (depth > max_depth)
                throw std::runtime_error("JSON nesting exceeds maximum depth");
            skip_ws();
            char c = peek();
            if (c == '"') return Json(parse_string());
            if (c == '{') {
                ++pos;
                Object obj;
                skip_ws();
                if (peek() == '}') { ++pos; return Json(std::move(obj)); }
                for (;;) {
                    skip_ws();
                    std::string k = parse_string();
                    skip_ws();
                    expect(':');
                    obj.insert_or_assign(std::move(k), parse_value(depth + 1));
                    skip_ws();
                    char next = peek();
                    if (next == '}') { ++pos; break; }
                    expect(',');
                }
                return Json(std::move(obj));
            }
            if (c == '[') {
                ++pos;
                Array arr;
                skip_ws();
                if (peek() == ']') { ++pos; return Json(std::move(arr)); }
                for (;;) {
                    arr.push_back(parse_value(depth + 1));
                    skip_ws();
                    char next = peek();
                    if (next == ']') { ++pos; break; }
                    expect(',');
                }
                return Json(std::move(arr));
            }
            if (c == 't' && sv.compare(pos, 4, "true") == 0) { pos += 4; return Json(true); }
            if (c == 'f' && sv.compare(pos, 5, "false") == 0) { pos += 5; return Json(false); }
            if (c == 'n' && sv.compare(pos, 4, "null") == 0) { pos += 4; return Json(nullptr); }
            if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
            throw std::runtime_error("Unexpected character in JSON input");
        }
    };

public:
    static Json parse(std::string_view text,
                      size_t max_bytes = kDefaultMaxParseBytes,
                      int max_depth = kDefaultMaxParseDepth) {
        if (text.size() > max_bytes)
            throw std::runtime_error("JSON input exceeds maximum supported size");
        Parser p{text, 0, max_depth};
        Json v = p.parse_value(0);
        p.skip_ws();
        if (p.pos != p.sv.size())
            throw std::runtime_error("Trailing characters after JSON document");
        return v;
    }

    friend std::istream& operator>>(std::istream& is, Json& out) {
        std::string buf;
        char chunk[4096];
        while (is.read(chunk, sizeof(chunk)) || is.gcount() > 0) {
            const size_t n = static_cast<size_t>(is.gcount());
            if (buf.size() + n > kDefaultMaxParseBytes)
                throw std::runtime_error("JSON stream exceeds maximum supported size");
            buf.append(chunk, n);
            if (!is) break;
        }
        out = Json::parse(buf);
        return is;
    }
};

}  // namespace gemlite_ptx
