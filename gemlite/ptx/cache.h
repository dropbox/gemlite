// SPDX-License-Identifier: Apache-2.0
// Author: Dr. Hicham Badri
#pragma once

// Shared by dense and activation dispatch. Only a miss takes the writer
// lock. A resize publishes a new table and keeps the old readers safe.
template<class Key, class Value>
class ShapeCache {
    // Publish each immutable key with its pointer. Readers probe a single
    // array and only inspect a key after acquiring a non-null pointer.
    struct Slot {
        Key key;
        std::atomic<Value*> value{nullptr};
    };
    struct Table {
        const uint32_t mask;
        std::unique_ptr<Slot[]> slots;

        explicit Table(size_t size)
            : mask(uint32_t(size - 1)), slots(std::make_unique<Slot[]>(size)) {}

        void insert(const Key& key, Value* value) {
            auto i = key.hash() & mask;
            while (slots[i].value.load(std::memory_order_relaxed)) i = (i+1) & mask;
            slots[i].key = key;
            slots[i].value.store(value, std::memory_order_release);
        }
    };

    std::unique_ptr<Table> current;
    std::vector<std::unique_ptr<Table>> retired;
    std::atomic<const Table*> published{nullptr};
    size_t count = 0;

public:
    Value* find(const Key& key) const {
        const auto* table = published.load(std::memory_order_acquire);
        if (!table) return nullptr;
        const auto mask = table->mask;
        const auto* slots = table->slots.get();
        for (auto i = key.hash() & mask; ; i = (i+1) & mask) {
            auto* value = slots[i].value.load(std::memory_order_acquire);
            if (!value || slots[i].key == key) return value;
        }
    }

    void add(const Key& key, Value* value) {
        if (!current || 2 * count >= current->mask) {
            const size_t size = current ? 2 * (size_t(current->mask) + 1) : 32;
            require(size-1 <= UINT32_MAX, "Too many PTX plans");
            auto next = std::make_unique<Table>(size);
            if (current) {
                for (size_t i = 0; i < size / 2; ++i) {
                    if (auto* v = current->slots[i].value.load(std::memory_order_relaxed))
                        next->insert(current->slots[i].key, v);
                }
                retired.emplace_back(std::move(current));
            }
            current = std::move(next);
            published.store(current.get(), std::memory_order_release);
        }
        current->insert(key, value);
        ++count;
    }
};

// A policy change affects future resolutions only. Existing clients own
// stable handles. Fast may reuse an already measured max result.
template<class Key, class Value>
struct Selections {
    ShapeCache<Key,Value> offline, fast, full;
    Value* find(const Key& key, tune::Mode mode) const {
        if (mode == tune::Mode::Disabled) return offline.find(key);
        auto* best = full.find(key);
        if (mode == tune::Mode::Max || (best && best->resolved())) return best;
        return fast.find(key);
    }
    void add(const Key& key, tune::Mode mode, Value* value) {
        if (mode == tune::Mode::Disabled) offline.add(key, value);
        else if (mode == tune::Mode::Fast) fast.add(key, value);
        else full.add(key, value);
    }
};
