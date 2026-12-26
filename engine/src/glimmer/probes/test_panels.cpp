// CPU-only. Compile with C++20 and assertions enabled.
#include "../hip/glimmer_hip_panels.hpp"
#include <algorithm>
#include <cassert>
#include <climits>
#include <cstdint>
#include <string>

using namespace strata::glimmer::panels;

template<class F> void rejects(F f) {
    try { f(); } catch (const std::invalid_argument&) { return; }
    assert(false);
}

struct MockEvent {
    int value = 0;
    void create(int, unsigned) { static int id = 0; value = ++id; }
    void reset() { value = 0; }
    int get() const { return value; }
};

int main() {
    EventRing<MockEvent, 3> ring;
    ring.create(0, 0);
    for (int i = 0; i < 10; ++i) {
        if (i == 3) {
            rejects([&] { ring.record([](int, bool) { throw std::invalid_argument("record"); }); });
            assert(ring.get() == 3);
        }
        ring.record([&](int id, bool reuse) {
            assert(id == 1 + i % 3 && reuse == (i >= 3));
        });
        assert(ring.get() == 1 + i % 3);
    }
    ring.reset();
    ring.create(0, 0);
    ring.record([](int id, bool reuse) { assert(id == 4 && !reuse); });

    constexpr std::size_t mib = 1u << 20;
    for (auto n : {32, 96, 128, 160})
        assert(pool_bytes(nullptr, n * mib) == n * mib);
    for (auto s : {"", "-32", "+32", " 32", "32 ", "32MiB", "1e2", "4294967328"})
        rejects([&] { pool_bytes(s, 32 * mib); });
    for (unsigned i = 0; i <= 260; ++i) {
        const auto arg = std::to_string(i);
        if (i < 32 || i > 256 || i % 2) {
            rejects([&] { pool_bytes(arg.c_str(), 32 * mib); });
            continue;
        }
        const auto bytes = pool_bytes(arg.c_str(), 32 * mib);
        assert(bytes == i * mib);
        const auto panel = bytes / 2;
        for (int k : {1, 32, 6656, 16384, 32768, int(panel / 2)}) {
            const int tile = rows(panel, k);
            assert(tile > 0 && std::size_t(tile) * k * 2 <= panel);
            assert(tile < 16 || tile % 16 == 0);
            assert(tile < 64 || tile % 64 == 0);
            for (int n : {1, tile, tile + 1, tile * 2, tile * 5 + 1}) {
                bool consumed[2] = {};
                for (int r = 0, t = 0; r < n; ++t) {
                    const int slot = t % 2;
                    assert(consumed[slot] == (t >= 2));
                    const int count = std::min(tile, n - r);
                    assert(slot * panel + std::size_t(count) * k * 2 <= bytes);
                    r += count;
                    consumed[slot] = n - r > tile;
                }
                assert(!consumed[0] && !consumed[1]);
            }
        }
        for (int k : {-1, 0, int(panel / 2 + 1), INT_MAX})
            rejects([&] { rows(panel, k); });
    }
    rejects([] { rows(SIZE_MAX, 1); });
}
