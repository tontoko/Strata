#pragma once

#include <charconv>
#include <cstddef>
#include <stdexcept>
#include <string_view>

namespace strata::glimmer::panels {

// Independent generations for each producer/consumer fence. Publish only
// after a successful record, so a failed attempt cannot advance the wait.
template<class Guard, std::size_t Depth = 8>
class EventRing {
    static_assert(Depth > 0);
    Guard events_[Depth];
    std::size_t next_ = 0;
    bool wrapped_ = false;
public:
    void create(int device, unsigned flags) {
        reset();
        for (auto& event : events_) event.create(device, flags);
    }
    void reset() {
        for (auto& event : events_) event.reset();
        next_ = 0;
        wrapped_ = false;
    }
    template<class Record> void record(Record fn) {
        fn(events_[next_].get(), wrapped_);
        if (++next_ == Depth) {
            next_ = 0;
            wrapped_ = true;
        }
    }
    auto get() const { return events_[next_ ? next_ - 1 : Depth - 1].get(); }
};

inline std::size_t pool_bytes(const char* env, std::size_t planned) {
    if (!env) return planned;
    const std::string_view value(env);
    unsigned mib = 0;
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, mib);
    if (parsed.ec != std::errc{} || parsed.ptr != end || mib < 32 || mib > 256 || mib % 2)
        throw std::invalid_argument("GLIMMER_TILE_DEQ_POOL_MIB expects even MiB in [32,256]");
    return std::size_t{mib} << 20;
}

// Both FP16 and BF16 use two bytes per element. Divide before multiplying.
inline int rows(std::size_t panel_bytes, int k) {
    if (k <= 0 || panel_bytes > (std::size_t{128} << 20))
        throw std::invalid_argument("invalid tile width or panel size");
    const int n = static_cast<int>(panel_bytes / 2 / static_cast<std::size_t>(k));
    if (!n) throw std::invalid_argument("tile panel cannot fit one row");
    return n >= 64 ? n & ~63 : n >= 16 ? n & ~15 : n;
}

} // namespace strata::glimmer::panels
