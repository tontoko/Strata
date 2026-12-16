// include/strata/core/q4_opt.hpp - the Qwen4-35B-A3B (q4_lite shape) decode / prefill speed-ups ported from alesha-pro/Strata qwen4-opt (0d42d69f1a).
//
// STRATA_Q4_OPT is defined by cmake/strata_geometry.cmake for the q4_lite shape only.  Every other build (Flash-Next, Qwen3.6, Ling, Hy4, Inkling, SYCL ...)
// leaves it undefined and compiles the text it had before: the changes sit inside #ifdef STRATA_Q4_OPT, and `q4_opt_enabled()` is a constant false there.
// In a q4_lite build STRATA_Q4_OPT=0 in the environment switches the changes off again (the unpatched engine's paths, for an A/B on the same binary).
//
// On HIP the paths are OFF at run time except on the cards that switch them on: the STRATA_RDNA23 cards (rdna23_active(), strata/core/rdna23_opt.hpp) and, in a build
// with -DSTRATA_HALO_Q4_BUILD=ON (off by default), the Strix Halo with STRATA_HALO_Q4=1 (gfx1151, 40 CUs, integrated: strata/core/halo_q4.hpp).  A gfx1100 or any
// other card running that binary takes the paths it took before.  STRATA_HALO_Q4_EXACT=1 keeps the bitwise parts only (the 256 x 8 router on the
// logits rounds its weights differently from router_top10: q4_router_fast is false there).
#pragma once

#include "strata/core/q4_arch_switch.hpp"

#include <cctype>
#include <cstdlib>
#include <cstring>

#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
#include "strata/core/rdna23_opt.hpp"
#include "strata/core/r9700_q4.hpp"
#if defined(STRATA_Q4_OPT) && defined(STRATA_HALO_Q4_BUILD)
#include "strata/core/halo_q4.hpp"
#endif
#endif

namespace strata::core {

#if defined(STRATA_Q4_OPT)
inline bool q4_opt_enabled() {
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    // The HIP q4_lite build defines STRATA_Q4_OPT only so the STRATA_RDNA23 cards (RX 7900 XT, RX 6700 XT) can take these paths: on HIP they are on
    // only where rdna23_active() says so, and STRATA_Q4_OPT=0 switches them off there.  Every other AMD card runs what a build without the macro ran
    // (0.1.75.1), whatever STRATA_Q4_OPT says; the compile-time-only sites (native_bf16.cu, verify_kernels.cu) ask this through their `fast` bits.
    static const bool env_off = [] {
        const char* v = std::getenv("STRATA_Q4_OPT");
        return v != nullptr && v[0] == '0';
    }();
    if (env_off) return false;
    if (strata::core::rdna23_active()) return true;
    if (strata::core::r9700_q4_active() && !strata::core::r9700_q4_exact()) return true;
    if (strata::core::q4_arch_enabled()) return true;
#if defined(STRATA_HALO_Q4_BUILD)
    return strata::core::halo_q4_active();   // the Strix Halo (STRATA_HALO_Q4=1 on a gfx1151, 40 CUs, integrated); a build without STRATA_HALO_Q4_BUILD never asks
#else
    return false;
#endif
#else
    static const bool on = [] { const char* v = std::getenv("STRATA_Q4_OPT"); return v == nullptr || v[0] != '0'; }();
    return on;
#endif
}
#else
constexpr bool q4_opt_enabled() { return false; }
#endif

/// a q4_lite speed-up that does not round exactly as the path it replaces: on CUDA whenever q4_opt_enabled() (as before); on the HIP Strix Halo build
/// not under STRATA_HALO_Q4_EXACT=1, and under STRATA_Q4_ARCH=1 not under STRATA_Q4_ARCH_EXACT=1 / STRATA_EXACT=1
#if defined(STRATA_Q4_OPT) && defined(STRATA_HALO_Q4_BUILD)
inline bool q4_opt_lossy() { return q4_opt_enabled() && !halo_q4_exact() && !r9700_q4_exact() && !(q4_arch_enabled() && q4_arch_exact()); }
#elif defined(STRATA_USE_HIP) || defined(__HIPCC__)
inline bool q4_opt_lossy() { return q4_opt_enabled() && !r9700_q4_exact() && !(q4_arch_enabled() && q4_arch_exact()); }
#else
inline bool q4_opt_lossy() { return q4_opt_enabled() && !(q4_arch_enabled() && q4_arch_exact()); }
#endif

/// the 256 experts / top-8 router shape of Qwen4-35B-A3B (the fused router and plan kernels exist for this shape only).  The router on the logits
/// picks the same experts as router_top10 but its weights are within fp32 rounding of it: a lossy part.
inline bool q4_router_fast(long long n_expert, long long k) { return q4_opt_lossy() && n_expert == 256 && k == 8; }

/// Independent opt-in native 256x8 router control (STRATA_NATIVE_ROUTER) for gfx1201 (RX) and gfx1151 (Halo)
/// without enabling q4_opt_lossy() globally:
///   off / 0 / rt0           : CP5 baseline (default)
///   1 / mmvf / exact / rt1  : 0-ULP exact bf16_gemv_fp32_mmvf_multi projection + existing router_top10
///   exp_topk / rt2          : [experimental, lossy] existing BF16 projection + standard native_router_topk(..., 256, 8, ...)
///   exp_standard / rt3      : [experimental, lossy] bf16_gemv_fp32_mmvf_multi + standard native_router_topk(..., 256, 8, ...)
///   exp_aux / rt4           : [experimental, lossy] bf16_gemv_fp32_mmvf_multi_aux (shared gate fused) + standard native_router_topk
///   exp_logits / rt5        : [experimental, lossy] bf16_gemv_fp32_mmvf_multi[_aux] + native_router_topk_logits / route_and_plan_256x8
enum class NativeRouterMode : int {
    kOff = 0,
    kMmvf = 1,
    kTopk = 2,
    kStandard = 3,
    kAux = 4,
    kLogits = 5,
};

inline NativeRouterMode native_router_mode() {
    static const NativeRouterMode mode = []() -> NativeRouterMode {
        const char* v = std::getenv("STRATA_NATIVE_ROUTER");
        if (v == nullptr || v[0] == '\0') return NativeRouterMode::kOff;
        char buf[32];
        size_t i = 0;
        for (; v[i] != '\0' && i + 1 < sizeof(buf); ++i)
            buf[i] = (char) std::tolower((unsigned char) v[i]);
        buf[i] = '\0';
        if (std::strcmp(buf, "0") == 0 || std::strcmp(buf, "off") == 0 || std::strcmp(buf, "rt0") == 0)
            return NativeRouterMode::kOff;
        if (std::strcmp(buf, "1") == 0 || std::strcmp(buf, "mmvf") == 0 ||
            std::strcmp(buf, "exact") == 0 || std::strcmp(buf, "rt1") == 0)
            return NativeRouterMode::kMmvf;
        if (std::strcmp(buf, "exp_topk") == 0 || std::strcmp(buf, "rt2") == 0)
            return NativeRouterMode::kTopk;
        if (std::strcmp(buf, "exp_standard") == 0 || std::strcmp(buf, "rt3") == 0)
            return NativeRouterMode::kStandard;
        if (std::strcmp(buf, "exp_aux") == 0 || std::strcmp(buf, "rt4") == 0)
            return NativeRouterMode::kAux;
        if (std::strcmp(buf, "exp_logits") == 0 || std::strcmp(buf, "rt5") == 0)
            return NativeRouterMode::kLogits;
        return NativeRouterMode::kOff;
    }();
    return mode;
}

inline bool native_router_mode_is_experimental(NativeRouterMode m) {
    return m == NativeRouterMode::kTopk || m == NativeRouterMode::kStandard ||
           m == NativeRouterMode::kAux || m == NativeRouterMode::kLogits;
}

inline const char* native_router_mode_name(NativeRouterMode m) {
    switch (m) {
        case NativeRouterMode::kMmvf: return "mmvf";
        case NativeRouterMode::kTopk: return "exp_topk";
        case NativeRouterMode::kStandard: return "exp_standard";
        case NativeRouterMode::kAux: return "exp_aux";
        case NativeRouterMode::kLogits: return "exp_logits";
        default: return "off";
    }
}

inline bool native_router_aux_enabled() {
    const NativeRouterMode m = native_router_mode();
    return m == NativeRouterMode::kAux || m == NativeRouterMode::kLogits;
}

inline bool native_router_logits_enabled() {
    return native_router_mode() == NativeRouterMode::kLogits;
}

}  // namespace strata::core
