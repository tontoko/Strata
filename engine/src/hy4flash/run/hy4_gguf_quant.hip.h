// hy4_gguf_quant.hip.h - Cleanroom GGUF quantization codecs and per-architecture AMD HIP / CUDA kernels for Hy4.1-Flash.
// Supports: Q3_K(11), Q4_K(12), Q6_K(14), IQ2_XXS(16), IQ3_XXS(18), Q8_0(28), BF16(30), F16(31).
// Strict per-architecture separation on AMD HIP:
//   - RDNA4  (gfx120x: R9700 / RX 9070 XT) : native gfx12 Wave32 WMMA 16x16x16 (BF16-safe FP16 clamp)
//   - RDNA3  (gfx110x: RX 7900 XT/XTX)     : native gfx11 Wave32 WMMA 16x16x16 (discrete VRAM tiling)
//   - RDNA3.5(gfx115x: Strix Halo / 890M)  : native gfx11 Wave32 WMMA 16x16x16 (UMA bandwidth tiling)
//   - RDNA2  (gfx103x: RX 6700/6800/6900XT) & older AMD: zero-WMMA Wave32 fdot2 LDS-tiled GEMM & grouped MoE
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once
#include "hy4_gpu.h"
#include "hy4_kernels.hip.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace hy4 {

// Non-overlapping GGUF format IDs (fit in uint8_t alongside legacy .strata FMT_S1_25..FMT_S8, FMT_Q8ROW=100, FMT_F32=101).
enum GgufFmt : int {
    FMT_G_Q3_K    = 11,  // GGUF type 11: 256 elems, 110 B
    FMT_G_Q4_K    = 12,  // GGUF type 12: 256 elems, 144 B
    FMT_G_Q6_K    = 14,  // GGUF type 14: 256 elems, 210 B
    FMT_G_IQ2_XXS = 16,  // GGUF type 16: 256 elems,  66 B
    FMT_G_IQ2_XS  = 17,  // GGUF type 17: 256 elems,  74 B
    FMT_G_IQ3_XXS = 18,  // GGUF type 18: 256 elems,  98 B
    FMT_G_IQ3_S   = 21,  // GGUF type 21: 256 elems, 110 B
    FMT_G_IQ2_S   = 22,  // GGUF type 22: 256 elems,  82 B
    FMT_G_IQ4_XS  = 23,  // GGUF type 23: 256 elems, 136 B
    FMT_G_Q8_0    = 28,  // GGUF type  8:  32 elems,  34 B (mapped from 8 -> 28 to avoid colliding with legacy FMT_S8=8)
    FMT_G_BF16    = 30,  // GGUF type 30:   1 elem,    2 B
    FMT_G_F16     = 31,  // GGUF type  1:   1 elem,    2 B
    FMT_G_Q1_0    = 41,  // GGUF type 41: 128 elems,  18 B
    FMT_G_F8_E4M3 = 43,  // GGUF type 43:   1 elem,    1 B (Engram Shard 2)
};

__host__ __device__ __forceinline__ bool is_gguf_fmt(int f) {
    return f == FMT_G_Q3_K || f == FMT_G_Q4_K || f == FMT_G_Q6_K ||
           f == FMT_G_IQ2_XXS || f == FMT_G_IQ2_XS || f == FMT_G_IQ3_XXS ||
           f == FMT_G_IQ3_S || f == FMT_G_IQ2_S || f == FMT_G_IQ4_XS ||
           f == FMT_G_Q8_0 || f == FMT_G_BF16 || f == FMT_G_F16 ||
           f == FMT_G_Q1_0;
}

inline int fmt_from_gguf_type(uint32_t gt) {
    switch (gt) {
        case 0:  return 101;  // FMT_F32
        case 1:  return FMT_G_F16;
        case 8:  return FMT_G_Q8_0;
        case 11: return FMT_G_Q3_K;
        case 12: return FMT_G_Q4_K;
        case 14: return FMT_G_Q6_K;
        case 16: return FMT_G_IQ2_XXS;
        case 17: return FMT_G_IQ2_XS;
        case 18: return FMT_G_IQ3_XXS;
        case 21: return FMT_G_IQ3_S;
        case 22: return FMT_G_IQ2_S;
        case 23: return FMT_G_IQ4_XS;
        case 30: return FMT_G_BF16;
        case 41: return FMT_G_Q1_0;
        case 43: return FMT_G_F8_E4M3;
        default: return -1;
    }
}

__host__ __device__ __forceinline__ size_t gguf_row_bytes(int fmt, int K) {
    switch (fmt) {
        case FMT_G_Q3_K:    return (size_t)(K / 256) * 110u;
        case FMT_G_Q4_K:    return (size_t)(K / 256) * 144u;
        case FMT_G_Q6_K:    return (size_t)(K / 256) * 210u;
        case FMT_G_IQ2_XXS: return (size_t)(K / 256) * 66u;
        case FMT_G_IQ2_XS:  return (size_t)(K / 256) * 74u;
        case FMT_G_IQ3_XXS: return (size_t)(K / 256) * 98u;
        case FMT_G_IQ3_S:   return (size_t)(K / 256) * 110u;
        case FMT_G_IQ2_S:   return (size_t)(K / 256) * 82u;
        case FMT_G_IQ4_XS:  return (size_t)(K / 256) * 136u;
        case FMT_G_Q8_0:    return (size_t)(K / 32)  * 34u;
        case FMT_G_BF16:    return (size_t)K * 2u;
        case FMT_G_F16:     return (size_t)K * 2u;
        case FMT_G_Q1_0:    return (size_t)(K / 128) * 18u;
        case 101:           return (size_t)K * 4u;  // FMT_F32
        default:            return 0u;
    }
}

__host__ __device__ __forceinline__ int gguf_block_elems(int fmt) {
    switch (fmt) {
        case FMT_G_Q3_K:
        case FMT_G_Q4_K:
        case FMT_G_Q6_K:
        case FMT_G_IQ2_XXS:
        case FMT_G_IQ2_XS:
        case FMT_G_IQ3_XXS:
        case FMT_G_IQ3_S:
        case FMT_G_IQ2_S:
        case FMT_G_IQ4_XS:  return 256;
        case FMT_G_Q1_0:    return 128;
        case FMT_G_Q8_0:    return 32;
        case FMT_G_BF16:
        case FMT_G_F16:
        case 101:           return 1;
        default:            return 0;
    }
}

namespace gqtab {
// Force device codebook emission even if hy4_cpu_gguf.h already included strata-quant-common.h on host (CPP).
#ifdef GGML_COMMON_IMPL
#undef GGML_COMMON_IMPL
#endif
#ifdef GGML_COMMON_IMPL_CPP
#undef GGML_COMMON_IMPL_CPP
#endif
#ifdef GGML_COMMON_IMPL_C
#undef GGML_COMMON_IMPL_C
#endif
#ifdef GGML_TABLE_BEGIN
#undef GGML_TABLE_BEGIN
#endif
#ifdef GGML_TABLE_END
#undef GGML_TABLE_END
#endif
#if HY4_CUDA
#ifndef GGML_COMMON_DECL_CUDA
#define GGML_COMMON_DECL_CUDA
#endif
#ifndef GGML_COMMON_IMPL_CUDA
#define GGML_COMMON_IMPL_CUDA
#endif
#else
#ifndef GGML_COMMON_DECL_HIP
#define GGML_COMMON_DECL_HIP
#endif
#ifndef GGML_COMMON_IMPL_HIP
#define GGML_COMMON_IMPL_HIP
#endif
#endif
#include "strata/quant/strata-quant-common.h"
}  // namespace gqtab

namespace gq {

// Strict per-architecture classification for AMD HIP (never collapsed across RDNA generations).
enum class HipArch : int { Unknown = 0, Other = 1, Rdna2 = 2, Rdna3 = 3, Rdna35 = 4, Rdna4 = 5 };

inline HipArch hip_device_arch(int dev = -1) {
#if HY4_CUDA
    (void)dev;
    return HipArch::Other;
#else
    static std::atomic<int> cache[16];
    if (dev < 0) {
        if (hipGetDevice(&dev) != hipSuccess) dev = 0;
    }
    if (dev < 0 || dev >= 16) return HipArch::Other;
    int v = cache[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        hipDeviceProp_t prop{};
        HipArch a = HipArch::Other;
        if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
            const char* n = prop.gcnArchName;
            if (std::strncmp(n, "gfx1200", 7) == 0 || std::strncmp(n, "gfx1201", 7) == 0 || std::strncmp(n, "gfx12", 5) == 0)
                a = HipArch::Rdna4;
            else if (std::strncmp(n, "gfx1150", 7) == 0 || std::strncmp(n, "gfx1151", 7) == 0 ||
                     std::strncmp(n, "gfx1152", 7) == 0 || std::strncmp(n, "gfx1153", 7) == 0)
                a = HipArch::Rdna35;
            else if (std::strncmp(n, "gfx1100", 7) == 0 || std::strncmp(n, "gfx1101", 7) == 0 ||
                     std::strncmp(n, "gfx1102", 7) == 0 || std::strncmp(n, "gfx1103", 7) == 0)
                a = HipArch::Rdna3;
            else if (std::strncmp(n, "gfx103", 6) == 0 || std::strncmp(n, "gfx10", 5) == 0)
                a = HipArch::Rdna2;
        }
        v = (int)a;
        cache[dev].store(v, std::memory_order_relaxed);
    }
    return (HipArch)v;
#endif
}

inline const char* hip_arch_label(HipArch a) {
    switch (a) {
        case HipArch::Rdna4:  return "RDNA4";
        case HipArch::Rdna35: return "RDNA3.5-UMA";
        case HipArch::Rdna3:  return "RDNA3";
        case HipArch::Rdna2:  return "RDNA2";
        default:              return "HIP-Generic";
    }
}

// Per-architecture tuning table for GGUF kernels (distinct per RDNA generation).
struct ArchTuning {
    int gemv_max_m;        // M <= gemv_max_m uses Wave32 LDS-staged GEMV (exact M-independent)
    int moe_dec_max_m;     // M <= moe_dec_max_m uses Wave32 MoE decode kernels
    bool use_wmma_g12;     // RDNA4 gfx120x native WMMA
    bool use_wmma_g11;     // RDNA3 / RDNA3.5 gfx11xx native WMMA
    bool prefer_bm32_moe;  // RDNA3.5 UMA prefers tighter M-tiling for lower LDS/cache pressure
};

inline ArchTuning arch_tuning(HipArch a) {
    switch (a) {
        // M <= 8 dense verify/DFly2.1 backbone & M <= 16 sparse MoE (avg <= 0.5 tok/expert) are dramatically faster on
        // Wave32 bandwidth GEMV/decode than 64x64 / 32x64 WMMA prefill tiles (eliminates the M=4->M=5 +90ms cliff on Strix Halo!).
        case HipArch::Rdna4:  return {8, 16, true,  false, false};
        case HipArch::Rdna3:  return {8, 16, false, true,  false};
        case HipArch::Rdna35: return {8, 16, false, true,  true};
        case HipArch::Rdna2:  return {16, 16, false, false, false};
        default:              return {16, 16, false, false, false};
    }
}

// ---- Low-level device decode helpers ----
__device__ __forceinline__ uint16_t ld16u(const uint8_t* p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

__device__ __forceinline__ uint32_t ld32u(const uint8_t* p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

__device__ __forceinline__ float fp16_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float bf16_f32(uint16_t bits) {
    return __uint_as_float((uint32_t)bits << 16);
}

// #11196 BF16-safe conversion to FP16 for WMMA operands (clamps finite values to FP16 max 65504 to prevent Inf/NaN).
__device__ __forceinline__ float clamp_fp16_safe(float v) {
    return fminf(fmaxf(v, -65504.0f), 65504.0f);
}

__device__ __forceinline__ uint32_t ksigns_even8(uint32_t v7) {
    v7 &= 127u;
    return v7 | ((__popc(v7) & 1u) << 7);
}

__device__ __forceinline__ void q4k_sc_min(int ib, const uint8_t* sc12, uint8_t& sc, uint8_t& mn) {
    if (ib < 4) {
        sc = (uint8_t)(sc12[ib] & 63u);
        mn = (uint8_t)(sc12[ib + 4] & 63u);
    } else {
        sc = (uint8_t)((sc12[ib + 4] & 0x0Fu) | ((sc12[ib - 4] >> 6) << 4));
        mn = (uint8_t)((sc12[ib + 4] >> 4) | ((sc12[ib] >> 6) << 4));
    }
}

__device__ __forceinline__ int q3k_scale_at(const uint8_t* sc12, int is) {
    const int lo = is < 8 ? (sc12[is] & 15) : (sc12[is - 8] >> 4);
    const int hi = (sc12[8 + (is & 3)] >> (2 * (is >> 2))) & 3;
    return (lo | (hi << 4)) - 32;
}

// Decode a single weight at column `k` of row `rp` for any supported GGUF format.
template <int FMT>
__device__ __forceinline__ float decode_elem(const uint8_t* __restrict__ rp, int k) {
    if constexpr (FMT == FMT_G_BF16) {
        return bf16_f32(ld16u(rp + (size_t)k * 2));
    } else if constexpr (FMT == FMT_G_F16) {
        return fp16_f32(ld16u(rp + (size_t)k * 2));
    } else if constexpr (FMT == FMT_G_Q8_0) {
        const uint8_t* blk = rp + (size_t)(k >> 5) * 34;
        return fp16_f32(ld16u(blk)) * (float)(int8_t)blk[2 + (k & 31)];
    } else if constexpr (FMT == FMT_G_Q4_K) {
        const uint8_t* b = rp + (size_t)(k >> 8) * 144;
        const int t = k & 255;
        const int ib = t >> 5;
        const int r = t & 31;
        uint8_t sc, mn;
        q4k_sc_min(ib, b + 4, sc, mn);
        const uint8_t qb = b[16 + ((ib >> 1) << 5) + r];
        const int q = (ib & 1) ? (qb >> 4) : (qb & 0xF);
        return fp16_f32(ld16u(b)) * (float)sc * (float)q - fp16_f32(ld16u(b + 2)) * (float)mn;
    } else if constexpr (FMT == FMT_G_Q6_K) {
        const uint8_t* b = rp + (size_t)(k >> 8) * 210;
        const int t = k & 255;
        const int h128 = t >> 7;
        const int rem = t & 127;
        const int qgrp = rem >> 5;  // 0..3
        const int l = rem & 31;
        const int is = l >> 4;
        const uint8_t* ql = b + h128 * 64;
        const uint8_t* qh = b + 128 + h128 * 32;
        const int8_t* sc = (const int8_t*)(b + 192 + h128 * 8);
        const uint8_t qlv = (qgrp & 1) ? ql[l + 32] : ql[l];
        const int lo4 = (qgrp >= 2) ? (qlv >> 4) : (qlv & 0xF);
        const int hi2 = (qh[l] >> (2 * qgrp)) & 3;
        const int q = (lo4 | (hi2 << 4)) - 32;
        return fp16_f32(ld16u(b + 208)) * (float)sc[is + 2 * qgrp] * (float)q;
    } else if constexpr (FMT == FMT_G_Q3_K) {
        const uint8_t* b = rp + (size_t)(k >> 8) * 110;
        const int t = k & 255;
        const int n128 = t >> 7;
        const int rem = t & 127;
        const int j32 = rem >> 5;
        const int l = rem & 31;
        const int q2 = (b[32 + n128 * 32 + l] >> (2 * j32)) & 3;
        const int mb = (b[l] >> (4 * n128 + j32)) & 1;
        const int q = q2 - (mb ? 0 : 4);
        const int sc = q3k_scale_at(b + 96, t >> 4);
        return fp16_f32(ld16u(b + 108)) * (float)sc * (float)q;
    } else if constexpr (FMT == FMT_G_IQ2_XXS) {
        const uint8_t* b = rp + (size_t)(k >> 8) * 66;
        const int t = k & 255;
        const int ib = t >> 5, l = (t >> 3) & 3, j = t & 7;
        const uint8_t* gidx = b + 2 + ib * 8;
        const uint32_t aux = ld32u(gidx + 4);
        const float db = fp16_f32(ld16u(b)) * (0.5f + (float)(aux >> 28)) * 0.25f;
        const uint64_t gval = gqtab::iq2xxs_grid[gidx[l]];
        const uint32_t sgn = ksigns_even8(aux >> (7 * l));
        const float mag = (float)((gval >> (8 * j)) & 0xFFu);
        return ((sgn >> j) & 1u) ? -db * mag : db * mag;
    } else if constexpr (FMT == FMT_G_IQ3_XXS) {
        const uint8_t* b = rp + (size_t)(k >> 8) * 98;
        const int t = k & 255;
        const int ib = t >> 5, l = (t >> 3) & 3, j = t & 7;
        const uint32_t aux = ld32u(b + 66 + ib * 4);
        const float db = fp16_f32(ld16u(b)) * (0.5f + (float)(aux >> 28)) * 0.5f;
        const uint32_t sgn = ksigns_even8(aux >> (7 * l));
        const uint8_t qidx = b[2 + ib * 8 + l * 2 + (j >> 2)];
        const uint32_t g32 = gqtab::iq3xxs_grid[qidx];
        const float mag = (float)((g32 >> (8 * (j & 3))) & 0xFFu);
        return ((sgn >> j) & 1u) ? -db * mag : db * mag;
    } else if constexpr (FMT == FMT_G_IQ2_XS) {
        const uint8_t* b = rp + (size_t)(k >> 8) * 74;
        const int t = k & 255;
        const int ib = t >> 5, l = (t >> 3) & 3, j = t & 7;
        const uint16_t q16 = ld16u(b + 2 + (ib * 4 + l) * 2);
        const uint8_t sc_b = b[66 + ib];
        const uint32_t sc4 = (l < 2) ? (sc_b & 0xFu) : (sc_b >> 4);
        const float db = fp16_f32(ld16u(b)) * (0.5f + (float)sc4) * 0.25f;
        const uint64_t gval = gqtab::iq2xs_grid[q16 & 511u];
        const uint32_t sgn = ksigns_even8(q16 >> 9);
        const float mag = (float)((gval >> (8 * j)) & 0xFFu);
        return ((sgn >> j) & 1u) ? -db * mag : db * mag;
    } else if constexpr (FMT == FMT_G_IQ2_S) {
        const uint8_t* b = rp + (size_t)(k >> 8) * 82;
        const int t = k & 255;
        const int ib = t >> 5, l = (t >> 3) & 3, j = t & 7;
        const uint32_t idx = (uint32_t)b[2 + ib * 4 + l] | (((uint32_t)(b[66 + ib] >> (2 * l)) & 3u) << 8);
        const uint8_t sc_b = b[74 + ib];
        const uint32_t sc4 = (l < 2) ? (sc_b & 0xFu) : (sc_b >> 4);
        const float db = fp16_f32(ld16u(b)) * (0.5f + (float)sc4) * 0.25f;
        const uint64_t gval = gqtab::iq2s_grid[idx];
        const uint32_t sgn = b[34 + ib * 4 + l];
        const float mag = (float)((gval >> (8 * j)) & 0xFFu);
        return ((sgn >> j) & 1u) ? -db * mag : db * mag;
    } else if constexpr (FMT == FMT_G_IQ3_S) {
        const uint8_t* b = rp + (size_t)(k >> 8) * 110;
        const int t = k & 255;
        const int ib = t >> 5, l = (t >> 3) & 3, j = t & 7;
        const uint8_t qh_b = b[66 + ib];
        const uint32_t idx = (uint32_t)b[2 + ib * 8 + l * 2 + (j >> 2)] |
                             (((uint32_t)(qh_b >> (2 * l + (j >> 2))) & 1u) << 8);
        const uint32_t g32 = gqtab::iq3s_grid[idx];
        const uint32_t sgn = b[74 + ib * 4 + l];
        const uint8_t sc_b = b[106 + (ib >> 1)];
        const uint32_t sc4 = (ib & 1) ? (sc_b >> 4) : (sc_b & 0xFu);
        const float db = fp16_f32(ld16u(b)) * (float)(1 + 2 * (int)sc4);
        const float mag = (float)((g32 >> (8 * (j & 3))) & 0xFFu);
        return ((sgn >> j) & 1u) ? -db * mag : db * mag;
    } else if constexpr (FMT == FMT_G_IQ4_XS) {
        const uint8_t* b = rp + (size_t)(k >> 8) * 136;
        const int t = k & 255;
        const int ib = t >> 5, r = t & 31;
        const uint16_t sh = ld16u(b + 2);
        const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4);
        const float dl = fp16_f32(ld16u(b)) * (float)(ls - 32);
        const uint8_t qb = b[8 + ib * 16 + (r & 15)];
        const int nib = (r >= 16) ? (qb >> 4) : (qb & 0xFu);
        return dl * (float)gqtab::kvalues_iq4nl[nib];
    } else if constexpr (FMT == FMT_G_Q1_0) {
        const uint8_t* blk = rp + (size_t)(k >> 7) * 18u;
        const int t = k & 127;
        const float d = fp16_f32(ld16u(blk));
        const uint32_t bit = (blk[2 + (t >> 3)] >> (t & 7)) & 1u;
        return bit ? d : -d;
    } else {
        return 0.0f;
    }
}

// Fast 8-weight lane decoder for one 256-weight superblock (or 8 consecutive elements at k0 = s*256 + lane*8).
// Outputs 8 float32 weights in `w[0..7]` with exact per-block dequantization.
template <int FMT>
__device__ __forceinline__ void decode_8_f32(const uint8_t* __restrict__ rp, int sb_idx, int lane, float (&w)[8],
                                             const uint64_t* iq2_tab = nullptr, const uint32_t* iq3_tab = nullptr,
                                             const uint32_t* iq2_split = nullptr) {
    const int ib = lane >> 2;   // 0..7 (32-elem sub-block)
    const int l  = lane & 3;    // 0..3 (8-elem chunk within sub-block)
    if constexpr (FMT == FMT_G_BF16) {
        const uint8_t* p = rp + (size_t)(sb_idx * 256 + lane * 8) * 2;
        uint4 u;
        memcpy(&u, p, 16);
        w[0] = bf16_f32((uint16_t)(u.x & 0xFFFFu));
        w[1] = bf16_f32((uint16_t)(u.x >> 16));
        w[2] = bf16_f32((uint16_t)(u.y & 0xFFFFu));
        w[3] = bf16_f32((uint16_t)(u.y >> 16));
        w[4] = bf16_f32((uint16_t)(u.z & 0xFFFFu));
        w[5] = bf16_f32((uint16_t)(u.z >> 16));
        w[6] = bf16_f32((uint16_t)(u.w & 0xFFFFu));
        w[7] = bf16_f32((uint16_t)(u.w >> 16));
    } else if constexpr (FMT == FMT_G_F16) {
        const uint8_t* p = rp + (size_t)(sb_idx * 256 + lane * 8) * 2;
        uint4 u;
        memcpy(&u, p, 16);
        h2_unpack(u.x, w[0], w[1]);
        h2_unpack(u.y, w[2], w[3]);
        h2_unpack(u.z, w[4], w[5]);
        h2_unpack(u.w, w[6], w[7]);
    } else if constexpr (FMT == FMT_G_Q8_0) {
        const uint8_t* blk = rp + (size_t)(sb_idx * 8 + ib) * 34;
        const float d = fp16_f32(ld16u(blk));
        // Q8_0 rows have 34-byte blocks: the payload has only 2-byte alignment.
        uint2 packed;
        memcpy(&packed, blk + 2 + l * 8, sizeof(packed));
        const uint32_t q0 = packed.x, q1 = packed.y;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w[j]     = d * (float)(int8_t)((q0 >> (8 * j)) & 0xFFu);
            w[j + 4] = d * (float)(int8_t)((q1 >> (8 * j)) & 0xFFu);
        }
    } else if constexpr (FMT == FMT_G_Q4_K) {
        const uint8_t* b = rp + (size_t)sb_idx * 144;
        uint8_t sc, mn;
        q4k_sc_min(ib, b + 4, sc, mn);
        const float ds = fp16_f32(ld16u(b)) * (float)sc;
        const float dm = fp16_f32(ld16u(b + 2)) * (float)mn;
        const uint8_t* qs = b + 16 + ((ib >> 1) << 5) + l * 8;
        const uint32_t u0 = ld32u(qs);
        const uint32_t u1 = ld32u(qs + 4);
        const int sh = (ib & 1) ? 4 : 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q0 = (int)((u0 >> (8 * j + sh)) & 0xFu);
            const int q1 = (int)((u1 >> (8 * j + sh)) & 0xFu);
            w[j]     = fmaf(ds, (float)q0, -dm);
            w[j + 4] = fmaf(ds, (float)q1, -dm);
        }
    } else if constexpr (FMT == FMT_G_Q6_K) {
        const uint8_t* b = rp + (size_t)sb_idx * 210;
        const float d = fp16_f32(ld16u(b + 208));
        const int h128 = ib >> 2;     // 0 or 1
        const int qgrp = ib & 3;      // 0..3
        const int l0 = l * 8;         // 0, 8, 16, 24
        const int is = l >> 1;        // 0 for l=0,1 (0..15); 1 for l=2,3 (16..31)
        const uint8_t* ql = b + h128 * 64 + ((qgrp & 1) ? 32 : 0) + l0;
        const uint8_t* qh = b + 128 + h128 * 32 + l0;
        const int8_t sc = ((const int8_t*)(b + 192 + h128 * 8))[is + 2 * qgrp];
        const float eff = d * (float)sc;
        const int qh_sh = 2 * qgrp;
        const int ql_sh = (qgrp >= 2) ? 4 : 0;
        const uint32_t ql0 = ld32u(ql), ql1 = ld32u(ql + 4);
        const uint32_t qh0 = ld32u(qh), qh1 = ld32u(qh + 4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int lo0 = (int)((ql0 >> (8 * j + ql_sh)) & 0xFu);
            const int hi0 = (int)((qh0 >> (8 * j + qh_sh)) & 3u);
            const int lo1 = (int)((ql1 >> (8 * j + ql_sh)) & 0xFu);
            const int hi1 = (int)((qh1 >> (8 * j + qh_sh)) & 3u);
            w[j]     = eff * (float)((lo0 | (hi0 << 4)) - 32);
            w[j + 4] = eff * (float)((lo1 | (hi1 << 4)) - 32);
        }
    } else if constexpr (FMT == FMT_G_Q3_K) {
        const uint8_t* b = rp + (size_t)sb_idx * 110;
        const float d = fp16_f32(ld16u(b + 108));
        const int n128 = ib >> 2;
        const int j32 = ib & 3;
        const int l0 = l * 8;
        const int is = (ib << 1) | (l >> 1);  // 16-elem sub-block 0..15
        const float eff = d * (float)q3k_scale_at(b + 96, is);
        const uint8_t* qs = b + 32 + n128 * 32 + l0;
        const uint8_t* hm = b + l0;
        const int qsh = 2 * j32;
        const int hsh = 4 * n128 + j32;
        const uint32_t qs0 = ld32u(qs), qs1 = ld32u(qs + 4);
        const uint32_t hm0 = ld32u(hm), hm1 = ld32u(hm + 4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q2_0 = (int)((qs0 >> (8 * j + qsh)) & 3u);
            const int mb_0 = (int)((hm0 >> (8 * j + hsh)) & 1u);
            const int q2_1 = (int)((qs1 >> (8 * j + qsh)) & 3u);
            const int mb_1 = (int)((hm1 >> (8 * j + hsh)) & 1u);
            w[j]     = eff * (float)(q2_0 - (mb_0 ? 0 : 4));
            w[j + 4] = eff * (float)(q2_1 - (mb_1 ? 0 : 4));
        }
    } else if constexpr (FMT == FMT_G_IQ2_XXS) {
        const uint8_t* b = rp + (size_t)sb_idx * 66;
        const uint8_t* gidx = b + 2 + ib * 8;
        const uint32_t aux = ld32u(gidx + 4);
        const float db = fp16_f32(ld16u(b)) * (0.5f + (float)(aux >> 28)) * 0.25f;
        const int idx = gidx[l];
        const uint64_t gval = iq2_split ? 0 : (iq2_tab ? iq2_tab[idx] : gqtab::iq2xxs_grid[idx]);
        const uint32_t g0 = iq2_split ? iq2_split[idx] : (uint32_t)gval;
        const uint32_t g1 = iq2_split ? iq2_split[idx + 256] : (uint32_t)(gval >> 32);
        const uint32_t sgn = ksigns_even8(aux >> (7 * l));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float m0 = (float)((g0 >> (8 * j)) & 0xFFu);
            const float m1 = (float)((g1 >> (8 * j)) & 0xFFu);
            w[j]     = __uint_as_float(__float_as_uint(db) ^ ((sgn >> j) << 31)) * m0;
            w[j + 4] = __uint_as_float(__float_as_uint(db) ^ ((sgn >> (j + 4)) << 31)) * m1;
        }
    } else if constexpr (FMT == FMT_G_IQ3_XXS) {
        const uint8_t* b = rp + (size_t)sb_idx * 98;
        const uint32_t aux = ld32u(b + 66 + ib * 4);
        const float db = fp16_f32(ld16u(b)) * (0.5f + (float)(aux >> 28)) * 0.5f;
        const uint32_t sgn = ksigns_even8(aux >> (7 * l));
        const uint16_t qpair = ld16u(b + 2 + ib * 8 + l * 2);
        const uint32_t g0 = iq3_tab ? iq3_tab[qpair & 0xFFu] : gqtab::iq3xxs_grid[qpair & 0xFFu];
        const uint32_t g1 = iq3_tab ? iq3_tab[qpair >> 8]    : gqtab::iq3xxs_grid[qpair >> 8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float m0 = (float)((g0 >> (8 * j)) & 0xFFu);
            const float m1 = (float)((g1 >> (8 * j)) & 0xFFu);
            w[j]     = __uint_as_float(__float_as_uint(db) ^ ((sgn >> j) << 31)) * m0;
            w[j + 4] = __uint_as_float(__float_as_uint(db) ^ ((sgn >> (j + 4)) << 31)) * m1;
        }
    } else if constexpr (FMT == FMT_G_IQ2_XS) {
        const uint8_t* b = rp + (size_t)sb_idx * 74;
        const uint16_t q16 = ld16u(b + 2 + (ib * 4 + l) * 2);
        const uint8_t sc_b = b[66 + ib];
        const uint32_t sc4 = (l < 2) ? (sc_b & 0xFu) : (sc_b >> 4);
        const float db = fp16_f32(ld16u(b)) * (0.5f + (float)sc4) * 0.25f;
        const uint64_t gval = gqtab::iq2xs_grid[q16 & 511u];
        const uint32_t g0 = (uint32_t)gval, g1 = (uint32_t)(gval >> 32);
        const uint32_t sgn = ksigns_even8(q16 >> 9);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float m0 = (float)((g0 >> (8 * j)) & 0xFFu);
            const float m1 = (float)((g1 >> (8 * j)) & 0xFFu);
            w[j]     = __uint_as_float(__float_as_uint(db) ^ ((sgn >> j) << 31)) * m0;
            w[j + 4] = __uint_as_float(__float_as_uint(db) ^ ((sgn >> (j + 4)) << 31)) * m1;
        }
    } else if constexpr (FMT == FMT_G_IQ2_S) {
        const uint8_t* b = rp + (size_t)sb_idx * 82;
        const uint32_t idx = (uint32_t)b[2 + ib * 4 + l] | (((uint32_t)(b[66 + ib] >> (2 * l)) & 3u) << 8);
        const uint8_t sc_b = b[74 + ib];
        const uint32_t sc4 = (l < 2) ? (sc_b & 0xFu) : (sc_b >> 4);
        const float db = fp16_f32(ld16u(b)) * (0.5f + (float)sc4) * 0.25f;
        const uint64_t gval = gqtab::iq2s_grid[idx];
        const uint32_t g0 = (uint32_t)gval, g1 = (uint32_t)(gval >> 32);
        const uint32_t sgn = b[34 + ib * 4 + l];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float m0 = (float)((g0 >> (8 * j)) & 0xFFu);
            const float m1 = (float)((g1 >> (8 * j)) & 0xFFu);
            w[j]     = __uint_as_float(__float_as_uint(db) ^ ((sgn >> j) << 31)) * m0;
            w[j + 4] = __uint_as_float(__float_as_uint(db) ^ ((sgn >> (j + 4)) << 31)) * m1;
        }
    } else if constexpr (FMT == FMT_G_IQ3_S) {
        const uint8_t* b = rp + (size_t)sb_idx * 110;
        const uint8_t qh_b = b[66 + ib];
        const uint16_t qpair = ld16u(b + 2 + ib * 8 + l * 2);
        const uint32_t idx0 = (uint32_t)(qpair & 0xFFu) | (((uint32_t)(qh_b >> (2 * l)) & 1u) << 8);
        const uint32_t idx1 = (uint32_t)(qpair >> 8)    | (((uint32_t)(qh_b >> (2 * l + 1)) & 1u) << 8);
        const uint32_t g0 = gqtab::iq3s_grid[idx0];
        const uint32_t g1 = gqtab::iq3s_grid[idx1];
        const uint32_t sgn = b[74 + ib * 4 + l];
        const uint8_t sc_b = b[106 + (ib >> 1)];
        const uint32_t sc4 = (ib & 1) ? (sc_b >> 4) : (sc_b & 0xFu);
        const float db = fp16_f32(ld16u(b)) * (float)(1 + 2 * (int)sc4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float m0 = (float)((g0 >> (8 * j)) & 0xFFu);
            const float m1 = (float)((g1 >> (8 * j)) & 0xFFu);
            w[j]     = __uint_as_float(__float_as_uint(db) ^ ((sgn >> j) << 31)) * m0;
            w[j + 4] = __uint_as_float(__float_as_uint(db) ^ ((sgn >> (j + 4)) << 31)) * m1;
        }
    } else if constexpr (FMT == FMT_G_IQ4_XS) {
        const uint8_t* b = rp + (size_t)sb_idx * 136;
        const uint16_t sh = ld16u(b + 2);
        const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4);
        const float dl = fp16_f32(ld16u(b)) * (float)(ls - 32);
        const uint8_t* qs = b + 8 + ib * 16 + ((l & 1) * 8);
        const int hi = (l >= 2) ? 4 : 0;
        const uint32_t q0 = ld32u(qs), q1 = ld32u(qs + 4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w[j]     = dl * (float)gqtab::kvalues_iq4nl[(q0 >> (8 * j + hi)) & 0xFu];
            w[j + 4] = dl * (float)gqtab::kvalues_iq4nl[(q1 >> (8 * j + hi)) & 0xFu];
        }
    } else if constexpr (FMT == FMT_G_Q1_0) {
        const uint8_t* blk = rp + (size_t)(sb_idx * 2 + (lane >> 4)) * 18u;
        const float d = fp16_f32(ld16u(blk));
        const uint32_t bits = blk[2 + (lane & 15)];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            w[j] = ((bits >> j) & 1u) ? d : -d;
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = 0.0f;
    }
}

// =================================================================================================
// 1. Dense Linear GEMV (M <= 16, handles K multiple of 32 for Q8_0/BF16/F16 and K multiple of 256 for K/IQ)
// =================================================================================================
template <int FMT, int MT>
__global__ void __launch_bounds__(256) k_gguf_gemv(const uint8_t* __restrict__ W, int N, int K,
                                                    const __half* __restrict__ X, float* __restrict__ Y, int M) {
    __shared__ uint64_t s_iq2[FMT == FMT_G_IQ2_XXS ? 256 : 1];
    __shared__ uint32_t s_iq3[FMT == FMT_G_IQ3_XXS ? 256 : 1];
    if constexpr (FMT == FMT_G_IQ2_XXS) { s_iq2[threadIdx.x] = gqtab::iq2xxs_grid[threadIdx.x]; __syncthreads(); }
    if constexpr (FMT == FMT_G_IQ3_XXS) { s_iq3[threadIdx.x] = gqtab::iq3xxs_grid[threadIdx.x]; __syncthreads(); }
    const uint64_t* iq2p = (FMT == FMT_G_IQ2_XXS) ? s_iq2 : nullptr;
    const uint32_t* iq3p = (FMT == FMT_G_IQ3_XXS) ? s_iq3 : nullptr;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wave;
    if (row >= N) return;
    const size_t rb = gguf_row_bytes(FMT, K);
    const uint8_t* rp = W + (size_t)row * rb;

    for (int m0 = 0; m0 < M; m0 += MT) {
        float acc[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0.f;

        const int nsb = K >> 8;
        for (int s = 0; s < nsb; ++s) {
            float w[8];
            decode_8_f32<FMT>(rp, s, lane, w, iq2p, iq3p);
            const int k0 = s * 256 + lane * 8;
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m0 + m < M) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(X + (size_t)(m0 + m) * K + k0);
                    float x0, x1, x2, x3, x4, x5, x6, x7;
                    h2_unpack(xv.x, x0, x1);
                    h2_unpack(xv.y, x2, x3);
                    h2_unpack(xv.z, x4, x5);
                    h2_unpack(xv.w, x6, x7);
                    acc[m] += w[0] * x0 + w[1] * x1 + w[2] * x2 + w[3] * x3 +
                              w[4] * x4 + w[5] * x5 + w[6] * x6 + w[7] * x7;
                }
            }
        }
        // Tail when K is not a multiple of 256 (e.g. K=128 for indexer/DFly2.1 out_proj, K=192 for attn_k_b).
        const int rem0 = nsb * 256;
        if (rem0 < K) {
            for (int k = rem0 + lane; k < K; k += 32) {
                const float wv = decode_elem<FMT>(rp, k);
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m0 + m < M) acc[m] += wv * __half2float(X[(size_t)(m0 + m) * K + k]);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = acc[m];
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor(v, off);
            if (lane == 0 && m0 + m < M) Y[(size_t)(m0 + m) * N + row] = v;
        }
    }
}

// =================================================================================================
// 2. Dense Linear Prefill GEMM (M > 16): Strict Per-Architecture Paths
//    - RDNA4  (gfx120x): native gfx12 Wave32 WMMA 16x16x16 (BF16-safe FP16 clamp)
//    - RDNA3  (gfx110x) & RDNA3.5 (gfx115x): native gfx11 Wave32 WMMA 16x16x16
//    - RDNA2  (gfx103x) & generic: Wave32 fdot2 LDS-tiled 64x64 GEMM (ZERO WMMA instructions)
// =================================================================================================

// Wave32 fdot2 LDS-tiled GEMM (RDNA2 gfx103x + non-WMMA AMD + CUDA fallback): 64x64 output tile, BK=32 (16 half2 pairs), 256 threads (4x4 per thread).
template <int FMT>
__global__ void __launch_bounds__(256) k_gguf_gemm_fdot2(const uint8_t* __restrict__ W, int N, int K,
                                                          const __half* __restrict__ X, float* __restrict__ Y, int M) {
    __shared__ uint32_t As[16][65];
    __shared__ uint32_t Bs[16][65];
    __shared__ uint64_t s_iq2[FMT == FMT_G_IQ2_XXS ? 256 : 1];
    __shared__ uint32_t s_iq3[FMT == FMT_G_IQ3_XXS ? 256 : 1];
    if constexpr (FMT == FMT_G_IQ2_XXS) { s_iq2[threadIdx.x] = gqtab::iq2xxs_grid[threadIdx.x]; __syncthreads(); }
    if constexpr (FMT == FMT_G_IQ3_XXS) { s_iq3[threadIdx.x] = gqtab::iq3xxs_grid[threadIdx.x]; __syncthreads(); }
    const uint64_t* iq2p = (FMT == FMT_G_IQ2_XXS) ? s_iq2 : nullptr;
    const uint32_t* iq3p = (FMT == FMT_G_IQ3_XXS) ? s_iq3 : nullptr;
    const int tid = threadIdx.x;
    const int m0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
    const int ty = tid >> 4, tx = tid & 15;
    const size_t rb = gguf_row_bytes(FMT, K);

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;

    const int lr = tid >> 2;       // 0..63 row inside 64-row tile
    const int lk = (tid & 3) * 8;  // 0, 8, 16, 24 inside BK=32
    const bool am = (m0 + lr) < M;
    const bool bn = (n0 + lr) < N;
    const __half* xp = X + (size_t)(m0 + lr) * K;
    const uint8_t* wp = W + (size_t)(n0 + lr) * rb;

    for (int k0 = 0; k0 < K; k0 += 32) {
        uint4 ua = make_uint4(0u, 0u, 0u, 0u);
        uint4 ub = make_uint4(0u, 0u, 0u, 0u);
        if (am && k0 + lk < K) {
            if (k0 + lk + 8 <= K) {
                ua = *reinterpret_cast<const uint4*>(xp + k0 + lk);
            } else {
                float f[8] = {};
                for (int e = 0; e < 8 && k0 + lk + e < K; ++e) f[e] = __half2float(xp[k0 + lk + e]);
                ua.x = h2_pack(f[0], f[1]); ua.y = h2_pack(f[2], f[3]);
                ua.z = h2_pack(f[4], f[5]); ua.w = h2_pack(f[6], f[7]);
            }
        }
        if (bn && k0 + lk < K) {
            float wf[8];
            if (k0 + lk + 8 <= K && ((FMT == FMT_G_BF16 || FMT == FMT_G_F16 || FMT == FMT_G_Q8_0) || ((k0 & ~255) + 256 <= K))) {
                decode_8_f32<FMT>(wp, k0 >> 8, ((k0 & 255) + lk) >> 3, wf, iq2p, iq3p);
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) wf[e] = (k0 + lk + e < K) ? decode_elem<FMT>(wp, k0 + lk + e) : 0.f;
            }
            ub.x = h2_pack(clamp_fp16_safe(wf[0]), clamp_fp16_safe(wf[1]));
            ub.y = h2_pack(clamp_fp16_safe(wf[2]), clamp_fp16_safe(wf[3]));
            ub.z = h2_pack(clamp_fp16_safe(wf[4]), clamp_fp16_safe(wf[5]));
            ub.w = h2_pack(clamp_fp16_safe(wf[6]), clamp_fp16_safe(wf[7]));
        }
        const int kk0 = lk >> 1;  // 0, 4, 8, 12
        As[kk0 + 0][lr] = ua.x; As[kk0 + 1][lr] = ua.y; As[kk0 + 2][lr] = ua.z; As[kk0 + 3][lr] = ua.w;
        Bs[kk0 + 0][lr] = ub.x; Bs[kk0 + 1][lr] = ub.y; Bs[kk0 + 2][lr] = ub.z; Bs[kk0 + 3][lr] = ub.w;
        hy4_sync_lds();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            uint32_t a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = As[kk][ty * 4 + i];
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = Bs[kk][tx + 16 * j];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = h2_dot_f32(a[i], b[j], acc[i][j]);
        }
        hy4_sync_lds();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m0 + ty * 4 + i;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tx + 16 * j;
            if (n < N) Y[(size_t)m * N + n] = acc[i][j];
        }
    }
}

#if !HY4_CUDA
using wmma_h8  = _Float16 __attribute__((ext_vector_type(8)));
using wmma_h16 = _Float16 __attribute__((ext_vector_type(16)));
using wmma_f8  = float __attribute__((ext_vector_type(8)));

// RDNA4 (gfx120x) native WMMA 16x16x16 GEMM: 64x64 tile, BK=32, 8 waves (2x4), 256 threads.
template <int FMT>
__global__ void __launch_bounds__(256) k_gguf_gemm_wmma_g12(const uint8_t* __restrict__ W, int N, int K,
                                                             const __half* __restrict__ X, float* __restrict__ Y, int M) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int ST = 40;  // 32 + 8 bank-conflict pad (16-byte aligned)
    __shared__ __align__(16) _Float16 Xs[64][ST];
    __shared__ __align__(16) _Float16 Ws[64][ST];
    __shared__ uint64_t s_iq2[FMT == FMT_G_IQ2_XXS ? 256 : 1];
    __shared__ uint32_t s_iq3[FMT == FMT_G_IQ3_XXS ? 256 : 1];
    if constexpr (FMT == FMT_G_IQ2_XXS) { s_iq2[threadIdx.x] = gqtab::iq2xxs_grid[threadIdx.x]; __syncthreads(); }
    if constexpr (FMT == FMT_G_IQ3_XXS) { s_iq3[threadIdx.x] = gqtab::iq3xxs_grid[threadIdx.x]; __syncthreads(); }
    const uint64_t* iq2p = (FMT == FMT_G_IQ2_XXS) ? s_iq2 : nullptr;
    const uint32_t* iq3p = (FMT == FMT_G_IQ3_XXS) ? s_iq3 : nullptr;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int wm = warp >> 2, wn = warp & 3;  // 2x4 waves -> each wave does 2x1 tiles of 16x16 (32x16)
    const int m0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
    const size_t rb = gguf_row_bytes(FMT, K);

    wmma_f8 acc[2];
    acc[0] = wmma_f8{0, 0, 0, 0, 0, 0, 0, 0};
    acc[1] = wmma_f8{0, 0, 0, 0, 0, 0, 0, 0};

    const int lr = tid >> 2, lk = (tid & 3) * 8;
    const bool am = (m0 + lr) < M, bn = (n0 + lr) < N;
    const __half* xp = X + (size_t)(m0 + lr) * K;
    const uint8_t* wp = W + (size_t)(n0 + lr) * rb;

    for (int k0 = 0; k0 < K; k0 += 32) {
        if (am && k0 + lk + 8 <= K) {
            *reinterpret_cast<uint4*>(&Xs[lr][lk]) = *reinterpret_cast<const uint4*>(xp + k0 + lk);
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) Xs[lr][lk + e] = (am && k0 + lk + e < K) ? (_Float16)__half2float(xp[k0 + lk + e]) : (_Float16)0.0f;
        }
        if (bn && k0 + lk < K) {
            float wf[8];
            if (k0 + lk + 8 <= K && ((FMT == FMT_G_BF16 || FMT == FMT_G_F16 || FMT == FMT_G_Q8_0) || ((k0 & ~255) + 256 <= K))) {
                decode_8_f32<FMT>(wp, k0 >> 8, ((k0 & 255) + lk) >> 3, wf, iq2p, iq3p);
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) wf[e] = (k0 + lk + e < K) ? decode_elem<FMT>(wp, k0 + lk + e) : 0.f;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) Ws[lr][lk + e] = (_Float16)clamp_fp16_safe(wf[e]);
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) Ws[lr][lk + e] = (_Float16)0.0f;
        }
        hy4_sync_lds();
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const wmma_h8 bf = *reinterpret_cast<const wmma_h8*>(&Ws[wn * 16 + l16][kk * 16 + hi * 8]);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const wmma_h8 af = *reinterpret_cast<const wmma_h8*>(&Xs[wm * 32 + i * 16 + l16][kk * 16 + hi * 8]);
                acc[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, acc[i]);
            }
        }
        hy4_sync_lds();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int col = n0 + wn * 16 + l16;
        if (col >= N) continue;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int row = m0 + wm * 32 + i * 16 + 8 * hi + q;
            if (row < M) Y[(size_t)row * N + col] = acc[i][q];
        }
    }
#else
    (void)W; (void)N; (void)K; (void)X; (void)Y; (void)M;
#endif
}

// RDNA3 (gfx110x) & RDNA3.5 (gfx115x Strix Halo) native WMMA 16x16x16 GEMM: 64x64 tile, BK=32, 8 waves (2x4), 256 threads.
template <int FMT>
__global__ void __launch_bounds__(256) k_gguf_gemm_wmma_g11(const uint8_t* __restrict__ W, int N, int K,
                                                             const __half* __restrict__ X, float* __restrict__ Y, int M) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
    constexpr int ST = 40;
    __shared__ __align__(16) _Float16 Xs[64][ST];
    __shared__ __align__(16) _Float16 Ws[64][ST];
    __shared__ uint64_t s_iq2[FMT == FMT_G_IQ2_XXS ? 256 : 1];
    __shared__ uint32_t s_iq3[FMT == FMT_G_IQ3_XXS ? 256 : 1];
    if constexpr (FMT == FMT_G_IQ2_XXS) { s_iq2[threadIdx.x] = gqtab::iq2xxs_grid[threadIdx.x]; __syncthreads(); }
    if constexpr (FMT == FMT_G_IQ3_XXS) { s_iq3[threadIdx.x] = gqtab::iq3xxs_grid[threadIdx.x]; __syncthreads(); }
    const uint64_t* iq2p = (FMT == FMT_G_IQ2_XXS) ? s_iq2 : nullptr;
    const uint32_t* iq3p = (FMT == FMT_G_IQ3_XXS) ? s_iq3 : nullptr;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int wm = warp >> 2, wn = warp & 3;
    const int m0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
    const size_t rb = gguf_row_bytes(FMT, K);

    wmma_f8 acc[2];
    acc[0] = wmma_f8{0, 0, 0, 0, 0, 0, 0, 0};
    acc[1] = wmma_f8{0, 0, 0, 0, 0, 0, 0, 0};

    const int lr = tid >> 2, lk = (tid & 3) * 8;
    const bool am = (m0 + lr) < M, bn = (n0 + lr) < N;
    const __half* xp = X + (size_t)(m0 + lr) * K;
    const uint8_t* wp = W + (size_t)(n0 + lr) * rb;

    for (int k0 = 0; k0 < K; k0 += 32) {
        if (am && k0 + lk + 8 <= K) {
            *reinterpret_cast<uint4*>(&Xs[lr][lk]) = *reinterpret_cast<const uint4*>(xp + k0 + lk);
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) Xs[lr][lk + e] = (am && k0 + lk + e < K) ? (_Float16)__half2float(xp[k0 + lk + e]) : (_Float16)0.0f;
        }
        if (bn && k0 + lk < K) {
            float wf[8];
            if (k0 + lk + 8 <= K && ((FMT == FMT_G_BF16 || FMT == FMT_G_F16 || FMT == FMT_G_Q8_0) || ((k0 & ~255) + 256 <= K))) {
                decode_8_f32<FMT>(wp, k0 >> 8, ((k0 & 255) + lk) >> 3, wf, iq2p, iq3p);
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) wf[e] = (k0 + lk + e < K) ? decode_elem<FMT>(wp, k0 + lk + e) : 0.f;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) Ws[lr][lk + e] = (_Float16)clamp_fp16_safe(wf[e]);
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) Ws[lr][lk + e] = (_Float16)0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const wmma_h16 bf = *reinterpret_cast<const wmma_h16*>(&Ws[wn * 16 + l16][kk * 16]);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const wmma_h16 af = *reinterpret_cast<const wmma_h16*>(&Xs[wm * 32 + i * 16 + l16][kk * 16]);
                acc[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc[i]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int col = n0 + wn * 16 + l16;
        if (col >= N) continue;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int row = m0 + wm * 32 + i * 16 + 2 * q + hi;
            if (row < M) Y[(size_t)row * N + col] = acc[i][q];
        }
    }
#else
    (void)W; (void)N; (void)K; (void)X; (void)Y; (void)M;
#endif
}
#endif  // !HY4_CUDA && HY4_MMA

#if !HY4_CUDA
template<int FMT>
__global__ void k_gguf_dequant_f16(const uint8_t* W, uint4* dst, int K, int vectors) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= vectors) return;
    const int row = i / (K / 8), k8 = i - row * (K / 8);
    float w[8];
    decode_8_f32<FMT>(W + (size_t)row * gguf_row_bytes(FMT, K), k8 >> 5, k8 & 31, w);
    uint4 v;
    _Float16 h[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) h[j] = (_Float16)clamp_fp16_safe(w[j]);
    memcpy(&v, h, sizeof(v));
    dst[i] = v;
}

// 4x2 waves, each accumulating 32x32. Prefetch the next K panel into registers
// before consuming the current LDS tile. K is a multiple of 32.
__global__ void __launch_bounds__(256) k_gemm_f16_wmma_g11(
    const __half* X, const __half* W, float* Y, int M, int N, int K) {
#if defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
    __shared__ __align__(16) uint4 panel[192][5]; // 128 X rows + 64 W rows, padded
    const int tid = threadIdx.x, wave = tid >> 5, l = tid & 15, hi = (tid >> 4) & 1;
    const int m0 = blockIdx.y * 128, n0 = blockIdx.x * 64;
    const int r = tid >> 2, v = tid & 3;
    auto load = [&](const __half* src, int row, int rows, int k) {
        return row < rows ? *reinterpret_cast<const uint4*>(src + (size_t)row * K + k + v * 8)
                          : make_uint4(0, 0, 0, 0);
    };
    auto frag = [&](int row, int kk) {
        wmma_h16 f;
        memcpy(&f, &panel[row][kk * 2], sizeof(f));
        return f;
    };
    uint4 a = load(X, m0 + r, M, 0), b = load(X, m0 + r + 64, M, 0), c = load(W, n0 + r, N, 0);
    wmma_f8 acc[2][2] = {};
    for (int k = 0; k < K; k += 32) {
        if (k) __syncthreads();
        panel[r][v] = a;
        panel[r + 64][v] = b;
        panel[r + 128][v] = c;
        __syncthreads();
        if (k + 32 < K) {
            a = load(X, m0 + r, M, k + 32);
            b = load(X, m0 + r + 64, M, k + 32);
            c = load(W, n0 + r, N, k + 32);
        }
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const auto x = frag((wave >> 1) * 32 + i * 16 + l, kk);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const auto w = frag(128 + (wave & 1) * 32 + j * 16 + l, kk);
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x, w, acc[i][j]);
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int m = m0 + (wave >> 1) * 32 + i * 16 + q * 2 + hi;
                const int n = n0 + (wave & 1) * 32 + j * 16 + l;
                if (m < M && n < N) Y[(size_t)m * N + n] = acc[i][j][q];
            }
#endif
}
#endif

template <int FMT>
inline void launch_gguf_linear_t(hipStream_t s, const void* W, int N, int K, const __half* X, float* Y, int M, __half* scratch) {
    const HipArch arch = hip_device_arch();
#if !HY4_CUDA
    if (scratch && arch == HipArch::Rdna35) {
        const int vectors = N * K / 8;
        hipLaunchKernelGGL((k_gguf_dequant_f16<FMT>), dim3((vectors + 255) / 256), dim3(256), 0, s,
                           (const uint8_t*)W, (uint4*)scratch, K, vectors);
        hipLaunchKernelGGL(k_gemm_f16_wmma_g11, dim3((N + 63) / 64, (M + 127) / 128), dim3(256), 0, s,
                           X, scratch, Y, M, N, K);
        return;
    }
#endif
    const ArchTuning tun = arch_tuning(arch);
    if (M <= tun.gemv_max_m && M <= 16) {
        dim3 grid((N + 7) / 8);
        if (M <= 1)      hipLaunchKernelGGL((k_gguf_gemv<FMT, 1>), grid, dim3(256), 0, s, (const uint8_t*)W, N, K, X, Y, M);
        else if (M <= 2) hipLaunchKernelGGL((k_gguf_gemv<FMT, 2>), grid, dim3(256), 0, s, (const uint8_t*)W, N, K, X, Y, M);
        else if (M <= 4) hipLaunchKernelGGL((k_gguf_gemv<FMT, 4>), grid, dim3(256), 0, s, (const uint8_t*)W, N, K, X, Y, M);
        else if (M <= 8) hipLaunchKernelGGL((k_gguf_gemv<FMT, 8>), grid, dim3(256), 0, s, (const uint8_t*)W, N, K, X, Y, M);
        else             hipLaunchKernelGGL((k_gguf_gemv<FMT, 16>), grid, dim3(256), 0, s, (const uint8_t*)W, N, K, X, Y, M);
        return;
    }
    dim3 grid((N + 63) / 64, (M + 63) / 64);
#if !HY4_CUDA
    if (tun.use_wmma_g12) {
        hipLaunchKernelGGL((k_gguf_gemm_wmma_g12<FMT>), grid, dim3(256), 0, s, (const uint8_t*)W, N, K, X, Y, M);
        return;
    }
    if (tun.use_wmma_g11) {
        hipLaunchKernelGGL((k_gguf_gemm_wmma_g11<FMT>), grid, dim3(256), 0, s, (const uint8_t*)W, N, K, X, Y, M);
        return;
    }
#endif
    hipLaunchKernelGGL((k_gguf_gemm_fdot2<FMT>), grid, dim3(256), 0, s, (const uint8_t*)W, N, K, X, Y, M);
}

// F32 weights with fp16 activations (e.g. GGUF blk.{L}.indexer.proj.weight [16, 3072] F32)
template <int MT>
__global__ void __launch_bounds__(256) k_gguf_gemm_f32_h(const float* __restrict__ W, int N, int K,
                                                            const __half* __restrict__ X, float* __restrict__ Y, int M) {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wave;
    if (row >= N) return;
    const float* wp = W + (size_t)row * K;
    for (int m0 = blockIdx.y * MT; m0 < M; m0 += gridDim.y * MT) {
        float acc[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0.f;
        for (int k = lane; k < K; k += 32) {
            const float w = wp[k];
#pragma unroll
            for (int m = 0; m < MT; ++m)
                if (m0 + m < M) acc[m] += w * __half2float(X[(size_t)(m0 + m) * K + k]);
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = acc[m];
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor(v, o);
            if (lane == 0 && m0 + m < M) Y[(size_t)(m0 + m) * N + row] = v;
        }
    }
}

inline void linear_h_gguf(hipStream_t s, int fmt, const void* W, int N, int K, const __half* X, float* Y, int M, __half* scratch = nullptr) {
    if (fmt == 101) {  // FMT_F32
        dim3 grid((N + 7) / 8, M > 16 ? std::min(65535, (M + 7) / 8) : 1);
        if (M <= 1)      hipLaunchKernelGGL((k_gguf_gemm_f32_h<1>), grid, dim3(256), 0, s, (const float*)W, N, K, X, Y, M);
        else if (M <= 4) hipLaunchKernelGGL((k_gguf_gemm_f32_h<4>), grid, dim3(256), 0, s, (const float*)W, N, K, X, Y, M);
        else             hipLaunchKernelGGL((k_gguf_gemm_f32_h<8>), grid, dim3(256), 0, s, (const float*)W, N, K, X, Y, M);
        return;
    }
    switch (fmt) {
        case FMT_G_Q3_K:    launch_gguf_linear_t<FMT_G_Q3_K>(s, W, N, K, X, Y, M, scratch); break;
        case FMT_G_Q4_K:    launch_gguf_linear_t<FMT_G_Q4_K>(s, W, N, K, X, Y, M, scratch); break;
        case FMT_G_Q6_K:    launch_gguf_linear_t<FMT_G_Q6_K>(s, W, N, K, X, Y, M, scratch); break;
        case FMT_G_IQ2_XXS: launch_gguf_linear_t<FMT_G_IQ2_XXS>(s, W, N, K, X, Y, M, scratch); break;
        case FMT_G_IQ2_XS:  launch_gguf_linear_t<FMT_G_IQ2_XS>(s, W, N, K, X, Y, M, scratch); break;
        case FMT_G_IQ3_XXS: launch_gguf_linear_t<FMT_G_IQ3_XXS>(s, W, N, K, X, Y, M, scratch); break;
        case FMT_G_IQ3_S:   launch_gguf_linear_t<FMT_G_IQ3_S>(s, W, N, K, X, Y, M, scratch); break;
        case FMT_G_IQ2_S:   launch_gguf_linear_t<FMT_G_IQ2_S>(s, W, N, K, X, Y, M, scratch); break;
        case FMT_G_IQ4_XS:  launch_gguf_linear_t<FMT_G_IQ4_XS>(s, W, N, K, X, Y, M, scratch); break;
        case FMT_G_Q8_0:    launch_gguf_linear_t<FMT_G_Q8_0>(s, W, N, K, X, Y, M, scratch); break;
        case FMT_G_BF16:    launch_gguf_linear_t<FMT_G_BF16>(s, W, N, K, X, Y, M, scratch); break;
        case FMT_G_F16:     launch_gguf_linear_t<FMT_G_F16>(s, W, N, K, X, Y, M, scratch); break;
        case FMT_G_Q1_0:    launch_gguf_linear_t<FMT_G_Q1_0>(s, W, N, K, X, Y, M, scratch); break;
        default:
            fprintf(stderr, "linear_h_gguf: unsupported fmt %d\n", fmt);
            exit(2);
    }
}

// =================================================================================================
// 3. Embeddings (4-stream iHC & 1-stream DFly2.1/MTP) for Q8_0 / BF16 / F16
// =================================================================================================
template <int FMT, int STREAMS>
__global__ void k_embed_gguf(const uint8_t* __restrict__ W, int K, const int32_t* __restrict__ ids, float* __restrict__ out, int T) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int64_t id = ids[t];
    const size_t rb = gguf_row_bytes(FMT, K);
    const uint8_t* rp = W + (size_t)id * rb;
    for (int d = threadIdx.x; d < K; d += blockDim.x) {
        const float v = decode_elem<FMT>(rp, d);
#pragma unroll
        for (int h = 0; h < STREAMS; ++h) out[((size_t)t * STREAMS + h) * K + d] = v;
    }
}

inline void embed_hc_gguf(hipStream_t s, int fmt, const void* W, const int32_t* ids, float* x, int T, int K = 3072) {
    switch (fmt) {
        case FMT_G_Q8_0: hipLaunchKernelGGL((k_embed_gguf<FMT_G_Q8_0, 4>), dim3(T), dim3(256), 0, s, (const uint8_t*)W, K, ids, x, T); break;
        case FMT_G_BF16: hipLaunchKernelGGL((k_embed_gguf<FMT_G_BF16, 4>), dim3(T), dim3(256), 0, s, (const uint8_t*)W, K, ids, x, T); break;
        case FMT_G_F16:  hipLaunchKernelGGL((k_embed_gguf<FMT_G_F16,  4>), dim3(T), dim3(256), 0, s, (const uint8_t*)W, K, ids, x, T); break;
        default: fprintf(stderr, "embed_hc_gguf: unsupported fmt %d\n", fmt); exit(2);
    }
}

inline void embed_rows_gguf(hipStream_t s, int fmt, const void* W, int K, const int32_t* ids, float* out, int T) {
    switch (fmt) {
        case FMT_G_Q8_0: hipLaunchKernelGGL((k_embed_gguf<FMT_G_Q8_0, 1>), dim3(T), dim3(256), 0, s, (const uint8_t*)W, K, ids, out, T); break;
        case FMT_G_BF16: hipLaunchKernelGGL((k_embed_gguf<FMT_G_BF16, 1>), dim3(T), dim3(256), 0, s, (const uint8_t*)W, K, ids, out, T); break;
        case FMT_G_F16:  hipLaunchKernelGGL((k_embed_gguf<FMT_G_F16,  1>), dim3(T), dim3(256), 0, s, (const uint8_t*)W, K, ids, out, T); break;
        default: fprintf(stderr, "embed_rows_gguf: unsupported fmt %d\n", fmt); exit(2);
    }
}

// =================================================================================================
// 4. GGUF MLA attn_k_b ([NH][512][192]) & attn_v_b ([NH][256][512]) Decode & Prefill Dequant
// =================================================================================================
template <int FMT>
__global__ void __launch_bounds__(256) k_dequant_gguf_kb(const uint8_t* __restrict__ Wkb, __half* __restrict__ wk_out, int NH, bool transpose_to_nope_major) {
    // Wkb: [NH][512][192] (row = c in 0..511, col = i in 0..191).
    // On HIP, mla_prep_q_t expects [NH][512][192] (transpose_to_nope_major=false).
    // On CUDA, mla_prep_q expects [NH][192][512] (transpose_to_nope_major=true).
    const int r = blockIdx.x;  // h*512 + c
    const int h = r >> 9, c = r & 511;
    const size_t rb = gguf_row_bytes(FMT, 192);
    const uint8_t* rp = Wkb + (size_t)r * rb;
    for (int i = threadIdx.x; i < 192; i += blockDim.x) {
        const __half v = __float2half(clamp_fp16_safe(decode_elem<FMT>(rp, i)));
        if (transpose_to_nope_major) wk_out[((size_t)h * 192 + i) * 512 + c] = v;
        else wk_out[((size_t)h * 512 + c) * 192 + i] = v;
    }
}

template <int FMT>
__global__ void __launch_bounds__(256) k_dequant_gguf_vb(const uint8_t* __restrict__ Wvb, __half* __restrict__ wv_out, int NH) {
    // Wvb: [NH][256][512] -> wv_out [NH][256][512] FP16.
    const int r = blockIdx.x;  // h*256 + j
    const size_t rb = gguf_row_bytes(FMT, 512);
    const uint8_t* rp = Wvb + (size_t)r * rb;
    __half* dst = wv_out + (size_t)r * 512;
    for (int c = threadIdx.x; c < 512; c += blockDim.x) {
        dst[c] = __float2half(clamp_fp16_safe(decode_elem<FMT>(rp, c)));
    }
}

inline void dequant_gguf_kvb(hipStream_t s, int kb_fmt, const void* Wkb, int vb_fmt, const void* Wvb,
                              __half* wk_layer, __half* wv_layer, int NH, bool transpose_k) {
    switch (kb_fmt) {
        case FMT_G_Q8_0: hipLaunchKernelGGL((k_dequant_gguf_kb<FMT_G_Q8_0>), dim3(NH * 512), dim3(192), 0, s, (const uint8_t*)Wkb, wk_layer, NH, transpose_k); break;
        case FMT_G_BF16: hipLaunchKernelGGL((k_dequant_gguf_kb<FMT_G_BF16>), dim3(NH * 512), dim3(192), 0, s, (const uint8_t*)Wkb, wk_layer, NH, transpose_k); break;
        case FMT_G_F16:  hipLaunchKernelGGL((k_dequant_gguf_kb<FMT_G_F16>),  dim3(NH * 512), dim3(192), 0, s, (const uint8_t*)Wkb, wk_layer, NH, transpose_k); break;
        default: fprintf(stderr, "dequant_gguf_kvb kb_fmt=%d\n", kb_fmt); exit(2);
    }
    switch (vb_fmt) {
        case FMT_G_Q3_K: hipLaunchKernelGGL((k_dequant_gguf_vb<FMT_G_Q3_K>), dim3(NH * 256), dim3(256), 0, s, (const uint8_t*)Wvb, wv_layer, NH); break;
        case FMT_G_Q4_K: hipLaunchKernelGGL((k_dequant_gguf_vb<FMT_G_Q4_K>), dim3(NH * 256), dim3(256), 0, s, (const uint8_t*)Wvb, wv_layer, NH); break;
        case FMT_G_Q6_K: hipLaunchKernelGGL((k_dequant_gguf_vb<FMT_G_Q6_K>), dim3(NH * 256), dim3(256), 0, s, (const uint8_t*)Wvb, wv_layer, NH); break;
        case FMT_G_Q8_0: hipLaunchKernelGGL((k_dequant_gguf_vb<FMT_G_Q8_0>), dim3(NH * 256), dim3(256), 0, s, (const uint8_t*)Wvb, wv_layer, NH); break;
        case FMT_G_BF16: hipLaunchKernelGGL((k_dequant_gguf_vb<FMT_G_BF16>), dim3(NH * 256), dim3(256), 0, s, (const uint8_t*)Wvb, wv_layer, NH); break;
        case FMT_G_F16:  hipLaunchKernelGGL((k_dequant_gguf_vb<FMT_G_F16>),  dim3(NH * 256), dim3(256), 0, s, (const uint8_t*)Wvb, wv_layer, NH); break;
        default: fprintf(stderr, "dequant_gguf_kvb vb_fmt=%d\n", vb_fmt); exit(2);
    }
}

__device__ __forceinline__ void gq_rope_pair(float x0, float x1, int pos, int i, float theta, float& o0, float& o1) {
    const float freq = 1.0f / powf(theta, (float)(2 * i) / 64.0f);
    const float ang = (float)pos * freq;
    float sn, cs;
    sincosf(ang, &sn, &cs);
    o0 = x0 * cs - x1 * sn;
    o1 = x0 * sn + x1 * cs;
}

// Decode Q-absorb + RoPE reading GGUF attn_k_b ([NH][512][192]) directly (grid: (NH, 32), block: 256 -> 8 waves x 2 latent cols = 16 cols/block).
template <int FMT, int MT>
__global__ void __launch_bounds__(256) k_mla_prep_q_dec_gguf(const uint8_t* __restrict__ Wkb, const float* __restrict__ q_b,
                                                              __half* __restrict__ qa, int M, int NH, int p0, float theta,
                                                              int tp_n, uint8_t tp_d0, uint8_t tp_d1, uint8_t tp_d2, uint8_t tp_d3,
                                                              uint8_t tp_d4, uint8_t tp_d5, uint8_t tp_d6, uint8_t tp_d7,
                                                              const int* __restrict__ p0_dev) {
    const int h = blockIdx.x, cb = blockIdx.y;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    __shared__ float qs[MT][192];
    for (int idx = tid; idx < MT * 192; idx += 256) {
        const int m = idx / 192, i = idx - m * 192;
        qs[m][i] = (m < M) ? q_b[((size_t)m * NH + h) * 256 + i] : 0.f;
    }
    // Stage both rows alongside Q. One barrier, no LDS reuse between rows.
    __shared__ float weights[2][8][192];
    const size_t rb = gguf_row_bytes(FMT, 192);
    const int c0 = cb * 16 + wave * 2;
    if (lane < 24) {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const uint8_t* rp = Wkb + ((size_t)h * 512 + c0 + rr) * rb;
            float w[8];
            decode_8_f32<FMT>(rp, 0, lane, w);
#pragma unroll
            for (int j = 0; j < 8; ++j) weights[rr][wave][lane * 8 + j] = w[j];
        }
    }
    __syncthreads();
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int c = c0 + rr;
        float acc[MT] = {};
        for (int i = lane; i < 192; i += 32) {
            const float wv = weights[rr][wave][i];
#pragma unroll
            for (int m = 0; m < MT; ++m) acc[m] += wv * qs[m][i];
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = acc[m];
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor(v, o);
            if (lane == 0 && m < M) qa[((size_t)m * NH + h) * 576 + c] = __float2half(v);
        }
    }
    if (cb != 0) return;
    const int p0_use = p0_dev ? *p0_dev : p0;
    const uint8_t tpd[8] = {tp_d0, tp_d1, tp_d2, tp_d3, tp_d4, tp_d5, tp_d6, tp_d7};
    for (int idx = tid; idx < MT * 32; idx += 256) {
        const int m = idx >> 5, i = idx & 31;
        if (m >= M) continue;
        const float* qp = q_b + ((size_t)m * NH + h) * 256 + 192 + 2 * i;
        const int rpos = (tp_n > 0) ? (p0_use + (int)tpd[m & 7]) : (p0_use + m);
        float o0, o1;
        gq_rope_pair(qp[0], qp[1], rpos, i, theta, o0, o1);
        *reinterpret_cast<__half2*>(qa + ((size_t)m * NH + h) * 576 + 512 + 2 * i) = __floats2half2_rn(o0, o1);
    }
}

// Decode V-up + sigmoid(gate) reading GGUF attn_v_b ([NH][256][512]) directly (grid: (NH, 16), block: 256 -> 8 waves x 2 rows).
template <int FMT, int MT>
__global__ void __launch_bounds__(256) k_mla_vup_dec_gguf(const uint8_t* __restrict__ Wvb, const __half* __restrict__ ctx,
                                                           const float* __restrict__ gate, __half* __restrict__ o, int M, int NH) {
    const int h = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int j0 = (blockIdx.y * 8 + wave) * 2;
    const size_t rb = gguf_row_bytes(FMT, 512);
    float wv[2][2][8];
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const uint8_t* rp = Wvb + ((size_t)h * 256 + j0 + rr) * rb;
#pragma unroll
        for (int s = 0; s < 2; ++s) decode_8_f32<FMT>(rp, s, lane, wv[rr][s]);
    }
    __shared__ __align__(16) uint4 xs[MT * 64];
    for (int idx = tid; idx < MT * 64; idx += 256) {
        const int m = idx >> 6, c8 = idx & 63;
        xs[idx] = (m < M) ? *reinterpret_cast<const uint4*>(ctx + ((size_t)m * NH + h) * 512 + c8 * 8) : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int j = j0 + rr;
        float acc[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0.f;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const auto& w = wv[rr][s];
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const uint4 xv = xs[m * 64 + s * 32 + lane];
                float x0, x1, x2, x3, x4, x5, x6, x7;
                h2_unpack(xv.x, x0, x1); h2_unpack(xv.y, x2, x3);
                h2_unpack(xv.z, x4, x5); h2_unpack(xv.w, x6, x7);
                acc[m] += w[0]*x0 + w[1]*x1 + w[2]*x2 + w[3]*x3 + w[4]*x4 + w[5]*x5 + w[6]*x6 + w[7]*x7;
            }
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = acc[m];
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor(v, off);
            if (lane == 0 && m < M) {
                const size_t gi = ((size_t)m * NH + h) * 256 + j;
                if (gate) v *= 1.0f / (1.0f + expf(-gate[gi]));
                o[gi] = __float2half(v);
            }
        }
    }
}

template <int FMT>
inline void launch_mla_prep_q_dec_gguf_t(hipStream_t s, const void* Wkb, const float* q_b, __half* qa, int M, int NH, int p0, float theta,
                                         int tp_n, const uint8_t* tp_d, const int* p0_dev) {
    const uint8_t d0 = tp_d ? tp_d[0] : 0, d1 = tp_d ? tp_d[1] : 0, d2 = tp_d ? tp_d[2] : 0, d3 = tp_d ? tp_d[3] : 0;
    const uint8_t d4 = tp_d ? tp_d[4] : 0, d5 = tp_d ? tp_d[5] : 0, d6 = tp_d ? tp_d[6] : 0, d7 = tp_d ? tp_d[7] : 0;
    dim3 g(NH, 32);
    if (M <= 1)      hipLaunchKernelGGL((k_mla_prep_q_dec_gguf<FMT, 1>), g, dim3(256), 0, s, (const uint8_t*)Wkb, q_b, qa, M, NH, p0, theta, tp_n, d0, d1, d2, d3, d4, d5, d6, d7, p0_dev);
    else if (M <= 2) hipLaunchKernelGGL((k_mla_prep_q_dec_gguf<FMT, 2>), g, dim3(256), 0, s, (const uint8_t*)Wkb, q_b, qa, M, NH, p0, theta, tp_n, d0, d1, d2, d3, d4, d5, d6, d7, p0_dev);
    else if (M <= 4) hipLaunchKernelGGL((k_mla_prep_q_dec_gguf<FMT, 4>), g, dim3(256), 0, s, (const uint8_t*)Wkb, q_b, qa, M, NH, p0, theta, tp_n, d0, d1, d2, d3, d4, d5, d6, d7, p0_dev);
    else if (M <= 6) hipLaunchKernelGGL((k_mla_prep_q_dec_gguf<FMT, 6>), g, dim3(256), 0, s, (const uint8_t*)Wkb, q_b, qa, M, NH, p0, theta, tp_n, d0, d1, d2, d3, d4, d5, d6, d7, p0_dev);
    else             hipLaunchKernelGGL((k_mla_prep_q_dec_gguf<FMT, 8>), g, dim3(256), 0, s, (const uint8_t*)Wkb, q_b, qa, M, NH, p0, theta, tp_n, d0, d1, d2, d3, d4, d5, d6, d7, p0_dev);
}

inline void mla_prep_q_dec_gguf(hipStream_t s, int fmt, const void* Wkb, const float* q_b, __half* qa, int M, int NH, int p0, float theta,
                                 int tp_n = 0, const uint8_t* tp_d = nullptr, const int* p0_dev = nullptr) {
    switch (fmt) {
        case FMT_G_Q8_0: launch_mla_prep_q_dec_gguf_t<FMT_G_Q8_0>(s, Wkb, q_b, qa, M, NH, p0, theta, tp_n, tp_d, p0_dev); break;
        case FMT_G_BF16: launch_mla_prep_q_dec_gguf_t<FMT_G_BF16>(s, Wkb, q_b, qa, M, NH, p0, theta, tp_n, tp_d, p0_dev); break;
        case FMT_G_F16:  launch_mla_prep_q_dec_gguf_t<FMT_G_F16>(s, Wkb, q_b, qa, M, NH, p0, theta, tp_n, tp_d, p0_dev); break;
        default: fprintf(stderr, "mla_prep_q_dec_gguf: unsupported fmt %d\n", fmt); exit(2);
    }
}

template <int FMT>
inline void launch_mla_vup_dec_gguf_t(hipStream_t s, const void* Wvb, const __half* ctx, const float* gate, __half* o, int M, int NH) {
    dim3 g(NH, 16);
    if (M <= 1)      hipLaunchKernelGGL((k_mla_vup_dec_gguf<FMT, 1>), g, dim3(256), 0, s, (const uint8_t*)Wvb, ctx, gate, o, M, NH);
    else if (M <= 2) hipLaunchKernelGGL((k_mla_vup_dec_gguf<FMT, 2>), g, dim3(256), 0, s, (const uint8_t*)Wvb, ctx, gate, o, M, NH);
    else if (M <= 4) hipLaunchKernelGGL((k_mla_vup_dec_gguf<FMT, 4>), g, dim3(256), 0, s, (const uint8_t*)Wvb, ctx, gate, o, M, NH);
    else if (M <= 6) hipLaunchKernelGGL((k_mla_vup_dec_gguf<FMT, 6>), g, dim3(256), 0, s, (const uint8_t*)Wvb, ctx, gate, o, M, NH);
    else             hipLaunchKernelGGL((k_mla_vup_dec_gguf<FMT, 8>), g, dim3(256), 0, s, (const uint8_t*)Wvb, ctx, gate, o, M, NH);
}

inline void mla_vup_dec_gguf(hipStream_t s, int fmt, const void* Wvb, const __half* ctx, const float* gate, __half* o, int M, int NH) {
    switch (fmt) {
        case FMT_G_Q3_K: launch_mla_vup_dec_gguf_t<FMT_G_Q3_K>(s, Wvb, ctx, gate, o, M, NH); break;
        case FMT_G_Q4_K: launch_mla_vup_dec_gguf_t<FMT_G_Q4_K>(s, Wvb, ctx, gate, o, M, NH); break;
        case FMT_G_Q6_K: launch_mla_vup_dec_gguf_t<FMT_G_Q6_K>(s, Wvb, ctx, gate, o, M, NH); break;
        case FMT_G_Q8_0: launch_mla_vup_dec_gguf_t<FMT_G_Q8_0>(s, Wvb, ctx, gate, o, M, NH); break;
        case FMT_G_BF16: launch_mla_vup_dec_gguf_t<FMT_G_BF16>(s, Wvb, ctx, gate, o, M, NH); break;
        case FMT_G_F16:  launch_mla_vup_dec_gguf_t<FMT_G_F16>(s, Wvb, ctx, gate, o, M, NH); break;
        default: fprintf(stderr, "mla_vup_dec_gguf: unsupported fmt %d\n", fmt); exit(2);
    }
}

// =================================================================================================
// 5. GGUF MoE Expert Decode + Grouped Prefill (IQ2_XXS, IQ3_XXS, Q3_K, Q4_K, Q6_K, Q8_0, BF16)
//    Body layout in sec4 arena: [1536 gate rows][1536 up rows][1536 down rows] (NO sq_xd_dn prefix).
//    Exact Hy4.1 SwiGLU: silu(min(gate, 10.0)) * clamp(up, -10.0, +10.0).
// =================================================================================================
template <int FMT, int MT>
__device__ __forceinline__ void gguf_row_dot_1536(const uint8_t* rp, const uint4* xs, int lane, float (&acc)[MT],
                                                  const uint64_t* iq2_tab = nullptr, const uint32_t* iq3_tab = nullptr) {
#pragma unroll 1
    for (int s = 0; s < 6; ++s) {
        float w[8];
        decode_8_f32<FMT>(rp, s, lane, w, iq2_tab, iq3_tab);
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const uint4 xv = xs[m * 192 + s * 32 + lane];
            float x0, x1, x2, x3, x4, x5, x6, x7;
            h2_unpack(xv.x, x0, x1); h2_unpack(xv.y, x2, x3);
            h2_unpack(xv.z, x4, x5); h2_unpack(xv.w, x6, x7);
            acc[m] += w[0]*x0 + w[1]*x1 + w[2]*x2 + w[3]*x3 + w[4]*x4 + w[5]*x5 + w[6]*x6 + w[7]*x7;
        }
    }
}

template <int MT>
__device__ __forceinline__ void gguf_row_dot_sw(int code, const uint8_t* rp, const uint4* xs, int lane, float (&acc)[MT],
                                                const uint64_t* iq2_tab = nullptr, const uint32_t* iq3_tab = nullptr) {
    switch (code) {
        case FMT_G_IQ2_XXS: gguf_row_dot_1536<FMT_G_IQ2_XXS, MT>(rp, xs, lane, acc, iq2_tab, iq3_tab); break;
        case FMT_G_IQ2_XS:  gguf_row_dot_1536<FMT_G_IQ2_XS, MT>(rp, xs, lane, acc); break;
        case FMT_G_IQ3_XXS: gguf_row_dot_1536<FMT_G_IQ3_XXS, MT>(rp, xs, lane, acc, iq2_tab, iq3_tab); break;
        case FMT_G_IQ3_S:   gguf_row_dot_1536<FMT_G_IQ3_S, MT>(rp, xs, lane, acc); break;
        case FMT_G_IQ2_S:   gguf_row_dot_1536<FMT_G_IQ2_S, MT>(rp, xs, lane, acc); break;
        case FMT_G_IQ4_XS:  gguf_row_dot_1536<FMT_G_IQ4_XS, MT>(rp, xs, lane, acc); break;
        case FMT_G_Q3_K:    gguf_row_dot_1536<FMT_G_Q3_K, MT>(rp, xs, lane, acc); break;
        case FMT_G_Q4_K:    gguf_row_dot_1536<FMT_G_Q4_K, MT>(rp, xs, lane, acc); break;
        case FMT_G_Q6_K:    gguf_row_dot_1536<FMT_G_Q6_K, MT>(rp, xs, lane, acc); break;
        case FMT_G_Q8_0:    gguf_row_dot_1536<FMT_G_Q8_0, MT>(rp, xs, lane, acc); break;
        case FMT_G_BF16:    gguf_row_dot_1536<FMT_G_BF16, MT>(rp, xs, lane, acc); break;
        case FMT_G_F16:     gguf_row_dot_1536<FMT_G_F16, MT>(rp, xs, lane, acc); break;
        case FMT_G_Q1_0:    gguf_row_dot_1536<FMT_G_Q1_0, MT>(rp, xs, lane, acc); break;
        default: break;
    }
}

__device__ __forceinline__ void decode_8_f32_sw(int code, const uint8_t* rp, int sb_idx, int lane, float (&w)[8],
                                                const uint64_t* iq2_tab = nullptr, const uint32_t* iq3_tab = nullptr) {
    switch (code) {
        case FMT_G_IQ2_XXS: decode_8_f32<FMT_G_IQ2_XXS>(rp, sb_idx, lane, w, iq2_tab, iq3_tab); break;
        case FMT_G_IQ2_XS:  decode_8_f32<FMT_G_IQ2_XS>(rp, sb_idx, lane, w); break;
        case FMT_G_IQ3_XXS: decode_8_f32<FMT_G_IQ3_XXS>(rp, sb_idx, lane, w, iq2_tab, iq3_tab); break;
        case FMT_G_IQ3_S:   decode_8_f32<FMT_G_IQ3_S>(rp, sb_idx, lane, w); break;
        case FMT_G_IQ2_S:   decode_8_f32<FMT_G_IQ2_S>(rp, sb_idx, lane, w); break;
        case FMT_G_IQ4_XS:  decode_8_f32<FMT_G_IQ4_XS>(rp, sb_idx, lane, w); break;
        case FMT_G_Q3_K:    decode_8_f32<FMT_G_Q3_K>(rp, sb_idx, lane, w); break;
        case FMT_G_Q4_K:    decode_8_f32<FMT_G_Q4_K>(rp, sb_idx, lane, w); break;
        case FMT_G_Q6_K:    decode_8_f32<FMT_G_Q6_K>(rp, sb_idx, lane, w); break;
        case FMT_G_Q8_0:    decode_8_f32<FMT_G_Q8_0>(rp, sb_idx, lane, w); break;
        case FMT_G_BF16:    decode_8_f32<FMT_G_BF16>(rp, sb_idx, lane, w); break;
        case FMT_G_F16:     decode_8_f32<FMT_G_F16>(rp, sb_idx, lane, w); break;
        case FMT_G_Q1_0:    decode_8_f32<FMT_G_Q1_0>(rp, sb_idx, lane, w); break;
        default:
#pragma unroll
            for (int i = 0; i < 8; ++i) w[i] = 0.f;
            break;
    }
}

__device__ __forceinline__ float decode_elem_sw(int code, const uint8_t* rp, int k) {
    switch (code) {
        case FMT_G_IQ2_XXS: return decode_elem<FMT_G_IQ2_XXS>(rp, k);
        case FMT_G_IQ2_XS:  return decode_elem<FMT_G_IQ2_XS>(rp, k);
        case FMT_G_IQ3_XXS: return decode_elem<FMT_G_IQ3_XXS>(rp, k);
        case FMT_G_IQ3_S:   return decode_elem<FMT_G_IQ3_S>(rp, k);
        case FMT_G_IQ2_S:   return decode_elem<FMT_G_IQ2_S>(rp, k);
        case FMT_G_IQ4_XS:  return decode_elem<FMT_G_IQ4_XS>(rp, k);
        case FMT_G_Q3_K:    return decode_elem<FMT_G_Q3_K>(rp, k);
        case FMT_G_Q4_K:    return decode_elem<FMT_G_Q4_K>(rp, k);
        case FMT_G_Q6_K:    return decode_elem<FMT_G_Q6_K>(rp, k);
        case FMT_G_Q8_0:    return decode_elem<FMT_G_Q8_0>(rp, k);
        case FMT_G_BF16:    return decode_elem<FMT_G_BF16>(rp, k);
        case FMT_G_F16:     return decode_elem<FMT_G_F16>(rp, k);
        case FMT_G_Q1_0:    return decode_elem<FMT_G_Q1_0>(rp, k);
        default: return 0.f;
    }
}

__device__ __forceinline__ float hy4_swiglu_clamp(float g, float u) {
    // Official Hy4.1 routed-expert SwiGLU clamp: gate <= +10.0 (no lower bound), up in [-10.0, +10.0].
    const float gc = fminf(g, 10.0f);
    const float uc = fminf(fmaxf(u, -10.0f), 10.0f);
    return (gc / (1.0f + expf(-gc))) * uc;
}

// Singleton IQ experts: start both row reads before waiting for the shared
// activation. The first block uses the global grid; subsequent blocks use LDS.
template<int FMT>
__device__ __forceinline__ void iq_pair_dot(const uint8_t* a, const uint8_t* b,
        const uint4* xs, uint32_t* grid, float& ag, float& au) {
    const int tid = threadIdx.x, lane = tid & 31;
    if constexpr (FMT == FMT_G_IQ2_XXS) {
        const uint64_t g = gqtab::iq2xxs_grid[tid];
        grid[tid] = (uint32_t)g;
        grid[tid + 256] = (uint32_t)(g >> 32);
    } else {
        grid[tid] = gqtab::iq3xxs_grid[tid];
    }
    ag = au = 0.f;
#pragma unroll 2
    for (int s = 0; s < 6; ++s) {
        float u[8], v[8];
        const uint32_t* lut = s ? grid : nullptr;
        decode_8_f32<FMT>(a, s, lane, u, nullptr, lut, lut);
        decode_8_f32<FMT>(b, s, lane, v, nullptr, lut, lut);
        if (s == 0) __syncthreads();
        const auto x = xs[s * 32 + lane];
        float x0,x1,x2,x3,x4,x5,x6,x7;
        h2_unpack(x.x,x0,x1); h2_unpack(x.y,x2,x3);
        h2_unpack(x.z,x4,x5); h2_unpack(x.w,x6,x7);
        ag += u[0]*x0 + u[1]*x1 + u[2]*x2 + u[3]*x3 + u[4]*x4 + u[5]*x5 + u[6]*x6 + u[7]*x7;
        au += v[0]*x0 + v[1]*x1 + v[2]*x2 + v[3]*x3 + v[4]*x4 + v[5]*x5 + v[6]*x6 + v[7]*x7;
    }
}

// Bound live accumulators and LDS even when one expert receives all 16 tokens.
template<int MT, bool Direct>
__device__ __forceinline__ void gu_gguf_body(
    const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw, const __half* __restrict__ z, const
    int* __restrict__ cnt, const int* __restrict__ off, const int* __restrict__ pairs, const int* __restrict__
    active, const int* __restrict__ nact, __half* __restrict__ h2, const float* __restrict__ zf) {
    constexpr int Tile = MT < 4 ? MT : 4;
    const int ai = blockIdx.y;
    if (!Direct && ai >= *nact) return;
    const int e = Direct ? ai : active[ai];
    const int count = MT == 1 ? 1 : cnt[e];
    const int offset = Direct ? ai : off[e];
    uint64_t body_off;
    uint8_t gu_code;
    memcpy(&body_off, ex_raw + (size_t)e * 16, 8);
    gu_code = ex_raw[(size_t)e * 16 + 12];
    __shared__ uint4 xs[Tile * 192];
    __shared__ uint32_t grid[MT == 1 ? 512 : 1];
    __shared__ uint64_t s_iq2[MT == 1 ? 1 : 256];
    __shared__ uint32_t s_iq3[MT == 1 ? 1 : 256];
    if (MT != 1 && gu_code == FMT_G_IQ2_XXS) s_iq2[threadIdx.x] = gqtab::iq2xxs_grid[threadIdx.x];
    else if (MT != 1 && gu_code == FMT_G_IQ3_XXS) s_iq3[threadIdx.x] = gqtab::iq3xxs_grid[threadIdx.x];
    for (int first = 0; first < count; first += Tile) {
        const int base = offset + first, n = count - first;
        if (first) __syncthreads();
        for (int i = threadIdx.x; i < Tile * 192; i += 256) {
            const int m = i / 192, c = i - m * 192;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (m < n) {
                if (zf) {
                    const float* zp = zf + (size_t)((Direct ? base + m : pairs[base + m]) >> 4) * 1536 + c * 8;
                    const float4 a = *(const float4*)zp, b = *(const float4*)(zp + 4);
                    v.x = h2_pack(a.x, a.y); v.y = h2_pack(a.z, a.w);
                    v.z = h2_pack(b.x, b.y); v.w = h2_pack(b.z, b.w);
                } else {
                    v = *(const uint4*)(z + (size_t)((Direct ? base + m : pairs[base + m]) >> 4) * 1536 + c * 8);
                }
            }
            xs[i] = v;
        }
        const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
        const int r = blockIdx.x * 8 + wave;
        const size_t rb = gguf_row_bytes(gu_code, 1536);
        const uint8_t* gu = sec4 + body_off;
        if constexpr (MT == 1) {
            if (gu_code == FMT_G_IQ2_XXS || gu_code == FMT_G_IQ3_XXS) {
                const auto* a = gu + r * rb;
                const auto* b = a + 1536 * rb;
                float g, u;
                if (gu_code == FMT_G_IQ2_XXS) iq_pair_dot<FMT_G_IQ2_XXS>(a, b, xs, grid, g, u);
                else iq_pair_dot<FMT_G_IQ3_XXS>(a, b, xs, grid, g, u);
#pragma unroll
                for (int o = 16; o; o >>= 1) { g += __shfl_xor(g, o); u += __shfl_xor(u, o); }
                if (!lane) h2[(size_t)base * 1536 + r] = __float2half(hy4_swiglu_clamp(g, u));
                return;
            }
        }
        __syncthreads();
        const uint64_t* iq2p = (MT != 1 && gu_code == FMT_G_IQ2_XXS) ? s_iq2 : nullptr;
        const uint32_t* iq3p = (MT != 1 && gu_code == FMT_G_IQ3_XXS) ? s_iq3 : nullptr;
        float ag[Tile], au[Tile];
#pragma unroll
        for (int m = 0; m < Tile; ++m) { ag[m] = 0.f; au[m] = 0.f; }
        gguf_row_dot_sw<Tile>(gu_code, gu + (size_t)r * rb, xs, lane, ag, iq2p, iq3p);
        gguf_row_dot_sw<Tile>(gu_code, gu + (size_t)(1536 + r) * rb, xs, lane, au, iq2p, iq3p);
#pragma unroll
        for (int m = 0; m < Tile; ++m) {
            float g = ag[m], u = au[m];
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) { g += __shfl_xor(g, o); u += __shfl_xor(u, o); }
            if (lane == 0 && m < n) {
                h2[(size_t)(base + m) * 1536 + r] = __float2half(hy4_swiglu_clamp(g, u));
            }
        }
    }
}

template<int MT>
__global__ void __launch_bounds__(256) k_moe_gu_gguf_dec(
    const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw, const __half* __restrict__ z, const
    int* __restrict__ cnt, const int* __restrict__ off, const int* __restrict__ pairs, const int* __restrict__
    active, const int* __restrict__ nact, __half* __restrict__ h2, const float* __restrict__ zf) {
    gu_gguf_body<MT, false>(sec4, ex_raw, z, cnt, off, pairs, active, nact, h2, zf);
}

__global__ void __launch_bounds__(256) k_moe_gu_gguf_dec1_wl(
    const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw, const __half* __restrict__ z, const
    int* __restrict__ off, const int* __restrict__ pairs, const int* __restrict__ active, const int*
    __restrict__ nact, __half* __restrict__ h2, const float* __restrict__ zf) {
    gu_gguf_body<1, false>(sec4, ex_raw, z, nullptr, off, pairs, active, nact, h2, zf);
}

__global__ void __launch_bounds__(256) k_moe_gu_gguf_dec1(
    const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw, const __half* __restrict__ z, __half*
    __restrict__ h2, const float* __restrict__ zf) {
    gu_gguf_body<1, true>(sec4, ex_raw, z, nullptr, nullptr, nullptr, nullptr, nullptr, h2, zf);
}

// Bound live accumulators and LDS even when one expert receives all 16 tokens.
template<int MT, bool Direct>
__device__ __forceinline__ void dn_gguf_body(
    const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw, const float* __restrict__ topk_w,
    const int* __restrict__ cnt, const int* __restrict__ off, const int* __restrict__ pairs, const int*
    __restrict__ active, const int* __restrict__ nact, const __half* __restrict__ h2, float* __restrict__ y) {
    constexpr int Tile = MT < 4 ? MT : 4;
    const int ai = blockIdx.y;
    if (!Direct && ai >= *nact) return;
    const int e = Direct ? ai : active[ai];
    const int count = MT == 1 ? 1 : cnt[e];
    const int offset = Direct ? ai : off[e];
    uint64_t body_off;
    uint32_t dn_off;
    uint8_t dn_code;
    memcpy(&body_off, ex_raw + (size_t)e * 16, 8);
    memcpy(&dn_off, ex_raw + (size_t)e * 16 + 8, 4);
    dn_code = ex_raw[(size_t)e * 16 + 13];
    __shared__ uint4 xs[Tile * 192];
    __shared__ uint32_t grid[MT == 1 ? 512 : 1];
    __shared__ uint64_t s_iq2[MT == 1 ? 1 : 256];
    __shared__ uint32_t s_iq3[MT == 1 ? 1 : 256];
    if (MT != 1 && dn_code == FMT_G_IQ2_XXS) s_iq2[threadIdx.x] = gqtab::iq2xxs_grid[threadIdx.x];
    else if (MT != 1 && dn_code == FMT_G_IQ3_XXS) s_iq3[threadIdx.x] = gqtab::iq3xxs_grid[threadIdx.x];
    for (int first = 0; first < count; first += Tile) {
        const int base = offset + first, n = count - first;
        if (first) __syncthreads();
        for (int i = threadIdx.x; i < Tile * 192; i += 256) {
            const int m = i / 192, c = i - m * 192;
            xs[i] = (m < n) ? *(const uint4*)(h2 + (size_t)(base + m) * 1536 + c * 8) : make_uint4(0u, 0u, 0u, 0u);
        }
        const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
        const int r0 = (blockIdx.x * 8 + wave) * 2;
        const size_t rb = gguf_row_bytes(dn_code, 1536);
        const uint8_t* dn = sec4 + body_off + dn_off;
        if constexpr (MT == 1) {
            if (dn_code == FMT_G_IQ2_XXS || dn_code == FMT_G_IQ3_XXS) {
                const auto* a = dn + r0 * rb;
                const auto* b = a + rb;
                float g, u;
                if (dn_code == FMT_G_IQ2_XXS) iq_pair_dot<FMT_G_IQ2_XXS>(a, b, xs, grid, g, u);
                else iq_pair_dot<FMT_G_IQ3_XXS>(a, b, xs, grid, g, u);
#pragma unroll
                for (int o = 16; o; o >>= 1) { g += __shfl_xor(g, o); u += __shfl_xor(u, o); }
                if (!lane) {
                    const int pid = Direct ? base : pairs[base];
                    y[(size_t)pid * 1536 + r0] = g * topk_w[pid];
                    y[(size_t)pid * 1536 + r0 + 1] = u * topk_w[pid];
                }
                return;
            }
        }
        __syncthreads();
        const uint64_t* iq2p = (MT != 1 && dn_code == FMT_G_IQ2_XXS) ? s_iq2 : nullptr;
        const uint32_t* iq3p = (MT != 1 && dn_code == FMT_G_IQ3_XXS) ? s_iq3 : nullptr;
        for (int rr = 0; rr < 2; ++rr) {
            const int r = r0 + rr;
            float a[Tile];
#pragma unroll
            for (int m = 0; m < Tile; ++m) a[m] = 0.f;
            gguf_row_dot_sw<Tile>(dn_code, dn + (size_t)r * rb, xs, lane, a, iq2p, iq3p);
#pragma unroll
            for (int m = 0; m < Tile; ++m) {
                float v = a[m];
#pragma unroll
                for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor(v, o);
                if (lane == 0 && m < n) {
                    const int pid = (Direct ? base + m : pairs[base + m]);
                    y[(size_t)pid * 1536 + r] = v * topk_w[pid];
                }
            }
        }
    }
}

template<int MT>
__global__ void __launch_bounds__(256) k_moe_dn_gguf_dec(
    const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw, const float* __restrict__ topk_w,
    const int* __restrict__ cnt, const int* __restrict__ off, const int* __restrict__ pairs, const int*
    __restrict__ active, const int* __restrict__ nact, const __half* __restrict__ h2, float* __restrict__ y) {
    dn_gguf_body<MT, false>(sec4, ex_raw, topk_w, cnt, off, pairs, active, nact, h2, y);
}

__global__ void __launch_bounds__(256) k_moe_dn_gguf_dec1_wl(
    const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw, const float* __restrict__ topk_w,
    const int* __restrict__ off, const int* __restrict__ pairs, const int* __restrict__ active, const int*
    __restrict__ nact, const __half* __restrict__ h2, float* __restrict__ y) {
    dn_gguf_body<1, false>(sec4, ex_raw, topk_w, nullptr, off, pairs, active, nact, h2, y);
}

__global__ void __launch_bounds__(256) k_moe_dn_gguf_dec1(
    const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw, const float* __restrict__ topk_w,
    const __half* __restrict__ h2, float* __restrict__ y, float* z_out, __half* z_out_h, unsigned* tk) {
    dn_gguf_body<1, true>(sec4, ex_raw, topk_w, nullptr, nullptr, nullptr, nullptr, nullptr, h2, y);
    __shared__ int is_last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned prev = atomicAdd(&tk[blockIdx.x], 1u);
        is_last = (prev == 16 - 1);
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();
    if (threadIdx.x < 16) {
        const int r = blockIdx.x * 16 + threadIdx.x;
        float a = 0.f;
#pragma unroll
        for (int s = 0; s < 16; ++s) a += *(volatile const float*)&y[(size_t)s * 1536 + r];
        z_out[r] = a;
        if (z_out_h) z_out_h[r] = __float2half(a);
    }
    if (threadIdx.x == 0) tk[blockIdx.x] = 0;
}

// All threads in a CTA share one expert and one codec, including at LDS barriers.
template<class Fn>
__device__ __forceinline__ void dispatch_pf_codec(int code, Fn fn) {
    switch (code) {
        case FMT_G_IQ2_XXS: fn(std::integral_constant<int, FMT_G_IQ2_XXS>{}); break;
        case FMT_G_IQ2_XS:  fn(std::integral_constant<int, FMT_G_IQ2_XS>{}); break;
        case FMT_G_IQ3_XXS: fn(std::integral_constant<int, FMT_G_IQ3_XXS>{}); break;
        case FMT_G_IQ3_S:   fn(std::integral_constant<int, FMT_G_IQ3_S>{}); break;
        case FMT_G_IQ2_S:   fn(std::integral_constant<int, FMT_G_IQ2_S>{}); break;
        case FMT_G_IQ4_XS:  fn(std::integral_constant<int, FMT_G_IQ4_XS>{}); break;
        case FMT_G_Q3_K: fn(std::integral_constant<int, FMT_G_Q3_K>{}); break;
        case FMT_G_Q4_K: fn(std::integral_constant<int, FMT_G_Q4_K>{}); break;
        case FMT_G_Q6_K: fn(std::integral_constant<int, FMT_G_Q6_K>{}); break;
        case FMT_G_Q8_0: fn(std::integral_constant<int, FMT_G_Q8_0>{}); break;
        case FMT_G_BF16: fn(std::integral_constant<int, FMT_G_BF16>{}); break;
        case FMT_G_F16: fn(std::integral_constant<int, FMT_G_F16>{}); break;
        case FMT_G_Q1_0: fn(std::integral_constant<int, FMT_G_Q1_0>{}); break;
        default: fn(std::integral_constant<int, -1>{}); break;
    }
}

// Grouped MoE Prefill (M > 16): RDNA2/generic Wave32 fdot2 tiled kernel (BM=32, BN=64, BK=32) for GU and DN.
template <bool IS_GU>
__global__ void __launch_bounds__(256) k_moe_gguf_pf_fdot2(const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw,
                                                            const __half* __restrict__ z_or_h2, const float* __restrict__ topk_w,
                                                            const int* __restrict__ cnt, const int* __restrict__ off,
                                                            const int* __restrict__ pairs, const int* __restrict__ active, const int* __restrict__ tile_y,
                                                            const int* __restrict__ nact, __half* __restrict__ h2_out, float* __restrict__ y_out) {
    // grid: (1536 / 64 = 24, max_tiles_32, 1)
    const int ai = blockIdx.y;
    if (ai >= *nact) return;
    const int e = active[ai];
    const int n = cnt[e], base = off[e];
    const int m0 = tile_y[ai] * 32;
    if (m0 >= n) return;
    const int n0 = blockIdx.x * 64;

    uint64_t body_off;
    uint32_t dn_off;
    memcpy(&body_off, ex_raw + (size_t)e * 16, 8);
    memcpy(&dn_off, ex_raw + (size_t)e * 16 + 8, 4);
    const int code = IS_GU ? (int)ex_raw[(size_t)e * 16 + 12] : (int)ex_raw[(size_t)e * 16 + 13];
    const size_t rb = gguf_row_bytes(code, 1536);
    const uint8_t* W0 = sec4 + body_off + (IS_GU ? 0u : (size_t)dn_off);
    const uint8_t* W1 = IS_GU ? (W0 + (size_t)1536 * rb) : nullptr;

    __shared__ uint32_t As[16][33];
    __shared__ uint32_t Bs0[16][65];
    __shared__ uint32_t Bs1[IS_GU ? 16 : 1][IS_GU ? 65 : 1];
    __shared__ int s_row[32];

    const int tid = threadIdx.x;
    if (tid < 32) {
        const int ml = m0 + tid;
        s_row[tid] = (ml < n) ? (IS_GU ? (pairs[base + ml] >> 4) : (base + ml)) : -1;
    }
    __syncthreads();

    const int ty = tid >> 4;  // 0..15 -> 2 rows/thread
    const int tx = tid & 15;  // 0..15 -> 4 cols/thread
    const int lr = tid >> 2, lk = (tid & 3) * 8;

    float ag[2][4], au[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) { ag[i][j] = 0.f; au[i][j] = 0.f; }

    dispatch_pf_codec(code, [&](auto tag) {
        constexpr int FMT = decltype(tag)::value;
        for (int k0 = 0; k0 < 1536; k0 += 32) {
            if (lr < 32) {
                uint4 ua = make_uint4(0u, 0u, 0u, 0u);
                if (s_row[lr] >= 0) ua = *reinterpret_cast<const uint4*>(z_or_h2 + (size_t)s_row[lr] * 1536 + k0 + lk);
                const int kk0 = lk >> 1;
                As[kk0 + 0][lr] = ua.x; As[kk0 + 1][lr] = ua.y; As[kk0 + 2][lr] = ua.z; As[kk0 + 3][lr] = ua.w;
            }
            {
                const int sb = k0 >> 8;
                const int lane8 = ((k0 & 255) + lk) >> 3;
                const uint8_t* wp0 = W0 + (size_t)(n0 + lr) * rb;
                float wf[8];
                decode_8_f32<FMT>(wp0, sb, lane8, wf);
                const int kk0 = lk >> 1;
                Bs0[kk0 + 0][lr] = h2_pack(clamp_fp16_safe(wf[0]), clamp_fp16_safe(wf[1]));
                Bs0[kk0 + 1][lr] = h2_pack(clamp_fp16_safe(wf[2]), clamp_fp16_safe(wf[3]));
                Bs0[kk0 + 2][lr] = h2_pack(clamp_fp16_safe(wf[4]), clamp_fp16_safe(wf[5]));
                Bs0[kk0 + 3][lr] = h2_pack(clamp_fp16_safe(wf[6]), clamp_fp16_safe(wf[7]));
                if constexpr (IS_GU) {
                    const uint8_t* wp1 = W1 + (size_t)(n0 + lr) * rb;
                    decode_8_f32<FMT>(wp1, sb, lane8, wf);
                    Bs1[kk0 + 0][lr] = h2_pack(clamp_fp16_safe(wf[0]), clamp_fp16_safe(wf[1]));
                    Bs1[kk0 + 1][lr] = h2_pack(clamp_fp16_safe(wf[2]), clamp_fp16_safe(wf[3]));
                    Bs1[kk0 + 2][lr] = h2_pack(clamp_fp16_safe(wf[4]), clamp_fp16_safe(wf[5]));
                    Bs1[kk0 + 3][lr] = h2_pack(clamp_fp16_safe(wf[6]), clamp_fp16_safe(wf[7]));
                }
            }
            hy4_sync_lds();
    #pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                const uint32_t a0 = As[kk][ty * 2 + 0], a1 = As[kk][ty * 2 + 1];
                uint32_t b0[4];
    #pragma unroll
                for (int j = 0; j < 4; ++j) b0[j] = Bs0[kk][tx + 16 * j];
    #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    ag[0][j] = h2_dot_f32(a0, b0[j], ag[0][j]);
                    ag[1][j] = h2_dot_f32(a1, b0[j], ag[1][j]);
                }
                if constexpr (IS_GU) {
                    uint32_t b1[4];
    #pragma unroll
                    for (int j = 0; j < 4; ++j) b1[j] = Bs1[kk][tx + 16 * j];
    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        au[0][j] = h2_dot_f32(a0, b1[j], au[0][j]);
                        au[1][j] = h2_dot_f32(a1, b1[j], au[1][j]);
                    }
                }
            }
            hy4_sync_lds();
        }
    });

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int ml = m0 + ty * 2 + i;
        if (ml >= n) continue;
        const int pid = IS_GU ? (base + ml) : pairs[base + ml];
        const float wt = IS_GU ? 1.0f : topk_w[pid];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = n0 + tx + 16 * j;
            if constexpr (IS_GU) h2_out[(size_t)pid * 1536 + col] = __float2half(hy4_swiglu_clamp(ag[i][j], au[i][j]));
            else y_out[(size_t)pid * 1536 + col] = ag[i][j] * wt;
        }
    }
}

#if !HY4_CUDA
// RDNA4 (gfx120x) native WMMA grouped MoE prefill (BM=32, BN=64, BK=32, 8 waves = 2x4).
template <bool IS_GU>
__global__ void __launch_bounds__(256) k_moe_gguf_pf_wmma_g12(const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw,
                                                               const __half* __restrict__ z_or_h2, const float* __restrict__ topk_w,
                                                               const int* __restrict__ cnt, const int* __restrict__ off,
                                                               const int* __restrict__ pairs, const int* __restrict__ active, const int* __restrict__ tile_y,
                                                               const int* __restrict__ nact, __half* __restrict__ h2_out, float* __restrict__ y_out) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int ai = blockIdx.y;
    if (ai >= *nact) return;
    const int e = active[ai];
    const int n = cnt[e], base = off[e];
    const int m0 = tile_y[ai] * 32;
    if (m0 >= n) return;
    const int n0 = blockIdx.x * 64;

    uint64_t body_off;
    uint32_t dn_off;
    memcpy(&body_off, ex_raw + (size_t)e * 16, 8);
    memcpy(&dn_off, ex_raw + (size_t)e * 16 + 8, 4);
    const int code = IS_GU ? (int)ex_raw[(size_t)e * 16 + 12] : (int)ex_raw[(size_t)e * 16 + 13];
    const size_t rb = gguf_row_bytes(code, 1536);
    const uint8_t* W0 = sec4 + body_off + (IS_GU ? 0u : (size_t)dn_off);
    const uint8_t* W1 = IS_GU ? (W0 + (size_t)1536 * rb) : nullptr;

    constexpr int ST = 40;
    __shared__ __align__(16) _Float16 Xs[32][ST];
    __shared__ __align__(16) _Float16 Ws0[64][ST];
    __shared__ __align__(16) _Float16 Ws1[IS_GU ? 64 : 1][IS_GU ? ST : 1];
    __shared__ int s_row[32];
    __shared__ uint64_t s_iq2[256];
    __shared__ uint32_t s_iq3[256];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int wm = warp >> 2, wn = warp & 3;  // 2x4 waves -> each wave does 1x1 tile of 16x16
    if (tid < 32) {
        const int ml = m0 + tid;
        s_row[tid] = (ml < n) ? (IS_GU ? (pairs[base + ml] >> 4) : (base + ml)) : -1;
    }
    if (code == FMT_G_IQ2_XXS) s_iq2[tid] = gqtab::iq2xxs_grid[tid];
    if (code == FMT_G_IQ3_XXS) s_iq3[tid] = gqtab::iq3xxs_grid[tid];
    __syncthreads();


    wmma_f8 ag = wmma_f8{0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f8 au = wmma_f8{0, 0, 0, 0, 0, 0, 0, 0};
    const int lr = tid >> 2, lk = (tid & 3) * 8;

    dispatch_pf_codec(code, [&](auto tag) {
        constexpr int FMT = decltype(tag)::value;
        for (int k0 = 0; k0 < 1536; k0 += 32) {
            if (lr < 32) {
                if (s_row[lr] >= 0) *reinterpret_cast<uint4*>(&Xs[lr][lk]) = *reinterpret_cast<const uint4*>(z_or_h2 + (size_t)s_row[lr] * 1536 + k0 + lk);
                else *reinterpret_cast<uint4*>(&Xs[lr][lk]) = make_uint4(0u, 0u, 0u, 0u);
            }
            {
                const int sb = k0 >> 8;
                const int lane8 = ((k0 & 255) + lk) >> 3;
                const uint8_t* wp0 = W0 + (size_t)(n0 + lr) * rb;
                float wf[8];
                decode_8_f32<FMT>(wp0, sb, lane8, wf, s_iq2, s_iq3);
    #pragma unroll
                for (int q = 0; q < 8; ++q) Ws0[lr][lk + q] = (_Float16)clamp_fp16_safe(wf[q]);
                if constexpr (IS_GU) {
                    const uint8_t* wp1 = W1 + (size_t)(n0 + lr) * rb;
                    decode_8_f32<FMT>(wp1, sb, lane8, wf, s_iq2, s_iq3);
    #pragma unroll
                    for (int q = 0; q < 8; ++q) Ws1[lr][lk + q] = (_Float16)clamp_fp16_safe(wf[q]);
                }
            }
            hy4_sync_lds();
    #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const wmma_h8 af = *reinterpret_cast<const wmma_h8*>(&Xs[wm * 16 + l16][kk * 16 + hi * 8]);
                const wmma_h8 b0 = *reinterpret_cast<const wmma_h8*>(&Ws0[wn * 16 + l16][kk * 16 + hi * 8]);
                ag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, b0, ag);
                if constexpr (IS_GU) {
                    const wmma_h8 b1 = *reinterpret_cast<const wmma_h8*>(&Ws1[wn * 16 + l16][kk * 16 + hi * 8]);
                    au = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, b1, au);
                }
            }
            hy4_sync_lds();
        }
    });
    const int col = n0 + wn * 16 + l16;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int ml = m0 + wm * 16 + 8 * hi + q;
        if (ml < n) {
            const int pid = IS_GU ? (base + ml) : pairs[base + ml];
            if constexpr (IS_GU) h2_out[(size_t)pid * 1536 + col] = __float2half(hy4_swiglu_clamp(ag[q], au[q]));
            else y_out[(size_t)pid * 1536 + col] = ag[q] * topk_w[pid];
        }
    }
#else
    (void)sec4; (void)ex_raw; (void)z_or_h2; (void)topk_w; (void)cnt; (void)off; (void)pairs; (void)active; (void)nact; (void)h2_out; (void)y_out;
#endif
}

// RDNA3 (gfx110x) & RDNA3.5 (gfx115x) native WMMA grouped MoE prefill (BM=32, BN=64, BK=32, 8 waves = 2x4).
template <bool IS_GU>
__global__ void __launch_bounds__(256) k_moe_gguf_pf_wmma_g11(const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw,
                                                               const __half* __restrict__ z_or_h2, const float* __restrict__ topk_w,
                                                               const int* __restrict__ cnt, const int* __restrict__ off,
                                                               const int* __restrict__ pairs, const int* __restrict__ active, const int* __restrict__ tile_y,
                                                               const int* __restrict__ nact, __half* __restrict__ h2_out, float* __restrict__ y_out) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
    const int ai = blockIdx.y;
    if (ai >= *nact) return;
    const int e = active[ai];
    const int n = cnt[e], base = off[e];
    const int m0 = tile_y[ai] * 32;
    if (m0 >= n) return;
    const int n0 = blockIdx.x * 64;

    uint64_t body_off;
    uint32_t dn_off;
    memcpy(&body_off, ex_raw + (size_t)e * 16, 8);
    memcpy(&dn_off, ex_raw + (size_t)e * 16 + 8, 4);
    const int code = IS_GU ? (int)ex_raw[(size_t)e * 16 + 12] : (int)ex_raw[(size_t)e * 16 + 13];
    const size_t rb = gguf_row_bytes(code, 1536);
    const uint8_t* W0 = sec4 + body_off + (IS_GU ? 0u : (size_t)dn_off);
    const uint8_t* W1 = IS_GU ? (W0 + (size_t)1536 * rb) : nullptr;

    constexpr int ST = 40;
    __shared__ __align__(16) _Float16 Xs[2][32][ST];
    __shared__ __align__(16) _Float16 Ws0[2][64][ST];
    __shared__ __align__(16) _Float16 Ws1[2][IS_GU ? 64 : 1][IS_GU ? ST : 1];
    __shared__ int s_row[32];
    __shared__ uint32_t s_iq2[512];
    __shared__ uint32_t s_iq3[256];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int wm = warp >> 2, wn = warp & 3;
    if (tid < 32) {
        const int ml = m0 + tid;
        s_row[tid] = (ml < n) ? (IS_GU ? (pairs[base + ml] >> 4) : (base + ml)) : -1;
    }
    if (code == FMT_G_IQ2_XXS) {
        const uint64_t g = gqtab::iq2xxs_grid[tid];
        s_iq2[tid] = (uint32_t)g;
        s_iq2[tid + 256] = (uint32_t)(g >> 32);
    }
    if (code == FMT_G_IQ3_XXS) s_iq3[tid] = gqtab::iq3xxs_grid[tid];
    __syncthreads();


    wmma_f8 ag = wmma_f8{0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f8 au = wmma_f8{0, 0, 0, 0, 0, 0, 0, 0};
    const int lr = tid >> 2, lk = (tid & 3) * 8;

    dispatch_pf_codec(code, [&](auto tag) {
        constexpr int FMT = decltype(tag)::value;
        auto stage = [&](int buf, int k0) {
            if (lr < 32) {
                if (s_row[lr] >= 0) *reinterpret_cast<uint4*>(&Xs[buf][lr][lk]) = *reinterpret_cast<const uint4*>(z_or_h2 + (size_t)s_row[lr] * 1536 + k0 + lk);
                else *reinterpret_cast<uint4*>(&Xs[buf][lr][lk]) = make_uint4(0u, 0u, 0u, 0u);
            }
            {
                const int sb = k0 >> 8;
                const int lane8 = ((k0 & 255) + lk) >> 3;
                const uint8_t* wp0 = W0 + (size_t)(n0 + lr) * rb;
                float wf[8];
                decode_8_f32<FMT>(wp0, sb, lane8, wf, nullptr, s_iq3, s_iq2);
    #pragma unroll
                for (int q = 0; q < 8; ++q) Ws0[buf][lr][lk + q] = (_Float16)clamp_fp16_safe(wf[q]);
                if constexpr (IS_GU) {
                    const uint8_t* wp1 = W1 + (size_t)(n0 + lr) * rb;
                    decode_8_f32<FMT>(wp1, sb, lane8, wf, nullptr, s_iq3, s_iq2);
    #pragma unroll
                    for (int q = 0; q < 8; ++q) Ws1[buf][lr][lk + q] = (_Float16)clamp_fp16_safe(wf[q]);
                }
            }
        };
        auto fragment = [](const _Float16* src) {
            wmma_h16 v;
            memcpy(&v, src, sizeof(v));
            return v;
        };
        stage(0, 0);
        for (int k0 = 0; k0 < 1536; k0 += 32) {
            // Publish current tile and retire previous readers before recycling its panel.
            __syncthreads();
            const int buf = (k0 >> 5) & 1;
            if (k0 + 32 < 1536) stage(buf ^ 1, k0 + 32);
    #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const wmma_h16 af = fragment(&Xs[buf][wm * 16 + l16][kk * 16]);
                const wmma_h16 b0 = fragment(&Ws0[buf][wn * 16 + l16][kk * 16]);
                ag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, b0, ag);
                if constexpr (IS_GU) {
                    const wmma_h16 b1 = fragment(&Ws1[buf][wn * 16 + l16][kk * 16]);
                    au = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, b1, au);
                }
            }
        }
    });
    const int col = n0 + wn * 16 + l16;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int ml = m0 + wm * 16 + 2 * q + hi;
        if (ml < n) {
            const int pid = IS_GU ? (base + ml) : pairs[base + ml];
            if constexpr (IS_GU) h2_out[(size_t)pid * 1536 + col] = __float2half(hy4_swiglu_clamp(ag[q], au[q]));
            else y_out[(size_t)pid * 1536 + col] = ag[q] * topk_w[pid];
        }
    }
#else
    (void)sec4; (void)ex_raw; (void)z_or_h2; (void)topk_w; (void)cnt; (void)off; (void)pairs; (void)active; (void)nact; (void)h2_out; (void)y_out;
#endif
}
#endif  // !HY4_CUDA && HY4_MMA

// =================================================================================================
// 6. DFly2.1 Candidate Scoring for GGUF lm_head / logit_correction.out_proj
// =================================================================================================
template <int FMT>
__global__ void __launch_bounds__(256) k_dfly_cand_score_gguf(const uint8_t* __restrict__ W, int K,
                                                               const int32_t* __restrict__ cand,
                                                               const __half* __restrict__ h,
                                                               float* __restrict__ score, int N,
                                                               float scale, bool add_to_existing) {
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int k = blockIdx.x * 8 + wave;
    if (k >= N) return;
    const size_t rb = gguf_row_bytes(FMT, K);
    const uint8_t* rp = W + (size_t)cand[k] * rb;
    float acc = 0.f;
    for (int i = lane; i < K; i += 32) {
        acc += decode_elem<FMT>(rp, i) * __half2float(h[i]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor(acc, o);
    if (lane == 0) {
        if (add_to_existing) score[k] += scale * acc;
        else score[k] = scale * acc;
    }
}

inline void dfly_cand_score_gguf(hipStream_t s, int fmt, const void* W, int K, const int32_t* cand,
                                  const __half* h, float* score, int N, float scale = 1.0f, bool add_to_existing = false) {
    dim3 g((N + 7) / 8);
    switch (fmt) {
        case FMT_G_Q3_K:    hipLaunchKernelGGL((k_dfly_cand_score_gguf<FMT_G_Q3_K>), g, dim3(256), 0, s, (const uint8_t*)W, K, cand, h, score, N, scale, add_to_existing); break;
        case FMT_G_Q4_K:    hipLaunchKernelGGL((k_dfly_cand_score_gguf<FMT_G_Q4_K>), g, dim3(256), 0, s, (const uint8_t*)W, K, cand, h, score, N, scale, add_to_existing); break;
        case FMT_G_Q6_K:    hipLaunchKernelGGL((k_dfly_cand_score_gguf<FMT_G_Q6_K>), g, dim3(256), 0, s, (const uint8_t*)W, K, cand, h, score, N, scale, add_to_existing); break;
        case FMT_G_IQ2_XXS: hipLaunchKernelGGL((k_dfly_cand_score_gguf<FMT_G_IQ2_XXS>), g, dim3(256), 0, s, (const uint8_t*)W, K, cand, h, score, N, scale, add_to_existing); break;
        case FMT_G_IQ2_XS:  hipLaunchKernelGGL((k_dfly_cand_score_gguf<FMT_G_IQ2_XS>), g, dim3(256), 0, s, (const uint8_t*)W, K, cand, h, score, N, scale, add_to_existing); break;
        case FMT_G_IQ3_XXS: hipLaunchKernelGGL((k_dfly_cand_score_gguf<FMT_G_IQ3_XXS>), g, dim3(256), 0, s, (const uint8_t*)W, K, cand, h, score, N, scale, add_to_existing); break;
        case FMT_G_IQ3_S:   hipLaunchKernelGGL((k_dfly_cand_score_gguf<FMT_G_IQ3_S>), g, dim3(256), 0, s, (const uint8_t*)W, K, cand, h, score, N, scale, add_to_existing); break;
        case FMT_G_IQ2_S:   hipLaunchKernelGGL((k_dfly_cand_score_gguf<FMT_G_IQ2_S>), g, dim3(256), 0, s, (const uint8_t*)W, K, cand, h, score, N, scale, add_to_existing); break;
        case FMT_G_IQ4_XS:  hipLaunchKernelGGL((k_dfly_cand_score_gguf<FMT_G_IQ4_XS>), g, dim3(256), 0, s, (const uint8_t*)W, K, cand, h, score, N, scale, add_to_existing); break;
        case FMT_G_Q8_0:    hipLaunchKernelGGL((k_dfly_cand_score_gguf<FMT_G_Q8_0>), g, dim3(256), 0, s, (const uint8_t*)W, K, cand, h, score, N, scale, add_to_existing); break;
        case FMT_G_BF16:    hipLaunchKernelGGL((k_dfly_cand_score_gguf<FMT_G_BF16>), g, dim3(256), 0, s, (const uint8_t*)W, K, cand, h, score, N, scale, add_to_existing); break;
        case FMT_G_F16:     hipLaunchKernelGGL((k_dfly_cand_score_gguf<FMT_G_F16>),  g, dim3(256), 0, s, (const uint8_t*)W, K, cand, h, score, N, scale, add_to_existing); break;
        case FMT_G_Q1_0:    hipLaunchKernelGGL((k_dfly_cand_score_gguf<FMT_G_Q1_0>), g, dim3(256), 0, s, (const uint8_t*)W, K, cand, h, score, N, scale, add_to_existing); break;
        default: fprintf(stderr, "dfly_cand_score_gguf: unsupported fmt %d\n", fmt); exit(2);
    }
}

}  // namespace gq
}  // namespace hy4
