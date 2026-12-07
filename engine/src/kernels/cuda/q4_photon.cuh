// q4_photon.cuh - Opt-in Modern Hopfield (PHOTON) Zero-Drop Residual & Pure-PHOTON
// attention for Strata Qwen4 (q4_lite) QSA layers. 100% CUDA/HIP-Graph safe, 0 prefill overhead.
// Supports NVIDIA CUDA (Wave32) and AMD HIP/ROCm (gfx1151 Strix Halo, gfx1201 RX 9070,
// and Wave64 targets such as gfx906 / CDNA via explicit 32-lane sub-warp shuffles).
//
// CLI switches (all off by default -> stock QSA untouched bit-for-bit; compile-guarded by -DSTRATA_PHOTON=ON):
//   --qsa-photon                   add m=2 Hopfield atoms for all unselected 64-tok blocks
//   --qsa-photon-alpha F           log-weight scale alpha for Hopfield residual (default 1.0)
//   --qsa-photon-topk N            clamp QSA raw selection budget (e.g. 256, 512, 1024)
//   --photon-offload               place raw QSA KV pools in pinned host-mapped memory
#pragma once
// System headers (<cuda_fp16.h>, <cuda_runtime.h>, <mutex>, <unordered_map>, etc.)
// are included at file scope by qsa_decode_attn.cu before entering namespace strata::kernels.

constexpr int Q4P_BLK = 64;             // 64 tokens per PHOTON page (= 16 QSA 4-tok blocks)
constexpr int Q4P_M = 2;                // 2 Modern Hopfield atoms per 64-token block
constexpr int Q4P_MAX_BLKS = 8192;      // supports up to 524,288 tokens (512K) per layer
constexpr int Q4P_SPLITS_HI = 32;       // 32 splits for n_q <= 5: 64..128 CTAs saturate RX 9070 (56 CU) & Strix Halo (40 CU)
constexpr int Q4P_SPLITS_LO = 16;       // 16 splits for batch verify n_q = 6..16: 64..128 tiled CTAs, 2x less merge traffic
constexpr int Q4P_MAX_NQ = 16;          // max queries in a single decode/verify batch (matches HIP max T=16)
constexpr int Q4P_SCRATCH_SLOTS = 256;  // max(5 * 32, 16 * 16) = 256 slots across all layers (shared scratch)
constexpr int Q4P_SYNC_GRID_X = 64;     // 64 * 2 kvh = 128 CTAs: saturates 40-56 CUs while halving no-op launch overhead

// Explicit 32-lane sub-warp lane exchange:
// - AMD HIP Wave32 (gfx103x, gfx1151 Strix Halo, gfx1201 RX 9070): register-only v_permlanex16 + DPP row_xmask
//   (avoids ds_bpermute LDS round-trips; bit-identical pairing order 16, 8, 4, 2, 1).
// - AMD HIP Wave64 (gfx906, CDNA, -mwavefrontsize64): __shfl_xor(..., 32) sub-warp safe.
// - NVIDIA CUDA: __shfl_xor_sync(0xffffffffu, ...).
template <int O>
__device__ __forceinline__ int q4p_xmov32_i32(int v) {
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906) && \
    (!defined(__AMDGCN_WAVEFRONT_SIZE) || (__AMDGCN_WAVEFRONT_SIZE == 32))
    if constexpr (O == 16) {
        return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
    } else {
        return __builtin_amdgcn_update_dpp(0, v, 0x160 | O, 0xf, 0xf, false);
    }
#elif defined(__HIPCC__)
    return __shfl_xor(v, O, 32);
#else
    return __shfl_xor_sync(0xffffffffu, v, O);
#endif
}

template <int O>
__device__ __forceinline__ float q4p_xmov32_f32(float v) {
    return __int_as_float(q4p_xmov32_i32<O>(__float_as_int(v)));
}

__device__ __forceinline__ float q4p_subwarp32_sum(float v) {
    v += q4p_xmov32_f32<16>(v);
    v += q4p_xmov32_f32<8>(v);
    v += q4p_xmov32_f32<4>(v);
    v += q4p_xmov32_f32<2>(v);
    v += q4p_xmov32_f32<1>(v);
    return v;
}

__device__ __forceinline__ float q4p_subwarp32_max(float v) {
    v = fmaxf(v, q4p_xmov32_f32<16>(v));
    v = fmaxf(v, q4p_xmov32_f32<8>(v));
    v = fmaxf(v, q4p_xmov32_f32<4>(v));
    v = fmaxf(v, q4p_xmov32_f32<2>(v));
    v = fmaxf(v, q4p_xmov32_f32<1>(v));
    return v;
}

template <int O>
__device__ __forceinline__ void q4p_argmax_step(float& bv, int& bi) {
    const float ov = q4p_xmov32_f32<O>(bv);
    const int oi = q4p_xmov32_i32<O>(bi);
    if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
    }
}

__device__ __forceinline__ void q4p_subwarp32_argmax(float& bv, int& bi) {
    q4p_argmax_step<16>(bv, bi);
    q4p_argmax_step<8>(bv, bi);
    q4p_argmax_step<4>(bv, bi);
    q4p_argmax_step<2>(bv, bi);
    q4p_argmax_step<1>(bv, bi);
}

__device__ __forceinline__ int q4p_popc64(uint64_t x) {
    return __popcll(static_cast<unsigned long long>(x));
}

struct Q4PhotonCfg {
    int topk = 0;            // 0 = stock (2048)
    bool residual = false;   // Zero-Drop QSA Hopfield residual
    bool pure = false;       // Pure PHOTON routing (ignores QSA ids)
    float alpha = 1.0f;      // residual mass multiplier
    float open_frac = 0.05f; // fraction of blocks opened raw in PURE mode
    int min_open = 8;        // minimum raw blocks in PURE mode (512 tokens)
    int sink_blks = 2;       // always keep first 2 blocks (128 sink tokens) raw in PURE
    int recent_blks = 4;     // always keep last 4 blocks (256 recent tokens) raw in PURE
};

inline Q4PhotonCfg& q4_photon_cfg_mut() {
    static Q4PhotonCfg cfg;
    return cfg;
}
inline const Q4PhotonCfg& q4_photon_cfg() {
    return q4_photon_cfg_mut();
}

// Concurrent auxiliary stream overlap between QSA raw chunk attention and PHOTON Hopfield atom scan
// inside CUDA/HIP Graphs (fork via ev_fork, join via ev_done before q4_photon_merge_kernel).
// On ROCm HIP Graphs (gfx1201), cross-stream event fork/join inside captured graphs stalls AQL queues
// (2.8x slower decode), so HIP defaults OFF (opt-in via STRATA_PHOTON_OVERLAP=1); CUDA defaults ON.
inline bool q4_photon_overlap_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_PHOTON_OVERLAP");
#if defined(__HIPCC__)
        return (e != nullptr && e[0] == '1' && e[1] == '\0');
#else
        return !(e != nullptr && e[0] == '0' && e[1] == '\0');
#endif
    }();
    return on;
}

// Per-device shared scratch across all QSA layers (layers execute sequentially on the same stream).
// Eliminates ~76 MiB of duplicated per-layer atom_acc/m/l + unused PURE buffers on 10-layer q4_lite.
struct Q4PhotonScratch {
    float* atom_acc = nullptr;   // [Q4P_SCRATCH_SLOTS, HKV, G, HD]
    float* atom_m = nullptr;     // [Q4P_SCRATCH_SLOTS, HKV, G]
    float* atom_l = nullptr;     // [Q4P_SCRATCH_SLOTS, HKV, G]
    float* blk_scores = nullptr; // [Q4P_MAX_NQ, Q4P_MAX_BLKS] (allocated only when cfg.pure)
    int32_t* top_blks = nullptr; // [Q4P_MAX_NQ, Q4P_MAX_BLKS] (allocated only when cfg.pure)
    cudaStream_t aux_stream = nullptr; // non-blocking auxiliary stream for graph-safe fork/join overlap
    cudaEvent_t ev_fork = nullptr;
    cudaEvent_t ev_done = nullptr;
};

struct Q4PhotonBank {
    __half* ak = nullptr;        // [max_blks, HKV, Q4P_M, HD]
    __half* av = nullptr;        // [max_blks, HKV, Q4P_M, HD]
    float* alw = nullptr;        // [max_blks, HKV, Q4P_M]
    int32_t* d_built = nullptr;  // [2]: [0] = built 64-tok blocks, [1] = last_n_kv (for exact rollback detection)
    float* atom_acc = nullptr;   // borrowed from device-shared Q4PhotonScratch
    float* atom_m = nullptr;     // borrowed from device-shared Q4PhotonScratch
    float* atom_l = nullptr;     // borrowed from device-shared Q4PhotonScratch
    float* blk_scores = nullptr; // borrowed (nullptr unless cfg.pure)
    int32_t* top_blks = nullptr; // borrowed (nullptr unless cfg.pure)
    cudaStream_t aux_stream = nullptr; // borrowed from device-shared Q4PhotonScratch
    cudaEvent_t ev_fork = nullptr;
    cudaEvent_t ev_done = nullptr;
    int max_blks = Q4P_MAX_BLKS;
    int n_kv_heads = 0;
    int head_dim = 0;
    // Optional host-mapped KV pointers for --kv-resident / Hybrid Hot-KV VRAM Window (all 4 KV formats)
    KvHostPools host{};
    int64_t host_page_size = 4;
};

// Per-slot bank pointers passed by value to batched multi-slot PHOTON kernels (qsa_decode_attn_slots).
struct Q4PhotonSlotBanks {
    __half* ak[kQsaAttnMaxSlots];
    __half* av[kQsaAttnMaxSlots];
    float* alw[kQsaAttnMaxSlots];
    int32_t* d_built[kQsaAttnMaxSlots];
    KvHostPools host[kQsaAttnMaxSlots];
    int max_blks[kQsaAttnMaxSlots];
};
static_assert(sizeof(Q4PhotonSlotBanks) <= 1024, "Q4PhotonSlotBanks fits comfortably in kernel params");

struct Q4PhotonSlotMaxBlks {
    int max_blks[kQsaAttnMaxSlots];
};

struct Q4PhotonRegistry {
    std::mutex mu;
    std::unordered_map<const int32_t*, Q4PhotonBank*> banks;
    std::unordered_map<uint64_t, Q4PhotonScratch*> scratches;

    Q4PhotonBank* find(const int32_t* key) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = banks.find(key);
        return it == banks.end() ? nullptr : it->second;
    }

    Q4PhotonScratch* get_or_create_scratch_locked(int dev, int n_kv_heads, int head_dim, int g_heads, bool need_pure) {
        const uint64_t skey = ((uint64_t) (dev & 0xff) << 48) |
                              ((uint64_t) (n_kv_heads & 0xffff) << 32) |
                              ((uint64_t) (g_heads & 0xffff) << 16) |
                              (uint64_t) (head_dim & 0xffff);
        auto it = scratches.find(skey);
        Q4PhotonScratch* sc = (it != scratches.end()) ? it->second : nullptr;
        auto alloc_ok = [](cudaError_t e, const char* what) -> bool {
            if (e != cudaSuccess) {
                std::fprintf(stderr, "strata: q4_photon scratch alloc failed (%s): %s\n", what, cudaGetErrorString(e));
                return false;
            }
            return true;
        };
        if (!sc) {
            sc = new Q4PhotonScratch();
            const size_t acc_elems = (size_t) Q4P_SCRATCH_SLOTS * n_kv_heads * g_heads * head_dim;
            const size_t ml_elems = (size_t) Q4P_SCRATCH_SLOTS * n_kv_heads * g_heads;
            bool ok = true;
            ok = ok && alloc_ok(cudaMalloc(&sc->atom_acc, acc_elems * sizeof(float)), "shared atom_acc");
            ok = ok && alloc_ok(cudaMalloc(&sc->atom_m, ml_elems * sizeof(float)), "shared atom_m");
            ok = ok && alloc_ok(cudaMalloc(&sc->atom_l, ml_elems * sizeof(float)), "shared atom_l");
            if (!ok) {
                if (sc->atom_acc) cudaFree(sc->atom_acc);
                if (sc->atom_m) cudaFree(sc->atom_m);
                if (sc->atom_l) cudaFree(sc->atom_l);
                delete sc;
                return nullptr;
            }
            // Pre-create auxiliary non-blocking stream and timing-disabled events once per device
            // (must happen before CUDA/HIP Graph capture; failure gracefully falls back to sequential).
            if (cudaStreamCreateWithFlags(&sc->aux_stream, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&sc->ev_fork, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&sc->ev_done, cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                if (sc->ev_done) { cudaEventDestroy(sc->ev_done); sc->ev_done = nullptr; }
                if (sc->ev_fork) { cudaEventDestroy(sc->ev_fork); sc->ev_fork = nullptr; }
                if (sc->aux_stream) { cudaStreamDestroy(sc->aux_stream); sc->aux_stream = nullptr; }
            }
            scratches[skey] = sc;
        }
        if (need_pure && !sc->blk_scores) {
            bool ok = true;
            ok = ok && alloc_ok(cudaMalloc(&sc->blk_scores, (size_t) Q4P_MAX_NQ * Q4P_MAX_BLKS * sizeof(float)),
                                "shared blk_scores");
            ok = ok && alloc_ok(cudaMalloc(&sc->top_blks, (size_t) Q4P_MAX_NQ * Q4P_MAX_BLKS * sizeof(int32_t)),
                                "shared top_blks");
            if (!ok) {
                if (sc->blk_scores) { cudaFree(sc->blk_scores); sc->blk_scores = nullptr; }
                if (sc->top_blks) { cudaFree(sc->top_blks); sc->top_blks = nullptr; }
                return nullptr;
            }
        }
        return sc;
    }

    Q4PhotonBank* get_or_create(const int32_t* key, int n_kv_heads, int head_dim, int g_heads, int64_t max_cells = 0) {
        std::lock_guard<std::mutex> lk(mu);
        int max_blks = Q4P_MAX_BLKS;
        if (max_cells > 0) {
            const int64_t req = (max_cells + Q4P_BLK - 1) / Q4P_BLK;
            max_blks = (int) (req < 1 ? 1 : (req > Q4P_MAX_BLKS ? Q4P_MAX_BLKS : req));
        }
        auto it = banks.find(key);
        if (it != banks.end()) {
            Q4PhotonBank* existing = it->second;
            if (existing->max_blks >= max_blks && existing->n_kv_heads == n_kv_heads && existing->head_dim == head_dim) {
                return existing;
            }
            if (existing->ak) cudaFree(existing->ak);
            if (existing->av) cudaFree(existing->av);
            if (existing->alw) cudaFree(existing->alw);
            if (existing->d_built) cudaFree(existing->d_built);
            delete existing;
            banks.erase(it);
        }

        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            dev = 0;
        }
        const bool need_pure = q4_photon_cfg().pure;
        Q4PhotonScratch* sc = get_or_create_scratch_locked(dev, n_kv_heads, head_dim, g_heads, need_pure);
        if (!sc) return nullptr;

        auto* b = new Q4PhotonBank();
        b->max_blks = max_blks;
        b->n_kv_heads = n_kv_heads;
        b->head_dim = head_dim;
        b->atom_acc = sc->atom_acc;
        b->atom_m = sc->atom_m;
        b->atom_l = sc->atom_l;
        b->blk_scores = sc->blk_scores;
        b->top_blks = sc->top_blks;
        b->aux_stream = sc->aux_stream;
        b->ev_fork = sc->ev_fork;
        b->ev_done = sc->ev_done;

        const size_t atom_elems = (size_t) max_blks * n_kv_heads * Q4P_M * head_dim;
        const size_t lw_elems = (size_t) max_blks * n_kv_heads * Q4P_M;
        auto alloc_ok = [](cudaError_t e, const char* what) -> bool {
            if (e != cudaSuccess) {
                std::fprintf(stderr, "strata: q4_photon alloc failed (%s): %s\n", what, cudaGetErrorString(e));
                return false;
            }
            return true;
        };
        bool ok = true;
        ok = ok && alloc_ok(cudaMalloc(&b->ak, atom_elems * sizeof(__half)), "ak");
        ok = ok && alloc_ok(cudaMalloc(&b->av, atom_elems * sizeof(__half)), "av");
        ok = ok && alloc_ok(cudaMalloc(&b->alw, lw_elems * sizeof(float)), "alw");
        ok = ok && alloc_ok(cudaMalloc(&b->d_built, 2 * sizeof(int32_t)), "d_built");
        ok = ok && alloc_ok(cudaMemset(b->d_built, 0, 2 * sizeof(int32_t)), "d_built memset");
        if (!ok) {
            if (b->ak) cudaFree(b->ak);
            if (b->av) cudaFree(b->av);
            if (b->alw) cudaFree(b->alw);
            if (b->d_built) cudaFree(b->d_built);
            delete b;
            return nullptr;
        }
        banks[key] = b;
        return b;
    }

    void invalidate(const int32_t* key, cudaStream_t st) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = banks.find(key);
        if (it != banks.end() && it->second->d_built) {
            cudaMemsetAsync(it->second->d_built, 0, 2 * sizeof(int32_t), st);
        }
    }

    void set_host(const int32_t* key, const KvHostPools& h, int64_t ps) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = banks.find(key);
        if (it != banks.end()) {
            it->second->host = h;
            it->second->host_page_size = ps;
        }
    }
};

inline Q4PhotonRegistry& q4_photon_reg() {
    static Q4PhotonRegistry r;
    return r;
}

inline void q4_photon_invalidate_page_table(const int32_t* page_table, void* stream) {
    const auto& cfg = q4_photon_cfg();
    if (!cfg.residual && !cfg.pure) return;
    if (!page_table) return;
    q4_photon_reg().invalidate(page_table, (cudaStream_t) stream);
}

// Helper: load 1 scalar K or V element for cell `cell` using LDS-cached physical page `ppage`.
// Returns false if page is non-resident and no host fallback exists.
// Under --photon-offload, p.page_table is identity (ppage >= 0) and p.k_pool/v_pool/k_q/v_q/k_q4/v_q4
// are device-mapped pinned host pointers, so all 4 KV_MODE formats read directly over PCIe/GTT/UMA.
template <int KV_MODE>
__device__ __forceinline__ bool q4p_load1_ppage(const QsaAttnPools& p, const KvHostPools& host,
                                                bool value, int lpage, int off,
                                                int ppage, int kvh, int n_kv_heads, int page_size, int d,
                                                float& out) {
    if (ppage < 0) {
        const long long hrow = ((long long) lpage * n_kv_heads + kvh) * page_size + off;
        if constexpr (KV_MODE == 0) {
            const uint16_t* hp = value ? host.v_pool : host.k_pool;
            if (hp) {
                out = __half2float(__ushort_as_half(__ldg(hp + hrow * HD + d)));
                return true;
            }
        } else if constexpr (KV_MODE == 1) {
            const int8_t* codes = value ? host.v_q : host.k_q;
            const uint16_t* scales = value ? host.v_scale : host.k_scale;
            if (codes && scales) {
                const float sc = __half2float(__ushort_as_half(__ldg(scales + hrow * (HD / KV_Q8_GROUP) + d / KV_Q8_GROUP)));
                out = (float) __ldg(codes + hrow * HD + d) * sc;
                return true;
            }
        } else if constexpr (KV_MODE == 3) {
            if (!value) {
                if (host.k_q && host.k_scale) {
                    const float sc = __half2float(__ushort_as_half(__ldg(host.k_scale + hrow * (HD / KV_Q8_GROUP) + d / KV_Q8_GROUP)));
                    out = (float) __ldg(host.k_q + hrow * HD + d) * sc;
                    return true;
                }
            } else {
                if (host.v_q4) {
                    constexpr int bph = (HD / QK4_0) * sizeof(block_q4_0);
                    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(host.v_q4 + hrow * bph) + (d / QK4_0);
                    const int rem = d % QK4_0;
                    const uint8_t byte = __ldg(blk->qs + (rem < 16 ? rem : (rem - 16)));
                    const int nib = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
                    out = (float) nib * __half2float(__ushort_as_half(__ldg(&blk->d)));
                    return true;
                }
            }
        } else {
            const uint8_t* ptr = value ? host.v_q4 : host.k_q4;
            if (ptr) {
                constexpr int bph = (HD / QK4_0) * sizeof(block_q4_0);
                const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(ptr + hrow * bph) + (d / QK4_0);
                const int rem = d % QK4_0;
                const uint8_t byte = __ldg(blk->qs + (rem < 16 ? rem : (rem - 16)));
                const int nib = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
                out = (float) nib * __half2float(__ushort_as_half(__ldg(&blk->d)));
                return true;
            }
        }
        out = 0.0f;
        return false;
    }
    const long long row = ((long long) ppage * n_kv_heads + kvh) * page_size + off;
    if constexpr (KV_MODE == 0) {
        const uint16_t* base = value ? p.v_pool : p.k_pool;
        out = __half2float(__ushort_as_half(__ldg(base + row * HD + d)));
    } else if constexpr (KV_MODE == 1) {
        const int8_t* codes = value ? p.v_q : p.k_q;
        const uint16_t* scales = value ? p.v_scale : p.k_scale;
        const float sc = __half2float(__ushort_as_half(__ldg(scales + row * (HD / KV_Q8_GROUP) + d / KV_Q8_GROUP)));
        out = (float) __ldg(codes + row * HD + d) * sc;
    } else if constexpr (KV_MODE == 3) {
        if (!value) {
            const float sc = __half2float(__ushort_as_half(__ldg(p.k_scale + row * (HD / KV_Q8_GROUP) + d / KV_Q8_GROUP)));
            out = (float) __ldg(p.k_q + row * HD + d) * sc;
        } else {
            constexpr int bph = (HD / QK4_0) * sizeof(block_q4_0);
            const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + row * bph) + (d / QK4_0);
            const int rem = d % QK4_0;
            const uint8_t byte = __ldg(blk->qs + (rem < 16 ? rem : (rem - 16)));
            const int nib = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
            out = (float) nib * __half2float(__ushort_as_half(__ldg(&blk->d)));
        }
    } else {
        constexpr int bph = (HD / QK4_0) * sizeof(block_q4_0);
        const uint8_t* ptr = value ? p.v_q4 : p.k_q4;
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(ptr + row * bph) + (d / QK4_0);
        const int rem = d % QK4_0;
        const uint8_t byte = __ldg(blk->qs + (rem < 16 ? rem : (rem - 16)));
        const int nib = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
        out = (float) nib * __half2float(__ushort_as_half(__ldg(&blk->d)));
    }
    return true;
}

// Shared device body for Hopfield atom construction over block range [start, target).
// Used by both decode lazy sync and prefill incremental VRAM-staged atom building (bit-identical).
// Block: 256 (1 thread per head_dim, 8 logical 32-lane sub-warps).
template <int KV_MODE>
__device__ __forceinline__ void q4_photon_build_blocks_range(
        const QsaAttnPools& p, const KvHostPools& host,
        int start, int target, int n_kv_heads, int page_size,
        __half* __restrict__ ak, __half* __restrict__ av, float* __restrict__ alw) {
    if (start >= target) return;
    const int kvh = blockIdx.y;
    const int d = threadIdx.x;
    const int warp = d >> 5;
    const int lane = d & 31;

    __shared__ float s_mat[Q4P_BLK][8];
    __shared__ int32_t s_ppage[Q4P_BLK];
    __shared__ uint8_t s_assign[Q4P_BLK];
    __shared__ int s_far_idx;
    __shared__ int s_cnt1;

    const bool ps4 = (page_size == 4);
    for (int blk = start + blockIdx.x; blk < target; blk += gridDim.x) {
        const int c0 = blk * Q4P_BLK;
        const int p0 = ps4 ? (c0 >> 2) : (c0 / page_size);
        const int p1 = ps4 ? ((c0 + Q4P_BLK - 1) >> 2) : ((c0 + Q4P_BLK - 1) / page_size);
        const int n_blk_pages = p1 - p0 + 1;
        if (d < n_blk_pages) {
            s_ppage[d] = __ldg(p.page_table + p0 + d);
        }
        __syncthreads();

        // Load 64 K values into packed __half2 registers (32 VGPR, static indices -> zero VGPR spills)
        __half2 ks_h2[Q4P_BLK / 2];
        float mu = 0.0f;
        int valid_cnt = 0;
#pragma unroll
        for (int p2 = 0; p2 < Q4P_BLK / 2; ++p2) {
            const int c_a = c0 + 2 * p2;
            const int lp_a = ps4 ? (c_a >> 2) : (c_a / page_size);
            const int off_a = ps4 ? (c_a & 3) : (c_a - lp_a * page_size);
            float kv0 = 0.0f;
            if (q4p_load1_ppage<KV_MODE>(p, host, false, lp_a, off_a,
                                         s_ppage[lp_a - p0], kvh, n_kv_heads, page_size, d, kv0)) {
                mu += kv0;
                ++valid_cnt;
            }
            const int c_b = c_a + 1;
            const int lp_b = ps4 ? (c_b >> 2) : (c_b / page_size);
            const int off_b = ps4 ? (c_b & 3) : (c_b - lp_b * page_size);
            float kv1 = 0.0f;
            if (q4p_load1_ppage<KV_MODE>(p, host, false, lp_b, off_b,
                                         s_ppage[lp_b - p0], kvh, n_kv_heads, page_size, d, kv1)) {
                mu += kv1;
                ++valid_cnt;
            }
            ks_h2[p2] = __floats2half2_rn(kv0, kv1);
        }
        const float inv_n = valid_cnt > 0 ? (1.0f / (float) valid_cnt) : 0.0f;
        mu *= inv_n;

        // Pass 1: squared distance from mean for all 64 tokens (0 barriers inside loop)
#pragma unroll
        for (int p2 = 0; p2 < Q4P_BLK / 2; ++p2) {
            const float2 kf = __half22float2(ks_h2[p2]);
            const float d0 = kf.x - mu;
            const float d1 = kf.y - mu;
            const float s0 = q4p_subwarp32_sum(d0 * d0);
            const float s1 = q4p_subwarp32_sum(d1 * d1);
            if (lane == 0) {
                s_mat[2 * p2][warp] = s0;
                s_mat[2 * p2 + 1][warp] = s1;
            }
        }
        __syncthreads();

        // Sub-warp 0 (t < 32) sums all 64 tokens in parallel (2 tokens/lane) and reduces argmax in registers
        if (d < 32) {
            float t0 = 0.0f, t1 = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                t0 += s_mat[d][w];
                t1 += s_mat[d + 32][w];
            }
            float bv = t0;
            int bi = d;
            if (t1 > bv) {
                bv = t1;
                bi = d + 32;
            }
            q4p_subwarp32_argmax(bv, bi);
            if (d == 0) s_far_idx = bi;
        }
        __syncthreads();

        // Reload only the 1 furthest token (L1/L2 hit) to avoid dynamic indexing into ks_h2[32]
        const int far_c = c0 + s_far_idx;
        const int far_lp = ps4 ? (far_c >> 2) : (far_c / page_size);
        const int far_off = ps4 ? (far_c & 3) : (far_c - far_lp * page_size);
        float k_far = 0.0f;
        q4p_load1_ppage<KV_MODE>(p, host, false, far_lp, far_off,
                                 s_ppage[far_lp - p0], kvh, n_kv_heads, page_size, d, k_far);
        const float axis = k_far - mu;

        // Pass 2: project all 64 tokens onto split axis (0 barriers inside loop)
#pragma unroll
        for (int p2 = 0; p2 < Q4P_BLK / 2; ++p2) {
            const float2 kf = __half22float2(ks_h2[p2]);
            const float p0v = q4p_subwarp32_sum((kf.x - mu) * axis);
            const float p1v = q4p_subwarp32_sum((kf.y - mu) * axis);
            if (lane == 0) {
                s_mat[2 * p2][warp] = p0v;
                s_mat[2 * p2 + 1][warp] = p1v;
            }
        }
        __syncthreads();

        // Sub-warp 0 assigns cluster bits for all 64 tokens and computes cnt1 in registers
        if (d < 32) {
            float t0 = 0.0f, t1 = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                t0 += s_mat[d][w];
                t1 += s_mat[d + 32][w];
            }
            const uint8_t a0 = (t0 >= 0.0f) ? 1u : 0u;
            const uint8_t a1 = (t1 >= 0.0f) ? 1u : 0u;
            s_assign[d] = a0;
            s_assign[d + 32] = a1;
            const int c_sum = (int) q4p_subwarp32_sum((float) (a0 + a1));
            if (d == 0) s_cnt1 = c_sum;
        }
        __syncthreads();

        const int cnt1 = s_cnt1;
        const int cnt0 = Q4P_BLK - cnt1;
        float k0 = 0.0f, k1 = 0.0f, v0 = 0.0f, v1 = 0.0f;
#pragma unroll
        for (int p2 = 0; p2 < Q4P_BLK / 2; ++p2) {
            const float2 kf = __half22float2(ks_h2[p2]);
            const int c_a = c0 + 2 * p2;
            const int lp_a = ps4 ? (c_a >> 2) : (c_a / page_size);
            const int off_a = ps4 ? (c_a & 3) : (c_a - lp_a * page_size);
            float vv0 = 0.0f;
            q4p_load1_ppage<KV_MODE>(p, host, true, lp_a, off_a,
                                     s_ppage[lp_a - p0], kvh, n_kv_heads, page_size, d, vv0);
            if (s_assign[2 * p2]) { k1 += kf.x; v1 += vv0; }
            else { k0 += kf.x; v0 += vv0; }

            const int c_b = c_a + 1;
            const int lp_b = ps4 ? (c_b >> 2) : (c_b / page_size);
            const int off_b = ps4 ? (c_b & 3) : (c_b - lp_b * page_size);
            float vv1 = 0.0f;
            q4p_load1_ppage<KV_MODE>(p, host, true, lp_b, off_b,
                                     s_ppage[lp_b - p0], kvh, n_kv_heads, page_size, d, vv1);
            if (s_assign[2 * p2 + 1]) { k1 += kf.y; v1 += vv1; }
            else { k0 += kf.y; v0 += vv1; }
        }

        const size_t base = ((size_t) blk * n_kv_heads + kvh) * Q4P_M;
        const float inv0 = cnt0 > 0 ? (1.0f / (float) cnt0) : 0.0f;
        const float inv1 = cnt1 > 0 ? (1.0f / (float) cnt1) : 0.0f;
        ak[(base + 0) * HD + d] = __float2half(k0 * inv0);
        av[(base + 0) * HD + d] = __float2half(v0 * inv0);
        ak[(base + 1) * HD + d] = __float2half(k1 * inv1);
        av[(base + 1) * HD + d] = __float2half(v1 * inv1);
        if (d == 0) {
            alw[base + 0] = cnt0 > 0 ? logf((float) cnt0) : -1e20f;
            alw[base + 1] = cnt1 > 0 ? logf((float) cnt1) : -1e20f;
        }
    }
}

// Device body for fixed-grid CUDA/HIP-graph-safe Hopfield atom builder (decode lazy sync).
template <int KV_MODE>
__device__ __forceinline__ void q4_photon_sync_atoms_body(
        const QsaAttnPools& p, const KvHostPools& host,
        int n_kv, int n_kv_heads, int page_size, int max_blks,
        const int32_t* __restrict__ d_built, __half* __restrict__ ak, __half* __restrict__ av,
        float* __restrict__ alw) {
    int target = n_kv / Q4P_BLK;
    if (target > max_blks) target = max_blks;
    const int built = d_built[0];
    const int last_nkv = d_built[1];
    int start = built;
    if (built == 0 || target < built) {
        start = (built == 0) ? 0 : max(0, target - 1);
    } else if (target == built) {
        if (target > 0 && n_kv <= last_nkv) start = target - 1;
        else return;
    }
    q4_photon_build_blocks_range<KV_MODE>(p, host, start, target, n_kv_heads, page_size, ak, av, alw);
}

// Incremental prefill Hopfield atom builder: builds newly completed 64-tok blocks [min(d_built[0], first_blk), target)
// directly from hot VRAM staging/resident pools right after kv_append, eliminating first-decode PCIe re-read.
template <int KV_MODE>
__global__ void __launch_bounds__(HD) q4_photon_prefill_sync_atoms_kernel(
        QsaAttnPools src_pools, KvHostPools host,
        int first_blk, int target, int n_kv_heads, int page_size,
        const int32_t* __restrict__ d_built, __half* __restrict__ ak, __half* __restrict__ av,
        float* __restrict__ alw) {
    const int built = d_built[0];
    const int start = (built < first_blk) ? built : first_blk;
    q4_photon_build_blocks_range<KV_MODE>(src_pools, host, start, target, n_kv_heads, page_size, ak, av, alw);
}

__global__ void q4_photon_prefill_commit_kernel(int32_t* __restrict__ d_built, int target, int n_kv) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        d_built[0] = target;
        d_built[1] = n_kv > 0 ? (n_kv - 1) : 0;
    }
}

// Single-pool sync kernel: Grid (Q4P_SYNC_GRID_X, n_kv_heads), Block 256.
template <int KV_MODE>
__global__ void __launch_bounds__(HD) q4_photon_sync_atoms_kernel(
        QsaAttnPools p, KvHostPools host,
        const int32_t* __restrict__ steps, int n_q, int n_kv_heads, int page_size, int max_blks,
        const int32_t* __restrict__ d_built, __half* __restrict__ ak, __half* __restrict__ av,
        float* __restrict__ alw) {
    const int n_kv = __ldg(steps + (size_t) (n_q - 1) * kStepCount + kStepNKv);
    q4_photon_sync_atoms_body<KV_MODE>(p, host, n_kv, n_kv_heads, page_size, max_blks,
                                       d_built, ak, av, alw);
}

// Multi-slot batched sync kernel (qsa_decode_attn_slots): Grid (Q4P_SYNC_GRID_X, n_kv_heads, n_q), Block 256.
template <int KV_MODE>
__global__ void __launch_bounds__(HD) q4_photon_sync_atoms_slots_kernel(
        QsaAttnSlotPools ps, Q4PhotonSlotBanks sb, const int32_t* __restrict__ steps,
        int n_kv_heads, int page_size) {
    const int qi = blockIdx.z;
    const int n_kv = __ldg(steps + (size_t) qi * kStepCount + kStepNKv);
    q4_photon_sync_atoms_body<KV_MODE>(ps.p[qi], sb.host[qi], n_kv,
                                       n_kv_heads, page_size, sb.max_blks[qi],
                                       sb.d_built[qi], sb.ak[qi], sb.av[qi], sb.alw[qi]);
}

// Query-tiled GQA-shared Hopfield atom residual pass over all unselected 64-tok blocks.
// Also commits d_built[0..1] from CTA (0,0,0) thread 0 (eliminating the standalone commit_built kernel).
// Grid: (SPLITS, n_kv_heads, ceil(n_q / QT)), Block: 256 (8 logical 32-lane sub-warps).
// Round 2 optimizations:
//   - Tiles QT queries (QT=4 for DFlash2 verify n_q>=4 with G<=8; QT=2 for n_q=2..3 or G>8) in one CTA:
//     loads each Hopfield atom ak/av ONCE via 128-bit uint4 __ldg and reuses across all QT queries in registers
//     (4x less atom memory bandwidth for --spec 8, bit-identical per-query results).
//   - Hoists log_adj per query out of the a=0..Q4P_M-1 loop (2x fewer logf() calls on partial blocks).
template <int SPLITS, int QT>
__global__ void __launch_bounds__(HD) q4_photon_atom_chunks_kernel(
        const float* __restrict__ q, const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
        const __half* __restrict__ ak, const __half* __restrict__ av, const float* __restrict__ alw,
        int n_kv_heads, int cap, int n_q, int max_blks, float scale, float log_alpha,
        int32_t* __restrict__ d_built,
        float* __restrict__ atom_acc, float* __restrict__ atom_m, float* __restrict__ atom_l) {
    static_assert(SPLITS == 16 || SPLITS == 32, "SPLITS must be 16 or 32");
    static_assert(QT == 1 || QT == 2 || QT == 4, "QT must be 1, 2, or 4");
    constexpr int SPLITS_SHIFT = (SPLITS == 32) ? 5 : 4;
    constexpr int MAX_LOCAL_BLKS = Q4P_MAX_BLKS / SPLITS;

    const int split = blockIdx.x;
    const int kvh = blockIdx.y;
    const int q0 = blockIdx.z * QT;
    const int t = threadIdx.x;

    // Fused commit_built: runs after q4_photon_sync_atoms_kernel completes on the same stream.
    if (split == 0 && kvh == 0 && blockIdx.z == 0 && t == 0) {
        const int last_nkv = __ldg(steps + (size_t) (n_q - 1) * kStepCount + kStepNKv);
        int target = last_nkv / Q4P_BLK;
        if (target > max_blks) target = max_blks;
        d_built[0] = target;
        d_built[1] = last_nkv;
    }

    int width_q[QT];
    int n_pblks_q[QT];
    int n_local_q[QT];
    bool active_q[QT];
    int max_n_local = 0;
    bool any_q_active = false;
#pragma unroll
    for (int qj = 0; qj < QT; ++qj) {
        const int qi = q0 + qj;
        if (qi < n_q) {
            const int32_t* st = steps + (size_t) qi * kStepCount;
            const int n_kv = __ldg(st + kStepNKv);
            const int width = __ldg(st + kStepWidth);
            int n_pblks = n_kv / Q4P_BLK;
            if (n_pblks > max_blks) n_pblks = max_blks;
            const int n_local = (split < n_pblks) ? (((n_pblks - 1 - split) >> SPLITS_SHIFT) + 1) : 0;
            width_q[qj] = width;
            n_pblks_q[qj] = n_pblks;
            n_local_q[qj] = n_local;
            active_q[qj] = (n_local > 0 && n_kv > width);
            if (active_q[qj]) {
                any_q_active = true;
                if (n_local > max_n_local) max_n_local = n_local;
            }
        } else {
            width_q[qj] = 0;
            n_pblks_q[qj] = 0;
            n_local_q[qj] = 0;
            active_q[qj] = false;
        }
    }

    if (!any_q_active) {
        if (t < G) {
#pragma unroll
            for (int qj = 0; qj < QT; ++qj) {
                const int qi = q0 + qj;
                if (qi < n_q) {
                    const size_t out_slot = (((size_t) qi * n_kv_heads + kvh) * SPLITS + split) * G;
                    atom_m[out_slot + t] = -FLT_MAX;
                    atom_l[out_slot + t] = 0.0f;
                }
            }
        }
        return;
    }

    // Exact per-cell coverage count ONLY for blocks owned by this split (512 B .. 4 KB LDS).
    __shared__ uint32_t s_cnt[QT][MAX_LOCAL_BLKS];
#pragma unroll
    for (int qj = 0; qj < QT; ++qj) {
        if (active_q[qj]) {
            for (int li = t; li < n_local_q[qj]; li += HD) s_cnt[qj][li] = 0u;
        }
    }
    __syncthreads();

#pragma unroll
    for (int qj = 0; qj < QT; ++qj) {
        if (!active_q[qj]) continue;
        const int qi = q0 + qj;
        const int width = width_q[qj];
        const int n_pblks = n_pblks_q[qj];
        const int32_t* q_ids = ids + (size_t) qi * cap;
        const int width4 = width & ~3;
        for (int i = t * 4; i < width4; i += HD * 4) {
            const int c0 = __ldg(q_ids + i);
            const int c1 = __ldg(q_ids + i + 1);
            const int c2 = __ldg(q_ids + i + 2);
            const int c3 = __ldg(q_ids + i + 3);
            if ((c0 | c1 | c2 | c3) >= 0) {
                const int b0 = c0 >> 6;
                const int b1 = c1 >> 6;
                const int b2 = c2 >> 6;
                const int b3 = c3 >> 6;
                if (b0 == b1 && b0 == b2 && b0 == b3) {
                    if (b0 < n_pblks && (b0 & (SPLITS - 1)) == split) {
                        atomicAdd(&s_cnt[qj][b0 >> SPLITS_SHIFT], 4u);
                    }
                    continue;
                }
            }
            const int cs[4] = {c0, c1, c2, c3};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (cs[k] >= 0) {
                    const int b = cs[k] >> 6;
                    if (b < n_pblks && (b & (SPLITS - 1)) == split) {
                        atomicAdd(&s_cnt[qj][b >> SPLITS_SHIFT], 1u);
                    }
                }
            }
        }
        if (t < (width - width4)) {
            const int c = __ldg(q_ids + width4 + t);
            if (c >= 0) {
                const int b = c >> 6;
                if (b < n_pblks && (b & (SPLITS - 1)) == split) {
                    atomicAdd(&s_cnt[qj][b >> SPLITS_SHIFT], 1u);
                }
            }
        }
    }
    __syncthreads();

    const int warp = t >> 5;
    const int lane = t & 31;

    // Load G query heads for all QT queries into registers via vectorized float4 loads.
    static_assert(G <= 8 || G == 12 || G == 16, "q4_photon: G up to 16");
    constexpr int HPW = (G + 7) / 8; // heads per 32-lane sub-warp (1 for q4_lite where G=8)
    float qreg[QT][HPW][8];
    float acc[QT][HPW][8];
    float m_run[QT][HPW];
    float l_run[QT][HPW];
#pragma unroll
    for (int qj = 0; qj < QT; ++qj) {
        const int qi = q0 + qj;
        const float* q_base = q + ((size_t) qi * n_kv_heads * G + (size_t) kvh * G) * HD;
#pragma unroll
        for (int hi = 0; hi < HPW; ++hi) {
            const int h = warp + hi * 8;
            m_run[qj][hi] = -FLT_MAX;
            l_run[qj][hi] = 0.0f;
            if (active_q[qj] && h < G) {
                const float* qp = q_base + (size_t) h * HD + lane * 8;
                const float4 qv0 = __ldg(reinterpret_cast<const float4*>(qp));
                const float4 qv1 = __ldg(reinterpret_cast<const float4*>(qp + 4));
                qreg[qj][hi][0] = qv0.x; qreg[qj][hi][1] = qv0.y; qreg[qj][hi][2] = qv0.z; qreg[qj][hi][3] = qv0.w;
                qreg[qj][hi][4] = qv1.x; qreg[qj][hi][5] = qv1.y; qreg[qj][hi][6] = qv1.z; qreg[qj][hi][7] = qv1.w;
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) qreg[qj][hi][j] = 0.0f;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[qj][hi][j] = 0.0f;
        }
    }

    // Zero-barrier query-tiled atom scan: load ak/av ONCE per atom and reuse across all QT queries in registers.
    for (int li = 0; li < max_n_local; ++li) {
        int rem_q[QT];
        float log_adj_q[QT];
        bool any_rem = false;
#pragma unroll
        for (int qj = 0; qj < QT; ++qj) {
            if (active_q[qj] && li < n_local_q[qj]) {
                const int r = Q4P_BLK - (int) s_cnt[qj][li];
                rem_q[qj] = r;
                if (r > 0) {
                    any_rem = true;
                    log_adj_q[qj] = log_alpha + (r < Q4P_BLK ? logf((float) r * (1.0f / (float) Q4P_BLK)) : 0.0f);
                } else {
                    log_adj_q[qj] = 0.0f;
                }
            } else {
                rem_q[qj] = 0;
                log_adj_q[qj] = 0.0f;
            }
        }
        if (!any_rem) continue;

        const int blk = split + (li << SPLITS_SHIFT);
        const size_t base = ((size_t) blk * n_kv_heads + kvh) * Q4P_M;

#pragma unroll
        for (int a = 0; a < Q4P_M; ++a) {
            const float base_lw = __ldg(alw + base + a);
            if (base_lw <= -1e10f) continue;
            const uint4 kraw = __ldg(reinterpret_cast<const uint4*>(ak + (base + a) * HD + lane * 8));
            const uint4 vraw = __ldg(reinterpret_cast<const uint4*>(av + (base + a) * HD + lane * 8));
            const __half2* kh2 = reinterpret_cast<const __half2*>(&kraw);
            const __half2* vh2 = reinterpret_cast<const __half2*>(&vraw);
            float k8[8], v8[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 kf = __half22float2(kh2[j]);
                const float2 vf = __half22float2(vh2[j]);
                k8[2 * j] = kf.x;     k8[2 * j + 1] = kf.y;
                v8[2 * j] = vf.x;     v8[2 * j + 1] = vf.y;
            }
#pragma unroll
            for (int qj = 0; qj < QT; ++qj) {
                if (rem_q[qj] <= 0) continue;
                const float lw = base_lw + log_adj_q[qj];
                if (lw <= -1e10f) continue;
#pragma unroll
                for (int hi = 0; hi < HPW; ++hi) {
                    const int h = warp + hi * 8;
                    float dot = 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) dot = fmaf(qreg[qj][hi][j], k8[j], dot);
                    // Uniformly execute sub-warp reduction across all 8 sub-warps (Wave32 & Wave64 safe)
                    dot = q4p_subwarp32_sum(dot) * scale + lw;
                    if (h < G) {
                        // dot & m_run are identical across all 32 lanes of the sub-warp (zero branch divergence):
                        // skips 1 transcendental __expf + 8 FMULs per atom x query with bit-identical math.
                        if (dot <= m_run[qj][hi]) {
                            const float e_new = __expf(dot - m_run[qj][hi]);
                            l_run[qj][hi] += e_new;
#pragma unroll
                            for (int j = 0; j < 8; ++j) acc[qj][hi][j] = fmaf(e_new, v8[j], acc[qj][hi][j]);
                        } else {
                            const float e_old = (m_run[qj][hi] == -FLT_MAX) ? 0.0f : __expf(m_run[qj][hi] - dot);
                            l_run[qj][hi] = fmaf(l_run[qj][hi], e_old, 1.0f);
#pragma unroll
                            for (int j = 0; j < 8; ++j) acc[qj][hi][j] = fmaf(acc[qj][hi][j], e_old, v8[j]);
                            m_run[qj][hi] = dot;
                        }
                    }
                }
            }
        }
    }

#pragma unroll
    for (int qj = 0; qj < QT; ++qj) {
        const int qi = q0 + qj;
        if (qi >= n_q) continue;
        const size_t out_slot = (((size_t) qi * n_kv_heads + kvh) * SPLITS + split) * G;
#pragma unroll
        for (int hi = 0; hi < HPW; ++hi) {
            const int h = warp + hi * 8;
            if (h >= G) continue;
            if (lane == 0) {
                atom_m[out_slot + h] = m_run[qj][hi];
                atom_l[out_slot + h] = l_run[qj][hi];
            }
            if (active_q[qj]) {
                float* dst = atom_acc + (out_slot + h) * HD + lane * 8;
                *reinterpret_cast<float4*>(dst) = make_float4(acc[qj][hi][0], acc[qj][hi][1], acc[qj][hi][2], acc[qj][hi][3]);
                *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[qj][hi][4], acc[qj][hi][5], acc[qj][hi][6], acc[qj][hi][7]);
            }
        }
    }
}

// Multi-slot batched atom scan (qsa_decode_attn_slots): Grid (SPLITS, n_kv_heads, n_q), Block 256.
// Each blockIdx.z scans its own slot's Hopfield atom bank and commits its own d_built[0..1].
template <int SPLITS>
__global__ void __launch_bounds__(HD) q4_photon_atom_chunks_slots_kernel(
        const float* __restrict__ q, const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
        Q4PhotonSlotBanks sb, int n_kv_heads, int cap, float scale, float log_alpha,
        float* __restrict__ atom_acc, float* __restrict__ atom_m, float* __restrict__ atom_l) {
    static_assert(SPLITS == 16 || SPLITS == 32, "SPLITS must be 16 or 32");
    constexpr int SPLITS_SHIFT = (SPLITS == 32) ? 5 : 4;
    constexpr int MAX_LOCAL_BLKS = Q4P_MAX_BLKS / SPLITS;

    const int split = blockIdx.x;
    const int kvh = blockIdx.y;
    const int qi = blockIdx.z;
    const int t = threadIdx.x;

    const int max_blks = sb.max_blks[qi];
    const int32_t* st = steps + (size_t) qi * kStepCount;
    const int n_kv = __ldg(st + kStepNKv);
    const int width = __ldg(st + kStepWidth);
    int n_pblks = n_kv / Q4P_BLK;
    if (n_pblks > max_blks) n_pblks = max_blks;

    if (split == 0 && kvh == 0 && t == 0) {
        sb.d_built[qi][0] = n_pblks;
        sb.d_built[qi][1] = n_kv;
    }

    const size_t out_slot = (((size_t) qi * n_kv_heads + kvh) * SPLITS + split) * G;
    const int n_local = (split < n_pblks) ? (((n_pblks - 1 - split) >> SPLITS_SHIFT) + 1) : 0;
    if (n_local <= 0 || n_kv <= width) {
        if (t < G) {
            atom_m[out_slot + t] = -FLT_MAX;
            atom_l[out_slot + t] = 0.0f;
        }
        return;
    }

    __shared__ uint32_t s_cnt[MAX_LOCAL_BLKS];
    for (int li = t; li < n_local; li += HD) s_cnt[li] = 0u;
    __syncthreads();

    const int32_t* q_ids = ids + (size_t) qi * cap;
    const int width4 = width & ~3;
    for (int i = t * 4; i < width4; i += HD * 4) {
        const int c0 = __ldg(q_ids + i);
        const int c1 = __ldg(q_ids + i + 1);
        const int c2 = __ldg(q_ids + i + 2);
        const int c3 = __ldg(q_ids + i + 3);
        if ((c0 | c1 | c2 | c3) >= 0) {
            const int b0 = c0 >> 6;
            const int b1 = c1 >> 6;
            const int b2 = c2 >> 6;
            const int b3 = c3 >> 6;
            if (b0 == b1 && b0 == b2 && b0 == b3) {
                if (b0 < n_pblks && (b0 & (SPLITS - 1)) == split) {
                    atomicAdd(&s_cnt[b0 >> SPLITS_SHIFT], 4u);
                }
                continue;
            }
        }
        const int cs[4] = {c0, c1, c2, c3};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (cs[k] >= 0) {
                const int b = cs[k] >> 6;
                if (b < n_pblks && (b & (SPLITS - 1)) == split) {
                    atomicAdd(&s_cnt[b >> SPLITS_SHIFT], 1u);
                }
            }
        }
    }
    if (t < (width - width4)) {
        const int c = __ldg(q_ids + width4 + t);
        if (c >= 0) {
            const int b = c >> 6;
            if (b < n_pblks && (b & (SPLITS - 1)) == split) {
                atomicAdd(&s_cnt[b >> SPLITS_SHIFT], 1u);
            }
        }
    }
    __syncthreads();

    const int warp = t >> 5;
    const int lane = t & 31;
    constexpr int HPW = (G + 7) / 8;
    float qreg[HPW][8];
    float acc[HPW][8];
    float m_run[HPW];
    float l_run[HPW];
    const float* q_base = q + ((size_t) qi * n_kv_heads * G + (size_t) kvh * G) * HD;
#pragma unroll
    for (int hi = 0; hi < HPW; ++hi) {
        const int h = warp + hi * 8;
        m_run[hi] = -FLT_MAX;
        l_run[hi] = 0.0f;
        if (h < G) {
            const float* qp = q_base + (size_t) h * HD + lane * 8;
            const float4 qv0 = __ldg(reinterpret_cast<const float4*>(qp));
            const float4 qv1 = __ldg(reinterpret_cast<const float4*>(qp + 4));
            qreg[hi][0] = qv0.x; qreg[hi][1] = qv0.y; qreg[hi][2] = qv0.z; qreg[hi][3] = qv0.w;
            qreg[hi][4] = qv1.x; qreg[hi][5] = qv1.y; qreg[hi][6] = qv1.z; qreg[hi][7] = qv1.w;
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) qreg[hi][j] = 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[hi][j] = 0.0f;
    }

    const __half* ak = sb.ak[qi];
    const __half* av = sb.av[qi];
    const float* alw = sb.alw[qi];

    for (int li = 0; li < n_local; ++li) {
        const int rem = Q4P_BLK - (int) s_cnt[li];
        if (rem <= 0) continue;
        const int blk = split + (li << SPLITS_SHIFT);
        const float log_adj = log_alpha + (rem < Q4P_BLK ? logf((float) rem * (1.0f / (float) Q4P_BLK)) : 0.0f);
        const size_t base = ((size_t) blk * n_kv_heads + kvh) * Q4P_M;

#pragma unroll
        for (int a = 0; a < Q4P_M; ++a) {
            const float lw = __ldg(alw + base + a) + log_adj;
            if (lw <= -1e10f) continue;
            const uint4 kraw = __ldg(reinterpret_cast<const uint4*>(ak + (base + a) * HD + lane * 8));
            const uint4 vraw = __ldg(reinterpret_cast<const uint4*>(av + (base + a) * HD + lane * 8));
            const __half2* kh2 = reinterpret_cast<const __half2*>(&kraw);
            const __half2* vh2 = reinterpret_cast<const __half2*>(&vraw);
            float k8[8], v8[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 kf = __half22float2(kh2[j]);
                const float2 vf = __half22float2(vh2[j]);
                k8[2 * j] = kf.x;     k8[2 * j + 1] = kf.y;
                v8[2 * j] = vf.x;     v8[2 * j + 1] = vf.y;
            }
#pragma unroll
            for (int hi = 0; hi < HPW; ++hi) {
                const int h = warp + hi * 8;
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) dot = fmaf(qreg[hi][j], k8[j], dot);
                dot = q4p_subwarp32_sum(dot) * scale + lw;
                if (h < G) {
                    if (dot <= m_run[hi]) {
                        const float e_new = __expf(dot - m_run[hi]);
                        l_run[hi] += e_new;
#pragma unroll
                        for (int j = 0; j < 8; ++j) acc[hi][j] = fmaf(e_new, v8[j], acc[hi][j]);
                    } else {
                        const float e_old = (m_run[hi] == -FLT_MAX) ? 0.0f : __expf(m_run[hi] - dot);
                        l_run[hi] = fmaf(l_run[hi], e_old, 1.0f);
#pragma unroll
                        for (int j = 0; j < 8; ++j) acc[hi][j] = fmaf(acc[hi][j], e_old, v8[j]);
                        m_run[hi] = dot;
                    }
                }
            }
        }
    }

#pragma unroll
    for (int hi = 0; hi < HPW; ++hi) {
        const int h = warp + hi * 8;
        if (h >= G) continue;
        if (lane == 0) {
            atom_m[out_slot + h] = m_run[hi];
            atom_l[out_slot + h] = l_run[hi];
        }
        float* dst = atom_acc + (out_slot + h) * HD + lane * 8;
        *reinterpret_cast<float4*>(dst) = make_float4(acc[hi][0], acc[hi][1], acc[hi][2], acc[hi][3]);
        *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[hi][4], acc[hi][5], acc[hi][6], acc[hi][7]);
    }
}

// Unified log-sum-exp merge device body for QSA raw chunks + PHOTON Hopfield atom splits.
// Round 2 optimization:
//   - Sub-warp 0 (d < 32) computes M, exp weights, L, and 1/L in registers via DPP reductions
//     with ZERO intermediate barriers: cuts 4 __syncthreads() + 192 serial iterations -> 1 __syncthreads()
//     + 10 register DPP ops, and shrinks LDS from 288 floats -> 97 floats (388 B).
template <int SPLITS>
__device__ __forceinline__ void q4_photon_merge_body(
        const float* __restrict__ part_acc, const float* __restrict__ part_m, const float* __restrict__ part_l,
        int n_chunks, long long scratch_stride, const int32_t* __restrict__ steps, int max_blks,
        const float* __restrict__ atom_acc, const float* __restrict__ atom_m, const float* __restrict__ atom_l,
        int n_kv_heads, float* __restrict__ attn) {
    const int qi = blockIdx.y;
    const int h = blockIdx.x;
    const int kvh = h / G;
    const int hl = h % G;
    const int d = threadIdx.x;

    const int32_t* st = steps + (size_t) qi * kStepCount;
    const int width = __ldg(st + kStepWidth);
    const int n_kv = __ldg(st + kStepNKv);
    const int n_act = width > 0 ? min(n_chunks, (width - 1) / CHUNK + 1) : 0;
    int n_pblks = n_kv / Q4P_BLK;
    if (n_pblks > max_blks) n_pblks = max_blks;
    const int n_atom_act = (n_pblks > 0 && n_kv > width) ? min(SPLITS, n_pblks) : 0;

    part_acc += (size_t) qi * (size_t) scratch_stride;
    part_m += (size_t) qi * (size_t) scratch_stride;
    part_l += (size_t) qi * (size_t) scratch_stride;
    attn += (size_t) qi * (size_t) gridDim.x * HD;

    const size_t pbase = (size_t) kvh * (size_t) n_chunks * G + (size_t) hl;
    const size_t abase = ((size_t) qi * n_kv_heads + kvh) * SPLITS;

    if (n_act <= 64) {
        __shared__ float s_w_raw[64];
        __shared__ float s_w_atom[SPLITS];
        __shared__ float s_inv_L;

        if (d < 32) {
            const float m0 = (d < n_act) ? __ldg(part_m + pbase + (size_t) d * G) : -FLT_MAX;
            const float m1 = (d + 32 < n_act) ? __ldg(part_m + pbase + (size_t) (d + 32) * G) : -FLT_MAX;
            const float ma = (d < n_atom_act) ? __ldg(atom_m + (abase + d) * G + hl) : -FLT_MAX;
            const float M = q4p_subwarp32_max(fmaxf(fmaxf(m0, m1), ma));

            float l_lane = 0.0f;
            if (d < n_act) {
                const float w0 = (m0 == -FLT_MAX) ? 0.0f : __expf(m0 - M);
                s_w_raw[d] = w0;
                if (w0 != 0.0f) l_lane = fmaf(__ldg(part_l + pbase + (size_t) d * G), w0, l_lane);
            }
            if (d + 32 < n_act) {
                const float w1 = (m1 == -FLT_MAX) ? 0.0f : __expf(m1 - M);
                s_w_raw[d + 32] = w1;
                if (w1 != 0.0f) l_lane = fmaf(__ldg(part_l + pbase + (size_t) (d + 32) * G), w1, l_lane);
            }
            if (d < n_atom_act) {
                const float wa = (ma == -FLT_MAX) ? 0.0f : __expf(ma - M);
                s_w_atom[d] = wa;
                if (wa != 0.0f) l_lane = fmaf(__ldg(atom_l + (abase + d) * G + hl), wa, l_lane);
            }
            const float L = q4p_subwarp32_sum(l_lane);
            if (d == 0) s_inv_L = (L > 0.0f) ? (1.0f / L) : 0.0f;
        }
        __syncthreads();

        float acc = 0.0f;
        const float* pa = part_acc + pbase * HD + d;
        const size_t pstride = (size_t) G * HD;
        int c = 0;
        for (; c + 4 <= n_act; c += 4) {
            const float w0 = s_w_raw[c], w1 = s_w_raw[c + 1], w2 = s_w_raw[c + 2], w3 = s_w_raw[c + 3];
            const float a0 = (w0 != 0.0f) ? __ldg(pa + (size_t) (c + 0) * pstride) : 0.0f;
            const float a1 = (w1 != 0.0f) ? __ldg(pa + (size_t) (c + 1) * pstride) : 0.0f;
            const float a2 = (w2 != 0.0f) ? __ldg(pa + (size_t) (c + 2) * pstride) : 0.0f;
            const float a3 = (w3 != 0.0f) ? __ldg(pa + (size_t) (c + 3) * pstride) : 0.0f;
            acc = fmaf(a0, w0, acc);
            acc = fmaf(a1, w1, acc);
            acc = fmaf(a2, w2, acc);
            acc = fmaf(a3, w3, acc);
        }
        for (; c < n_act; ++c) {
            const float w = s_w_raw[c];
            if (w != 0.0f) acc = fmaf(__ldg(pa + (size_t) c * pstride), w, acc);
        }

        const float* aa = atom_acc + (abase * G + hl) * HD + d;
        int s = 0;
        for (; s + 4 <= n_atom_act; s += 4) {
            const float w0 = s_w_atom[s], w1 = s_w_atom[s + 1], w2 = s_w_atom[s + 2], w3 = s_w_atom[s + 3];
            const float a0 = (w0 != 0.0f) ? __ldg(aa + (size_t) (s + 0) * pstride) : 0.0f;
            const float a1 = (w1 != 0.0f) ? __ldg(aa + (size_t) (s + 1) * pstride) : 0.0f;
            const float a2 = (w2 != 0.0f) ? __ldg(aa + (size_t) (s + 2) * pstride) : 0.0f;
            const float a3 = (w3 != 0.0f) ? __ldg(aa + (size_t) (s + 3) * pstride) : 0.0f;
            acc = fmaf(a0, w0, acc);
            acc = fmaf(a1, w1, acc);
            acc = fmaf(a2, w2, acc);
            acc = fmaf(a3, w3, acc);
        }
        for (; s < n_atom_act; ++s) {
            const float w = s_w_atom[s];
            if (w != 0.0f) acc = fmaf(__ldg(aa + (size_t) s * pstride), w, acc);
        }

        attn[(size_t) h * HD + d] = acc * s_inv_L;
        return;
    }

    // General fallback for large dense caps (n_act > 64)
    float M = -FLT_MAX;
    for (int c = 0; c < n_act; ++c) {
        M = fmaxf(M, part_m[pbase + (size_t) c * G]);
    }
    for (int s = 0; s < n_atom_act; ++s) {
        M = fmaxf(M, atom_m[(abase + s) * G + hl]);
    }

    float L = 0.0f, acc = 0.0f;
    for (int c = 0; c < n_act; ++c) {
        const size_t slot = pbase + (size_t) c * G;
        const float m = part_m[slot];
        if (m == -FLT_MAX) continue;
        const float w = __expf(m - M);
        L = fmaf(part_l[slot], w, L);
        acc = fmaf(part_acc[slot * HD + d], w, acc);
    }
    for (int s = 0; s < n_atom_act; ++s) {
        const size_t slot = (abase + s) * G + hl;
        const float m = atom_m[slot];
        if (m == -FLT_MAX) continue;
        const float w = __expf(m - M);
        L = fmaf(atom_l[slot], w, L);
        acc = fmaf(atom_acc[slot * HD + d], w, acc);
    }
    attn[(size_t) h * HD + d] = L > 0.0f ? acc / L : 0.0f;
}

// Single-pool merge kernel: Grid (n_head, n_q), Block 256.
template <int SPLITS>
__global__ void __launch_bounds__(HD) q4_photon_merge_kernel(
        const float* __restrict__ part_acc, const float* __restrict__ part_m, const float* __restrict__ part_l,
        int n_chunks, long long scratch_stride, const int32_t* __restrict__ steps, int max_blks,
        const float* __restrict__ atom_acc, const float* __restrict__ atom_m, const float* __restrict__ atom_l,
        int n_kv_heads, float* __restrict__ attn) {
    q4_photon_merge_body<SPLITS>(part_acc, part_m, part_l, n_chunks, scratch_stride, steps, max_blks,
                                 atom_acc, atom_m, atom_l, n_kv_heads, attn);
}

// Multi-slot merge kernel (qsa_decode_attn_slots): Grid (n_head, n_q), Block 256.
template <int SPLITS>
__global__ void __launch_bounds__(HD) q4_photon_merge_slots_kernel(
        const float* __restrict__ part_acc, const float* __restrict__ part_m, const float* __restrict__ part_l,
        int n_chunks, long long scratch_stride, const int32_t* __restrict__ steps, Q4PhotonSlotMaxBlks smax,
        const float* __restrict__ atom_acc, const float* __restrict__ atom_m, const float* __restrict__ atom_l,
        int n_kv_heads, float* __restrict__ attn) {
    q4_photon_merge_body<SPLITS>(part_acc, part_m, part_l, n_chunks, scratch_stride, steps, smax.max_blks[blockIdx.y],
                                 atom_acc, atom_m, atom_l, n_kv_heads, attn);
}

inline void q4_photon_run_prefill_sync(
        const int32_t* bank_key, const QsaAttnPools& src_pools, int64_t p0, int64_t n_kv,
        const QsaShapes& s, int kv_mode, cudaStream_t st) {
    const auto& cfg = q4_photon_cfg();
    if ((!cfg.residual && !cfg.pure) || !bank_key || !src_pools.page_table || n_kv <= 0) return;
    Q4PhotonBank* bank = q4_photon_reg().find(bank_key);
    if (!bank) return;

    int target = (int) (n_kv / Q4P_BLK);
    if (target > bank->max_blks) target = bank->max_blks;
    int first_blk = (p0 > 0) ? (int) (p0 / Q4P_BLK) : 0;
    if (first_blk > target) first_blk = target;

    if (target > 0) {
        const unsigned gx = (unsigned) (target < Q4P_SYNC_GRID_X ? target : Q4P_SYNC_GRID_X);
        const dim3 sync_grid(gx, (unsigned) s.n_head_kv);
        if (kv_mode == 0) {
            q4_photon_prefill_sync_atoms_kernel<0><<<sync_grid, HD, 0, st>>>(
                src_pools, bank->host, first_blk, target, (int) s.n_head_kv, (int) s.page_size,
                bank->d_built, bank->ak, bank->av, bank->alw);
        } else if (kv_mode == 1) {
            q4_photon_prefill_sync_atoms_kernel<1><<<sync_grid, HD, 0, st>>>(
                src_pools, bank->host, first_blk, target, (int) s.n_head_kv, (int) s.page_size,
                bank->d_built, bank->ak, bank->av, bank->alw);
        } else if (kv_mode == 3) {
            q4_photon_prefill_sync_atoms_kernel<3><<<sync_grid, HD, 0, st>>>(
                src_pools, bank->host, first_blk, target, (int) s.n_head_kv, (int) s.page_size,
                bank->d_built, bank->ak, bank->av, bank->alw);
        } else {
            q4_photon_prefill_sync_atoms_kernel<2><<<sync_grid, HD, 0, st>>>(
                src_pools, bank->host, first_blk, target, (int) s.n_head_kv, (int) s.page_size,
                bank->d_built, bank->ak, bank->av, bank->alw);
        }
    }
    q4_photon_prefill_commit_kernel<<<1, 1, 0, st>>>(bank->d_built, target, (int) n_kv);
}

// Look up the active residual bank before launching raw chunks so we can fork aux_stream in parallel.
inline Q4PhotonBank* q4_photon_prepare_residual(const int32_t* page_table, int64_t n_q,
                                                cudaStream_t main_st, bool& forked) {
    forked = false;
    const auto& cfg = q4_photon_cfg();
    if (!cfg.residual || n_q <= 0 || n_q > Q4P_MAX_NQ) return nullptr;
    Q4PhotonBank* bank = q4_photon_reg().find(page_table);
    if (!bank) return nullptr;
    if (q4_photon_overlap_enabled() && bank->aux_stream && bank->ev_fork && bank->ev_done) {
        if (cudaEventRecord(bank->ev_fork, main_st) == cudaSuccess &&
            cudaStreamWaitEvent(bank->aux_stream, bank->ev_fork, 0) == cudaSuccess) {
            forked = true;
        } else {
            (void) cudaGetLastError();
        }
    }
    return bank;
}

inline void q4_photon_finish_residual(
        Q4PhotonBank* bank, bool forked,
        const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
        int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q,
        int kv_mode, cudaStream_t st) {
    const auto& cfg = q4_photon_cfg();
    const cudaStream_t atom_st = forked ? bank->aux_stream : st;

    // 1. Lazy CUDA/HIP-graph-safe Hopfield atom sync (true no-op on 63/64 forward tokens, and 0 blocks after prefill sync)
    const dim3 sync_grid(Q4P_SYNC_GRID_X, (unsigned) s.n_head_kv);
    if (kv_mode == 0) {
        q4_photon_sync_atoms_kernel<0><<<sync_grid, HD, 0, atom_st>>>(
            pools, bank->host, steps, (int) n_q, (int) s.n_head_kv,
            (int) s.page_size, bank->max_blks, bank->d_built, bank->ak, bank->av, bank->alw);
    } else if (kv_mode == 1) {
        q4_photon_sync_atoms_kernel<1><<<sync_grid, HD, 0, atom_st>>>(
            pools, bank->host, steps, (int) n_q, (int) s.n_head_kv,
            (int) s.page_size, bank->max_blks, bank->d_built, bank->ak, bank->av, bank->alw);
    } else if (kv_mode == 3) {
        q4_photon_sync_atoms_kernel<3><<<sync_grid, HD, 0, atom_st>>>(
            pools, bank->host, steps, (int) n_q, (int) s.n_head_kv,
            (int) s.page_size, bank->max_blks, bank->d_built, bank->ak, bank->av, bank->alw);
    } else {
        q4_photon_sync_atoms_kernel<2><<<sync_grid, HD, 0, atom_st>>>(
            pools, bank->host, steps, (int) n_q, (int) s.n_head_kv,
            (int) s.page_size, bank->max_blks, bank->d_built, bank->ak, bank->av, bank->alw);
    }

    // 2. Query-tiled Hopfield atom scan (with fused d_built commit) on atom_st,
    //    then join aux_stream -> st (if forked), then 3. Sub-warp DPP unified LSE merge on st.
    const float scale = 1.0f / sqrtf((float) HD);
    const float log_alpha = logf(cfg.alpha);
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    const float* part_acc = scratch;
    const float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    const float* part_l = part_m + (size_t) n_chunks * s.n_head;

#define Q4P_RUN_TILED(SP, QT) do { \
        const unsigned z_tiles = (unsigned) ((n_q + (QT) - 1) / (QT)); \
        const dim3 atom_grid((unsigned) (SP), (unsigned) s.n_head_kv, z_tiles); \
        q4_photon_atom_chunks_kernel<(SP), (QT)><<<atom_grid, HD, 0, atom_st>>>( \
            q, ids, steps, bank->ak, bank->av, bank->alw, \
            (int) s.n_head_kv, (int) cap, (int) n_q, bank->max_blks, scale, log_alpha, \
            bank->d_built, bank->atom_acc, bank->atom_m, bank->atom_l); \
        if (forked) { \
            (void) cudaEventRecord(bank->ev_done, atom_st); \
            (void) cudaStreamWaitEvent(st, bank->ev_done, 0); \
        } \
        q4_photon_merge_kernel<(SP)><<<dim3((unsigned) s.n_head, (unsigned) n_q), HD, 0, st>>>( \
            part_acc, part_m, part_l, n_chunks, stride, steps, bank->max_blks, \
            bank->atom_acc, bank->atom_m, bank->atom_l, (int) s.n_head_kv, attn); \
    } while (0)

    if constexpr (G <= 8) {
        if (n_q >= 6) {
            Q4P_RUN_TILED(Q4P_SPLITS_LO, 4);
        } else if (n_q >= 4) {
            Q4P_RUN_TILED(Q4P_SPLITS_HI, 4);
        } else if (n_q >= 2) {
            Q4P_RUN_TILED(Q4P_SPLITS_HI, 2);
        } else {
            Q4P_RUN_TILED(Q4P_SPLITS_HI, 1);
        }
    } else {
        if (n_q >= 6) {
            Q4P_RUN_TILED(Q4P_SPLITS_LO, 2);
        } else if (n_q >= 2) {
            Q4P_RUN_TILED(Q4P_SPLITS_HI, 2);
        } else {
            Q4P_RUN_TILED(Q4P_SPLITS_HI, 1);
        }
    }
#undef Q4P_RUN_TILED
}

// Batched multi-slot PHOTON residual check & execution for qsa_decode_attn_slots.
// Returns true if all n_q slots have distinct registered banks and can run in one batched launch.
inline bool q4_photon_prepare_slots(const QsaAttnSlotPools& pools, int64_t n_q, Q4PhotonSlotBanks& sb,
                                    Q4PhotonSlotMaxBlks& smax, Q4PhotonBank*& first_bank) {
    const auto& cfg = q4_photon_cfg();
    if (!cfg.residual || n_q <= 0 || n_q > kQsaAttnMaxSlots || n_q > Q4P_MAX_NQ) return false;
    Q4PhotonBank* found[kQsaAttnMaxSlots];
    for (int64_t z = 0; z < n_q; ++z) {
        Q4PhotonBank* b = q4_photon_reg().find(pools.p[z].page_table);
        if (!b) return false;
        // Distinct banks required so parallel sync_atoms_slots_kernel cannot race on d_built/ak/av.
        for (int64_t j = 0; j < z; ++j) {
            if (found[j] == b) return false;
        }
        found[z] = b;
        sb.ak[z] = b->ak;
        sb.av[z] = b->av;
        sb.alw[z] = b->alw;
        sb.d_built[z] = b->d_built;
        sb.host[z] = b->host;
        sb.max_blks[z] = b->max_blks;
        smax.max_blks[z] = b->max_blks;
    }
    first_bank = found[0];
    return true;
}

inline bool q4_photon_fork_slots(const Q4PhotonBank* first_bank, cudaStream_t main_st) {
    if (first_bank && q4_photon_overlap_enabled() &&
        first_bank->aux_stream && first_bank->ev_fork && first_bank->ev_done) {
        if (cudaEventRecord(first_bank->ev_fork, main_st) == cudaSuccess &&
            cudaStreamWaitEvent(first_bank->aux_stream, first_bank->ev_fork, 0) == cudaSuccess) {
            return true;
        }
        (void) cudaGetLastError();
    }
    return false;
}

inline void q4_photon_run_residual_slots(
        const float* q, const QsaAttnSlotPools& pools, const Q4PhotonSlotBanks& sb, const Q4PhotonSlotMaxBlks& smax,
        const Q4PhotonBank* first_bank, bool forked, const int32_t* ids, const int32_t* steps,
        int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q,
        int kv_mode, cudaStream_t st) {
    const auto& cfg = q4_photon_cfg();
    const cudaStream_t atom_st = forked ? first_bank->aux_stream : st;
    const dim3 sync_grid(Q4P_SYNC_GRID_X, (unsigned) s.n_head_kv, (unsigned) n_q);
    if (kv_mode == 0) {
        q4_photon_sync_atoms_slots_kernel<0><<<sync_grid, HD, 0, atom_st>>>(
            pools, sb, steps, (int) s.n_head_kv, (int) s.page_size);
    } else if (kv_mode == 1) {
        q4_photon_sync_atoms_slots_kernel<1><<<sync_grid, HD, 0, atom_st>>>(
            pools, sb, steps, (int) s.n_head_kv, (int) s.page_size);
    } else if (kv_mode == 3) {
        q4_photon_sync_atoms_slots_kernel<3><<<sync_grid, HD, 0, atom_st>>>(
            pools, sb, steps, (int) s.n_head_kv, (int) s.page_size);
    } else {
        q4_photon_sync_atoms_slots_kernel<2><<<sync_grid, HD, 0, atom_st>>>(
            pools, sb, steps, (int) s.n_head_kv, (int) s.page_size);
    }

    const float scale = 1.0f / sqrtf((float) HD);
    const float log_alpha = logf(cfg.alpha);
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    const float* part_acc = scratch;
    const float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    const float* part_l = part_m + (size_t) n_chunks * s.n_head;

    if (n_q >= 6) {
        const dim3 atom_grid(Q4P_SPLITS_LO, (unsigned) s.n_head_kv, (unsigned) n_q);
        q4_photon_atom_chunks_slots_kernel<Q4P_SPLITS_LO><<<atom_grid, HD, 0, atom_st>>>(
            q, ids, steps, sb, (int) s.n_head_kv, (int) cap, scale, log_alpha,
            first_bank->atom_acc, first_bank->atom_m, first_bank->atom_l);
        if (forked) {
            (void) cudaEventRecord(first_bank->ev_done, atom_st);
            (void) cudaStreamWaitEvent(st, first_bank->ev_done, 0);
        }
        q4_photon_merge_slots_kernel<Q4P_SPLITS_LO><<<dim3((unsigned) s.n_head, (unsigned) n_q), HD, 0, st>>>(
            part_acc, part_m, part_l, n_chunks, stride, steps, smax,
            first_bank->atom_acc, first_bank->atom_m, first_bank->atom_l, (int) s.n_head_kv, attn);
    } else {
        const dim3 atom_grid(Q4P_SPLITS_HI, (unsigned) s.n_head_kv, (unsigned) n_q);
        q4_photon_atom_chunks_slots_kernel<Q4P_SPLITS_HI><<<atom_grid, HD, 0, atom_st>>>(
            q, ids, steps, sb, (int) s.n_head_kv, (int) cap, scale, log_alpha,
            first_bank->atom_acc, first_bank->atom_m, first_bank->atom_l);
        if (forked) {
            (void) cudaEventRecord(first_bank->ev_done, atom_st);
            (void) cudaStreamWaitEvent(st, first_bank->ev_done, 0);
        }
        q4_photon_merge_slots_kernel<Q4P_SPLITS_HI><<<dim3((unsigned) s.n_head, (unsigned) n_q), HD, 0, st>>>(
            part_acc, part_m, part_l, n_chunks, stride, steps, smax,
            first_bank->atom_acc, first_bank->atom_m, first_bank->atom_l, (int) s.n_head_kv, attn);
    }
}
