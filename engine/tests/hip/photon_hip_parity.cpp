// tests/hip/photon_hip_parity.cpp - Live GPU numerical parity test for Q4 PHOTON
// Zero-Drop QSA residual (#8511) and host-pinned KV offload (#8510) on AMD HIP
// (gfx1151 Strix Halo, gfx1201 RX 9070, Wave32/Wave64).
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/core/geometry.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr int kHD = 256;
constexpr int kBlk = 64;
constexpr int kM = 2;

struct Rng {
    uint64_t s = 0x517cc1b727220a95ULL;
    uint64_t next() {
        uint64_t x = s;
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        s = x;
        return x * 0x2545F4914F6CDD1DULL;
    }
    float uniform(float lo, float hi) {
        const double u = (double) (next() >> 11) * (1.0 / 9007199254740992.0);
        return (float) (lo + (hi - lo) * u);
    }
};

uint16_t f32_to_f16(float f) {
    uint32_t u = 0; std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int32_t exp = (int32_t) ((u >> 23) & 0xffu) - 127;
    uint32_t mant = u & 0x007fffffu;
    if (exp == 128) return (uint16_t) (sign | 0x7c00u | (mant ? 0x0200u : 0u));
    if (exp > 15) return (uint16_t) (sign | 0x7c00u);
    if (exp >= -14) {
        const uint32_t h_exp = (uint32_t) (exp + 15) << 10;
        const uint32_t rb = (mant >> 12) & 1u, st = (mant & 0x0fffu) != 0u ? 1u : 0u;
        uint32_t hm = mant >> 13;
        if (rb && (st || (hm & 1u))) ++hm;
        return (uint16_t) (sign | (h_exp + hm));
    }
    if (exp >= -24) { mant |= 0x00800000u; return (uint16_t) (sign | (mant >> ((uint32_t) (-14 - exp) + 13))); }
    return (uint16_t) sign;
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) u = sign;
        else {
            int e = -14; uint32_t m = mant;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            u = sign | ((uint32_t) (e + 127) << 23) | ((m & 0x03ffu) << 13);
        }
    } else if (exp == 31) u = sign | 0x7f800000u | (mant << 13);
    else u = sign | ((exp + 112u) << 23) | (mant << 13);
    float f = 0.0f; std::memcpy(&f, &u, 4);
    return f;
}

bool run_case(bool host_offload, int n_q) {
    using namespace strata::kernels;
    const auto& g = strata::core::kCompiledGeometry;
    QsaShapes s{};
    s.n_head = g.n_head;
    s.n_head_kv = g.n_head_kv;
    s.head_dim = g.head_dim;
    s.page_size = 4;
    s.idx_block = 4;
    s.idx_top_k = 2048;

    const int n_kv_heads = (int) s.n_head_kv;
    const int n_head = (int) s.n_head;
    const int G = n_head / n_kv_heads;
    const int n_blks = 8;
    const int n_kv = n_blks * kBlk + 12;
    const int n_pages = (n_kv + (int) s.page_size - 1) / (int) s.page_size;
    const int cap = 256;
    const float alpha = 1.0f;
    const float scale = 1.0f / std::sqrt((float) kHD);

    Rng rng;
    const size_t kv_rows = (size_t) n_pages * n_kv_heads * s.page_size;
    std::vector<uint16_t> h_k(kv_rows * kHD, 0), h_v(kv_rows * kHD, 0);
    for (int cell = 0; cell < n_kv; ++cell) {
        const int pg = cell / (int) s.page_size;
        const int off = cell % (int) s.page_size;
        for (int kvh = 0; kvh < n_kv_heads; ++kvh) {
            const size_t row = ((size_t) pg * n_kv_heads + kvh) * s.page_size + off;
            for (int d = 0; d < kHD; ++d) {
                h_k[row * kHD + d] = f32_to_f16(rng.uniform(-0.7f, 0.7f));
                h_v[row * kHD + d] = f32_to_f16(rng.uniform(-0.7f, 0.7f));
            }
        }
    }
    std::vector<float> h_q((size_t) n_q * n_head * kHD);
    for (float& x : h_q) x = rng.uniform(-0.5f, 0.5f);

    std::vector<int32_t> h_pt(n_pages);
    for (int i = 0; i < n_pages; ++i) h_pt[i] = i;

    std::vector<int32_t> h_ids((size_t) n_q * cap, -1);
    std::vector<int32_t> h_steps((size_t) n_q * kStepCount, 0);
    for (int qi = 0; qi < n_q; ++qi) {
        int w = 0;
        for (int i = 0; i < 64; ++i) h_ids[(size_t) qi * cap + w++] = i;              // blk 0 full
        for (int i = 0; i < 32; ++i) h_ids[(size_t) qi * cap + w++] = 64 + i * 2;     // blk 1 half
        for (int i = 0; i < 12; ++i) h_ids[(size_t) qi * cap + w++] = n_blks * 64 + i;
        h_steps[(size_t) qi * kStepCount + kStepPos] = n_kv - 1;
        h_steps[(size_t) qi * kStepCount + kStepNKv] = n_kv;
        h_steps[(size_t) qi * kStepCount + kStepNBid] = n_kv / (int) s.idx_block;
        h_steps[(size_t) qi * kStepCount + kStepWidth] = w;
    }

    // Allocate device / host-mapped KV pools
    uint16_t *d_k = nullptr, *d_v = nullptr;
    void *hp_k = nullptr, *hp_v = nullptr;
    const size_t kv_bytes = kv_rows * kHD * sizeof(uint16_t);
    if (host_offload) {
        if (cudaHostAlloc(&hp_k, kv_bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc(&hp_v, kv_bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &d_k, hp_k, 0) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &d_v, hp_v, 0) != cudaSuccess) {
            std::fprintf(stderr, "photon_hip_parity: host offload alloc failed\n");
            return false;
        }
        std::memcpy(hp_k, h_k.data(), kv_bytes);
        std::memcpy(hp_v, h_v.data(), kv_bytes);
    } else {
        cudaMalloc(&d_k, kv_bytes);
        cudaMalloc(&d_v, kv_bytes);
        cudaMemcpy(d_k, h_k.data(), kv_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_v, h_v.data(), kv_bytes, cudaMemcpyHostToDevice);
    }

    int32_t *d_pt = nullptr, *d_ids = nullptr, *d_steps = nullptr;
    float *d_q = nullptr, *d_scratch = nullptr, *d_attn = nullptr;
    const uint64_t scr_f = qsa_decode_attn_scratch_floats(cap, s);
    cudaMalloc(&d_pt, n_pages * sizeof(int32_t));
    cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t));
    cudaMalloc(&d_steps, h_steps.size() * sizeof(int32_t));
    cudaMalloc(&d_q, h_q.size() * sizeof(float));
    cudaMalloc(&d_scratch, (size_t) n_q * scr_f * sizeof(float));
    cudaMalloc(&d_attn, h_q.size() * sizeof(float));
    cudaMemcpy(d_pt, h_pt.data(), n_pages * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);

    q4_photon_configure(true, alpha, 0);
    q4_photon_register_pool(d_pt, n_kv_heads, kHD, nullptr, nullptr, s.page_size, n_pages * s.page_size);

    QsaAttnPools pools{};
    pools.k_pool = d_k;
    pools.v_pool = d_v;
    pools.page_table = d_pt;
    qsa_decode_attn_batch(d_q, pools, d_ids, d_steps, cap, s, d_scratch, d_attn, n_q, nullptr);
    cudaDeviceSynchronize();

    std::vector<float> h_out(h_q.size());
    cudaMemcpy(h_out.data(), d_attn, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost);

    // CPU reference
    auto kv_at = [&](const std::vector<uint16_t>& buf, int cell, int kvh, int d) -> float {
        const size_t row = ((size_t) (cell / (int) s.page_size) * n_kv_heads + kvh) * s.page_size + (cell % (int) s.page_size);
        return f16_to_f32(buf[row * kHD + d]);
    };
    std::vector<uint16_t> ak((size_t) n_blks * n_kv_heads * kM * kHD);
    std::vector<uint16_t> av((size_t) n_blks * n_kv_heads * kM * kHD);
    std::vector<float> alw((size_t) n_blks * n_kv_heads * kM);
    for (int blk = 0; blk < n_blks; ++blk) {
        for (int kvh = 0; kvh < n_kv_heads; ++kvh) {
            const int c0 = blk * kBlk;
            float mu[kHD] = {};
            for (int i = 0; i < kBlk; ++i)
                for (int d = 0; d < kHD; ++d) mu[d] += kv_at(h_k, c0 + i, kvh, d) / (float) kBlk;
            float best_d2 = -1.0f; int best_i = 0;
            for (int i = 0; i < kBlk; ++i) {
                float tot = 0.0f;
                for (int d = 0; d < kHD; ++d) { const float df = kv_at(h_k, c0 + i, kvh, d) - mu[d]; tot += df * df; }
                if (tot > best_d2) { best_d2 = tot; best_i = i; }
            }
            uint64_t mask = 0ULL;
            for (int i = 0; i < kBlk; ++i) {
                float dot = 0.0f;
                for (int d = 0; d < kHD; ++d)
                    dot += (kv_at(h_k, c0 + i, kvh, d) - mu[d]) * (kv_at(h_k, c0 + best_i, kvh, d) - mu[d]);
                if (dot >= 0.0f) mask |= (1ULL << i);
            }
            const int cnt1 = __builtin_popcountll(mask), cnt0 = kBlk - cnt1;
            const size_t base = ((size_t) blk * n_kv_heads + kvh) * kM;
            for (int d = 0; d < kHD; ++d) {
                float k0 = 0, k1 = 0, v0 = 0, v1 = 0;
                for (int i = 0; i < kBlk; ++i) {
                    const float kv = kv_at(h_k, c0 + i, kvh, d), vv = kv_at(h_v, c0 + i, kvh, d);
                    if ((mask >> i) & 1ULL) { k1 += kv; v1 += vv; } else { k0 += kv; v0 += vv; }
                }
                ak[(base + 0) * kHD + d] = f32_to_f16(cnt0 ? k0 / cnt0 : 0.f);
                av[(base + 0) * kHD + d] = f32_to_f16(cnt0 ? v0 / cnt0 : 0.f);
                ak[(base + 1) * kHD + d] = f32_to_f16(cnt1 ? k1 / cnt1 : 0.f);
                av[(base + 1) * kHD + d] = f32_to_f16(cnt1 ? v1 / cnt1 : 0.f);
            }
            alw[base + 0] = cnt0 ? std::log((float) cnt0) : -1e20f;
            alw[base + 1] = cnt1 ? std::log((float) cnt1) : -1e20f;
        }
    }

    double max_abs = 0.0;
    for (int qi = 0; qi < n_q; ++qi) {
        const int width = h_steps[(size_t) qi * kStepCount + kStepWidth];
        std::vector<int> cov(n_blks, 0);
        for (int i = 0; i < width; ++i) {
            const int cell = h_ids[(size_t) qi * cap + i];
            if (cell >= 0 && (cell >> 6) < n_blks) cov[cell >> 6]++;
        }
        for (int h = 0; h < n_head; ++h) {
            const int kvh = h / G;
            const float* qp = &h_q[((size_t) qi * n_head + h) * kHD];
            std::vector<double> lg;
            std::vector<std::vector<double>> vs;
            for (int i = 0; i < width; ++i) {
                const int cell = h_ids[(size_t) qi * cap + i];
                double dot = 0.0;
                for (int d = 0; d < kHD; ++d) dot += (double) qp[d] * (double) kv_at(h_k, cell, kvh, d);
                lg.push_back(dot * scale);
                std::vector<double> vr(kHD);
                for (int d = 0; d < kHD; ++d) vr[d] = (double) kv_at(h_v, cell, kvh, d);
                vs.push_back(std::move(vr));
            }
            for (int blk = 0; blk < n_blks; ++blk) {
                const int rem = kBlk - cov[blk];
                if (rem <= 0) continue;
                const double log_adj = std::log((double) alpha) + std::log((double) rem / (double) kBlk);
                const size_t base = ((size_t) blk * n_kv_heads + kvh) * kM;
                for (int a = 0; a < kM; ++a) {
                    const double lw = (double) alw[base + a] + log_adj;
                    if (lw <= -1e10) continue;
                    double dot = 0.0;
                    for (int d = 0; d < kHD; ++d) dot += (double) qp[d] * (double) f16_to_f32(ak[(base + a) * kHD + d]);
                    lg.push_back(dot * scale + lw);
                    std::vector<double> vr(kHD);
                    for (int d = 0; d < kHD; ++d) vr[d] = (double) f16_to_f32(av[(base + a) * kHD + d]);
                    vs.push_back(std::move(vr));
                }
            }
            double mx = -1e300;
            for (double x : lg) mx = std::max(mx, x);
            double den = 0.0;
            std::vector<double> ref(kHD, 0.0);
            for (size_t i = 0; i < lg.size(); ++i) {
                const double w = std::exp(lg[i] - mx);
                den += w;
                for (int d = 0; d < kHD; ++d) ref[d] += w * vs[i][d];
            }
            const float* got = &h_out[((size_t) qi * n_head + h) * kHD];
            for (int d = 0; d < kHD; ++d) {
                max_abs = std::max(max_abs, std::fabs((double) got[d] - ref[d] / den));
            }
        }
    }

    q4_photon_invalidate_pool(d_pt, nullptr);
    q4_photon_configure(false, 1.0f, 0);
    cudaFree(d_pt); cudaFree(d_ids); cudaFree(d_steps);
    cudaFree(d_q); cudaFree(d_scratch); cudaFree(d_attn);
    if (host_offload) { cudaFreeHost(hp_k); cudaFreeHost(hp_v); }
    else { cudaFree(d_k); cudaFree(d_v); }

    std::printf("photon_hip_parity (host_offload=%d, n_q=%d): max_abs=%.3e\n", (int) host_offload, n_q, max_abs);
    return max_abs < 5e-3;
}


bool run_slots_case(int n_slots) {
    using namespace strata::kernels;
    const auto& g = strata::core::kCompiledGeometry;
    QsaShapes s{};
    s.n_head = g.n_head;
    s.n_head_kv = g.n_head_kv;
    s.head_dim = g.head_dim;
    s.page_size = 4;
    s.idx_block = 4;
    s.idx_top_k = 2048;

    const int n_kv_heads = (int) s.n_head_kv;
    const int n_head = (int) s.n_head;
    const int n_blks = 6;
    const int n_kv = n_blks * kBlk + 8;
    const int n_pages = (n_kv + (int) s.page_size - 1) / (int) s.page_size;
    const int cap = 256;
    const float alpha = 1.0f;

    Rng rng;
    const size_t kv_rows = (size_t) n_pages * n_kv_heads * s.page_size;
    const size_t kv_bytes = kv_rows * kHD * sizeof(uint16_t);
    std::vector<uint16_t*> d_k(n_slots, nullptr), d_v(n_slots, nullptr);
    std::vector<int32_t*> d_pt(n_slots, nullptr);
    std::vector<int32_t> h_pt(n_pages);
    for (int i = 0; i < n_pages; ++i) h_pt[i] = i;

    q4_photon_configure(true, alpha, 0);
    QsaAttnSlotPools sp{};
    for (int z = 0; z < n_slots; ++z) {
        std::vector<uint16_t> h_k(kv_rows * kHD, 0), h_v(kv_rows * kHD, 0);
        for (size_t i = 0; i < h_k.size(); ++i) {
            h_k[i] = f32_to_f16(rng.uniform(-0.7f, 0.7f));
            h_v[i] = f32_to_f16(rng.uniform(-0.7f, 0.7f));
        }
        cudaMalloc(&d_k[z], kv_bytes);
        cudaMalloc(&d_v[z], kv_bytes);
        cudaMalloc(&d_pt[z], n_pages * sizeof(int32_t));
        cudaMemcpy(d_k[z], h_k.data(), kv_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_v[z], h_v.data(), kv_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_pt[z], h_pt.data(), n_pages * sizeof(int32_t), cudaMemcpyHostToDevice);
        q4_photon_register_pool(d_pt[z], n_kv_heads, kHD, nullptr, nullptr, s.page_size, n_pages * s.page_size);
        sp.p[z].k_pool = d_k[z];
        sp.p[z].v_pool = d_v[z];
        sp.p[z].page_table = d_pt[z];
    }

    std::vector<float> h_q((size_t) n_slots * n_head * kHD);
    for (float& x : h_q) x = rng.uniform(-0.5f, 0.5f);
    std::vector<int32_t> h_ids((size_t) n_slots * cap, -1);
    std::vector<int32_t> h_steps((size_t) n_slots * kStepCount, 0);
    for (int z = 0; z < n_slots; ++z) {
        int w = 0;
        for (int i = 0; i < 64; ++i) h_ids[(size_t) z * cap + w++] = i;
        for (int i = 0; i < 24; ++i) h_ids[(size_t) z * cap + w++] = 64 + i * 2;
        h_steps[(size_t) z * kStepCount + kStepPos] = n_kv - 1;
        h_steps[(size_t) z * kStepCount + kStepNKv] = n_kv;
        h_steps[(size_t) z * kStepCount + kStepNBid] = n_kv / (int) s.idx_block;
        h_steps[(size_t) z * kStepCount + kStepWidth] = w;
    }

    const uint64_t scr_f = qsa_decode_attn_scratch_floats(cap, s);
    float *d_q = nullptr, *d_scratch = nullptr, *d_out_slots = nullptr, *d_out_ref = nullptr;
    int32_t *d_ids = nullptr, *d_steps = nullptr;
    cudaMalloc(&d_q, h_q.size() * sizeof(float));
    cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t));
    cudaMalloc(&d_steps, h_steps.size() * sizeof(int32_t));
    cudaMalloc(&d_scratch, (size_t) n_slots * scr_f * sizeof(float));
    cudaMalloc(&d_out_slots, h_q.size() * sizeof(float));
    cudaMalloc(&d_out_ref, h_q.size() * sizeof(float));
    cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    const bool ok_slots = qsa_decode_attn_slots(d_q, sp, d_ids, d_steps, cap, s, d_scratch, d_out_slots, n_slots, nullptr);
    for (int z = 0; z < n_slots; ++z) {
        qsa_decode_attn_batch(d_q + (size_t) z * n_head * kHD, sp.p[z], d_ids + (size_t) z * cap,
                              d_steps + (size_t) z * kStepCount, cap, s, d_scratch + (size_t) z * scr_f,
                              d_out_ref + (size_t) z * n_head * kHD, 1, nullptr);
    }
    cudaDeviceSynchronize();

    std::vector<float> h_slots(h_q.size()), h_ref(h_q.size());
    cudaMemcpy(h_slots.data(), d_out_slots, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_ref.data(), d_out_ref, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost);

    double max_abs = 0.0;
    for (size_t i = 0; i < h_slots.size(); ++i) {
        max_abs = std::max(max_abs, std::fabs((double) h_slots[i] - (double) h_ref[i]));
    }
    for (int z = 0; z < n_slots; ++z) {
        q4_photon_invalidate_pool(d_pt[z], nullptr);
        cudaFree(d_pt[z]); cudaFree(d_k[z]); cudaFree(d_v[z]);
    }
    q4_photon_configure(false, 1.0f, 0);
    cudaFree(d_q); cudaFree(d_ids); cudaFree(d_steps);
    cudaFree(d_scratch); cudaFree(d_out_slots); cudaFree(d_out_ref);

    std::printf("photon_hip_parity (slots=%d, ok=%d): max_abs=%.3e\n", n_slots, (int) ok_slots, max_abs);
    return ok_slots && max_abs < 1e-5;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("photon_hip_parity: no GPU device (skipping)\n");
        return 77;
    }
    if (!run_case(false, 1)) return 1;
    if (!run_case(false, 2)) return 1;
    if (!run_case(true, 2)) return 1;
    if (!run_case(false, 5)) return 1;
    if (!run_case(false, 8)) return 1;
    if (!run_case(true, 8)) return 1;
    if (!run_slots_case(3)) return 1;
    // Hybrid K8V4 (KV_MODE=3) with evicted pages (ppage=-1) backed by KvHostPools:
    // verifies that q4_photon_sync_atoms_kernel reads evicted pages from host memory identically
    // to fully-resident VRAM pools (the exact RX 9070 Hybrid Hot-KV VRAM Window path).
    {
        using namespace strata::kernels;
        const auto& g = strata::core::kCompiledGeometry;
        QsaShapes s{};
        s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim;
        s.page_size = 4; s.idx_block = 4; s.idx_top_k = 2048;
        const int n_kv_heads = (int) s.n_head_kv, n_head = (int) s.n_head;
        const int n_blks = 6, n_kv = n_blks * kBlk + 8;
        const int n_pages = (n_kv + (int) s.page_size - 1) / (int) s.page_size;
        const int cap = 256, n_q = 4;
        const size_t kv_rows = (size_t) n_pages * n_kv_heads * s.page_size;
        const size_t kq_bytes = kv_rows * kHD;
        const size_t ks_bytes = kv_rows * (kHD / KV_Q8_GROUP) * sizeof(uint16_t);
        const size_t v4_row = kv_q4_bytes_per_head(kHD);
        const size_t v4_bytes = kv_rows * v4_row;

        Rng rng;
        std::vector<int8_t> h_kq(kq_bytes);
        std::vector<uint16_t> h_ks(kv_rows * (kHD / KV_Q8_GROUP));
        std::vector<uint8_t> h_v4(v4_bytes);
        for (size_t i = 0; i < h_kq.size(); ++i) h_kq[i] = (int8_t) ((int) (rng.next() % 201) - 100);
        for (size_t i = 0; i < h_ks.size(); ++i) h_ks[i] = f32_to_f16(rng.uniform(0.002f, 0.01f));
        for (size_t r = 0; r < kv_rows; ++r) {
            auto* blks = reinterpret_cast<block_q4_0*>(h_v4.data() + r * v4_row);
            for (int b = 0; b < kHD / QK4_0; ++b) {
                blks[b].d = f32_to_f16(rng.uniform(0.02f, 0.08f));
                for (int j = 0; j < 16; ++j) blks[b].qs[j] = (uint8_t) (rng.next() & 0xffu);
            }
        }
        std::vector<float> h_q((size_t) n_q * n_head * kHD);
        for (float& x : h_q) x = rng.uniform(-0.5f, 0.5f);
        std::vector<int32_t> h_ids((size_t) n_q * cap, -1), h_steps((size_t) n_q * kStepCount, 0);
        for (int qi = 0; qi < n_q; ++qi) {
            int w = 0;
            for (int i = 0; i < 64; ++i) h_ids[(size_t) qi * cap + w++] = i; // blk 0 (pages 0..15) resident
            for (int i = 0; i < 8; ++i) h_ids[(size_t) qi * cap + w++] = n_blks * 64 + i; // tail resident
            h_steps[(size_t) qi * kStepCount + kStepPos] = n_kv - 1;
            h_steps[(size_t) qi * kStepCount + kStepNKv] = n_kv;
            h_steps[(size_t) qi * kStepCount + kStepNBid] = n_kv / (int) s.idx_block;
            h_steps[(size_t) qi * kStepCount + kStepWidth] = w;
        }
        // Full-resident page table vs evicted page table (blks 1..5 have page_table = -1)
        std::vector<int32_t> h_pt_full(n_pages), h_pt_evict(n_pages);
        for (int i = 0; i < n_pages; ++i) {
            h_pt_full[i] = i;
            h_pt_evict[i] = (i < 16 || i >= n_blks * 16) ? i : -1;
        }
        int8_t* d_kq = nullptr; uint16_t* d_ks = nullptr; uint8_t* d_v4 = nullptr;
        void *hp_kq = nullptr, *hp_ks = nullptr, *hp_v4 = nullptr;
        int8_t* dev_hkq = nullptr; uint16_t* dev_hks = nullptr; uint8_t* dev_hv4 = nullptr;
        cudaMalloc(&d_kq, kq_bytes); cudaMalloc(&d_ks, ks_bytes); cudaMalloc(&d_v4, v4_bytes);
        cudaMemcpy(d_kq, h_kq.data(), kq_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ks, h_ks.data(), ks_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_v4, h_v4.data(), v4_bytes, cudaMemcpyHostToDevice);
        cudaHostAlloc(&hp_kq, kq_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
        cudaHostAlloc(&hp_ks, ks_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
        cudaHostAlloc(&hp_v4, v4_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
        std::memcpy(hp_kq, h_kq.data(), kq_bytes);
        std::memcpy(hp_ks, h_ks.data(), ks_bytes);
        std::memcpy(hp_v4, h_v4.data(), v4_bytes);
        cudaHostGetDevicePointer((void**) &dev_hkq, hp_kq, 0);
        cudaHostGetDevicePointer((void**) &dev_hks, hp_ks, 0);
        cudaHostGetDevicePointer((void**) &dev_hv4, hp_v4, 0);

        int32_t *d_pt_full = nullptr, *d_pt_evict = nullptr, *d_ids = nullptr, *d_steps = nullptr;
        float *d_q = nullptr, *d_scr = nullptr, *d_out_full = nullptr, *d_out_evict = nullptr;
        const uint64_t scr_f = qsa_decode_attn_scratch_floats(cap, s);
        cudaMalloc(&d_pt_full, n_pages * sizeof(int32_t));
        cudaMalloc(&d_pt_evict, n_pages * sizeof(int32_t));
        cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t));
        cudaMalloc(&d_steps, h_steps.size() * sizeof(int32_t));
        cudaMalloc(&d_q, h_q.size() * sizeof(float));
        cudaMalloc(&d_scr, (size_t) n_q * scr_f * sizeof(float));
        cudaMalloc(&d_out_full, h_q.size() * sizeof(float));
        cudaMalloc(&d_out_evict, h_q.size() * sizeof(float));
        cudaMemcpy(d_pt_full, h_pt_full.data(), n_pages * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_pt_evict, h_pt_evict.data(), n_pages * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);

        q4_photon_configure(true, 1.0f, 0);
        KvHostPools hp{};
        hp.k_q = dev_hkq; hp.k_scale = dev_hks; hp.v_q4 = dev_hv4;
        q4_photon_register_pool_host(d_pt_full, n_kv_heads, kHD, KvHostPools{}, s.page_size, n_pages * s.page_size);
        q4_photon_register_pool_host(d_pt_evict, n_kv_heads, kHD, hp, s.page_size, n_pages * s.page_size);

        QsaAttnPools p_full{}; p_full.k_q = d_kq; p_full.k_scale = d_ks; p_full.v_q4 = d_v4; p_full.page_table = d_pt_full;
        QsaAttnPools p_evict = p_full; p_evict.page_table = d_pt_evict;
        qsa_decode_attn_batch(d_q, p_full, d_ids, d_steps, cap, s, d_scr, d_out_full, n_q, nullptr);
        qsa_decode_attn_batch(d_q, p_evict, d_ids, d_steps, cap, s, d_scr, d_out_evict, n_q, nullptr);
        cudaDeviceSynchronize();

        std::vector<float> h_full(h_q.size()), h_evict(h_q.size());
        cudaMemcpy(h_full.data(), d_out_full, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_evict.data(), d_out_evict, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost);
        double max_abs = 0.0;
        for (size_t i = 0; i < h_full.size(); ++i)
            max_abs = std::max(max_abs, std::fabs((double) h_full[i] - (double) h_evict[i]));

        // Also verify incremental prefill atom sync (chunked build from VRAM staging -> evicted decode with NO host fallback)
        int32_t* d_pt_prefill = nullptr;
        float* d_out_prefill = nullptr;
        cudaMalloc(&d_pt_prefill, n_pages * sizeof(int32_t));
        cudaMalloc(&d_out_prefill, h_q.size() * sizeof(float));
        cudaMemcpy(d_pt_prefill, h_pt_evict.data(), n_pages * sizeof(int32_t), cudaMemcpyHostToDevice);
        q4_photon_register_pool_host(d_pt_prefill, n_kv_heads, kHD, KvHostPools{}, s.page_size, n_pages * s.page_size);
        // Simulate 2 prefill chunks: [0, 192) then [192, n_kv), reading from VRAM-staged p_full
        q4_photon_prefill_sync_atoms(d_pt_prefill, p_full, 0, 192, s, nullptr);
        q4_photon_prefill_sync_atoms(d_pt_prefill, p_full, 192, n_kv, s, nullptr);
        QsaAttnPools p_prefill = p_full;
        p_prefill.page_table = d_pt_prefill;
        qsa_decode_attn_batch(d_q, p_prefill, d_ids, d_steps, cap, s, d_scr, d_out_prefill, n_q, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> h_prefill(h_q.size());
        cudaMemcpy(h_prefill.data(), d_out_prefill, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost);
        double max_abs_prefill = 0.0;
        for (size_t i = 0; i < h_full.size(); ++i)
            max_abs_prefill = std::max(max_abs_prefill, std::fabs((double) h_full[i] - (double) h_prefill[i]));

        // Verify CUDA/HIP Graph capture & replay with concurrent aux-stream fork/join overlap
        cudaStream_t cap_st = nullptr;
        cudaStreamCreateWithFlags(&cap_st, cudaStreamNonBlocking);
        float* d_out_graph = nullptr;
        cudaMalloc(&d_out_graph, h_q.size() * sizeof(float));
        cudaMemset(d_out_graph, 0, h_q.size() * sizeof(float));
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        cudaError_t cap_err = cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeGlobal);
        if (cap_err == cudaSuccess) {
            qsa_decode_attn_batch(d_q, p_full, d_ids, d_steps, cap, s, d_scr, d_out_graph, n_q, cap_st);
            cap_err = cudaStreamEndCapture(cap_st, &graph);
        }
        double max_abs_graph = 0.0;
        if (cap_err != cudaSuccess || !graph ||
            cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess ||
            cudaGraphLaunch(exec, cap_st) != cudaSuccess ||
            cudaStreamSynchronize(cap_st) != cudaSuccess) {
            std::fprintf(stderr, "photon_hip_parity: graph capture/replay failed: %s\n",
                         cudaGetErrorString(cap_err != cudaSuccess ? cap_err : cudaGetLastError()));
            return 1;
        }
        std::vector<float> h_graph(h_q.size());
        cudaMemcpy(h_graph.data(), d_out_graph, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < h_full.size(); ++i)
            max_abs_graph = std::max(max_abs_graph, std::fabs((double) h_full[i] - (double) h_graph[i]));
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        cudaFree(d_out_graph);
        cudaStreamDestroy(cap_st);

        q4_photon_invalidate_pool(d_pt_full, nullptr);
        q4_photon_invalidate_pool(d_pt_evict, nullptr);
        q4_photon_invalidate_pool(d_pt_prefill, nullptr);
        q4_photon_configure(false, 1.0f, 0);
        cudaFree(d_kq); cudaFree(d_ks); cudaFree(d_v4);
        cudaFreeHost(hp_kq); cudaFreeHost(hp_ks); cudaFreeHost(hp_v4);
        cudaFree(d_pt_full); cudaFree(d_pt_evict); cudaFree(d_pt_prefill); cudaFree(d_ids); cudaFree(d_steps);
        cudaFree(d_q); cudaFree(d_scr); cudaFree(d_out_full); cudaFree(d_out_evict); cudaFree(d_out_prefill);
        std::printf("photon_hip_parity (k8v4 hybrid evicted host fallback, n_q=%d): max_abs=%.3e\n", n_q, max_abs);
        std::printf("photon_hip_parity (k8v4 incremental prefill sync, n_q=%d): max_abs=%.3e\n", n_q, max_abs_prefill);
        std::printf("photon_hip_parity (k8v4 HIP/CUDA graph overlap, n_q=%d): max_abs=%.3e\n", n_q, max_abs_graph);
        if (max_abs > 1e-6 || max_abs_prefill > 1e-6 || max_abs_graph > 1e-6) return 1;
    }
    std::printf("PASS photon_hip_parity (VRAM + host-pinned offload + k8v4 hybrid evicted + prefill sync + graph overlap + QT=1/2/4 + slots)\n");
    return 0;
}
