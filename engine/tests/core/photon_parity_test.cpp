// tests/core/photon_parity_test.cpp - CPU reference & numerical parity test for
// Q4 PHOTON Zero-Drop QSA residual (#8511) and Q36 PHOTON Hierarchical KV (#8510),
// including Wave32/Wave64 32-lane sub-warp butterfly reduction parity (no GPU required).
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

constexpr int kHD = 256;
constexpr int kBlk = 64;
constexpr int kM = 2;
constexpr int kQ4Splits = 32;
constexpr int kQ36Splits = 96;

// Deterministic PRNG (xorshift64*)
struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ULL;
    uint64_t next() {
        uint64_t x = s;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s = x;
        return x * 0x2545F4914F6CDD1DULL;
    }
    float uniform(float lo, float hi) {
        const double u = (double) (next() >> 11) * (1.0 / 9007199254740992.0);
        return (float) (lo + (hi - lo) * u);
    }
};

// IEEE-754 binary16 round-to-nearest-even helpers (portable, matches GPU __float2half/__half2float)
uint16_t f32_to_f16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int32_t exp = (int32_t) ((u >> 23) & 0xffu) - 127;
    uint32_t mant = u & 0x007fffffu;
    if (exp == 128) {
        return (uint16_t) (sign | 0x7c00u | (mant ? 0x0200u : 0u));
    }
    if (exp > 15) return (uint16_t) (sign | 0x7c00u);
    if (exp >= -14) {
        const uint32_t h_exp = (uint32_t) (exp + 15) << 10;
        const uint32_t round_bit = (mant >> 12) & 1u;
        const uint32_t sticky = (mant & 0x0fffu) != 0u ? 1u : 0u;
        uint32_t h_mant = mant >> 13;
        if (round_bit && (sticky || (h_mant & 1u))) ++h_mant;
        return (uint16_t) (sign | (h_exp + h_mant));
    }
    if (exp >= -24) {
        mant |= 0x00800000u;
        const uint32_t shift = (uint32_t) (-14 - exp);
        const uint32_t h_mant = mant >> (shift + 13);
        return (uint16_t) (sign | h_mant);
    }
    return (uint16_t) sign;
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            int e = -14;
            uint32_t m = mant;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03ffu;
            u = sign | ((uint32_t) (e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Simulate explicit 32-lane sub-warp butterfly sum (__shfl_xor(v, off, 32))
// across either Wave32 (wavefront=32) or Wave64 (wavefront=64) execution.
// Because width=32 partitions any wavefront into independent 32-lane sub-warps,
// Wave32 and Wave64 must produce bit-identical results.
void sim_subwarp32_sum(float vals[256], int wavefront_size) {
    const int n_waves = 256 / wavefront_size;
    for (int w = 0; w < n_waves; ++w) {
        const int wbase = w * wavefront_size;
        for (int off = 16; off > 0; off >>= 1) {
            float tmp[64];
            for (int l = 0; l < wavefront_size; ++l) {
                const int sub_base = (l & ~31);
                const int partner = sub_base + ((l & 31) ^ off);
                tmp[l] = vals[wbase + l] + vals[wbase + partner];
            }
            for (int l = 0; l < wavefront_size; ++l) vals[wbase + l] = tmp[l];
        }
    }
}

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

// ---------------------------------------------------------------------------
// Test 1: Q4 PHOTON Zero-Drop QSA residual parity (FP64 ref vs kernel algorithm,
//         Wave32 & Wave64 sub-warp parity, coverage subtraction, alpha scaling)
// ---------------------------------------------------------------------------
void test_q4_photon_parity(int G) {
    Rng rng;
    const int n_kv_heads = 2;
    const int n_head = n_kv_heads * G;
    const int n_blks = 12;          // 768 tokens -> 12 full 64-tok blocks
    const int n_kv = n_blks * kBlk + 19;
    const int n_q = 4;
    const int cap = 256;
    const float scale = 1.0f / std::sqrt((float) kHD);
    const float alpha = 0.85f;
    const float log_alpha = std::log(alpha);

    // Generate FP16-rounded K, V [n_kv, n_kv_heads, kHD]
    std::vector<float> K((size_t) n_kv * n_kv_heads * kHD);
    std::vector<float> V((size_t) n_kv * n_kv_heads * kHD);
    for (float& x : K) x = f16_to_f32(f32_to_f16(rng.uniform(-0.8f, 0.8f)));
    for (float& x : V) x = f16_to_f32(f32_to_f16(rng.uniform(-0.8f, 0.8f)));

    // Generate Q [n_q, n_head, kHD]
    std::vector<float> Q((size_t) n_q * n_head * kHD);
    for (float& x : Q) x = rng.uniform(-0.5f, 0.5f);

    // Build synthetic QSA selections covering:
    // - block 0: 100% covered (64/64 -> rem=0, must be skipped)
    // - block 1: 50% covered (32/64 -> rem=32, log_adj = log_alpha + log(0.5))
    // - block 2: 25% covered (16/64 -> rem=48)
    // - blocks 3..10: 0% covered (0/64 -> rem=64)
    // - block 11: 100% covered + tail 19 tokens
    std::vector<int32_t> ids((size_t) n_q * cap, -1);
    std::vector<int> widths(n_q, 0);
    for (int qi = 0; qi < n_q; ++qi) {
        int w = 0;
        for (int i = 0; i < 64; ++i) ids[(size_t) qi * cap + w++] = i;              // blk 0 full
        for (int i = 0; i < 32; ++i) ids[(size_t) qi * cap + w++] = 64 + i * 2;     // blk 1 half
        for (int i = 0; i < 16; ++i) ids[(size_t) qi * cap + w++] = 128 + i * 4;    // blk 2 quarter
        for (int i = 0; i < 64; ++i) ids[(size_t) qi * cap + w++] = 11 * 64 + i;    // blk 11 full
        for (int i = 0; i < 19; ++i) ids[(size_t) qi * cap + w++] = 12 * 64 + i;    // tail
        widths[qi] = w;
    }

    // Step 1: Build Hopfield atoms with Wave32 and Wave64 simulation and verify bit-identical atoms
    auto build_atoms = [&](int wave_size, std::vector<uint16_t>& ak, std::vector<uint16_t>& av, std::vector<float>& alw) {
        ak.assign((size_t) n_blks * n_kv_heads * kM * kHD, 0);
        av.assign((size_t) n_blks * n_kv_heads * kM * kHD, 0);
        alw.assign((size_t) n_blks * n_kv_heads * kM, -1e20f);
        for (int blk = 0; blk < n_blks; ++blk) {
            for (int kvh = 0; kvh < n_kv_heads; ++kvh) {
                const int c0 = blk * kBlk;
                float mu[kHD] = {};
                for (int i = 0; i < kBlk; ++i) {
                    const float* kp = &K[((size_t) (c0 + i) * n_kv_heads + kvh) * kHD];
                    for (int d = 0; d < kHD; ++d) mu[d] += kp[d];
                }
                for (int d = 0; d < kHD; ++d) mu[d] *= (1.0f / (float) kBlk);

                float best_d2 = -1.0f;
                int best_i = 0;
                for (int i = 0; i < kBlk; ++i) {
                    const float* kp = &K[((size_t) (c0 + i) * n_kv_heads + kvh) * kHD];
                    float vals[kHD];
                    for (int d = 0; d < kHD; ++d) {
                        const float diff = kp[d] - mu[d];
                        vals[d] = diff * diff;
                    }
                    sim_subwarp32_sum(vals, wave_size);
                    float tot = 0.0f;
                    for (int w = 0; w < 8; ++w) tot += vals[w * 32];
                    if (tot > best_d2) { best_d2 = tot; best_i = i; }
                }

                float axis[kHD];
                const float* kfar = &K[((size_t) (c0 + best_i) * n_kv_heads + kvh) * kHD];
                for (int d = 0; d < kHD; ++d) axis[d] = kfar[d] - mu[d];

                uint64_t mask = 0ULL;
                for (int i = 0; i < kBlk; ++i) {
                    const float* kp = &K[((size_t) (c0 + i) * n_kv_heads + kvh) * kHD];
                    float vals[kHD];
                    for (int d = 0; d < kHD; ++d) vals[d] = (kp[d] - mu[d]) * axis[d];
                    sim_subwarp32_sum(vals, wave_size);
                    float tot = 0.0f;
                    for (int w = 0; w < 8; ++w) tot += vals[w * 32];
                    if (tot >= 0.0f) mask |= (1ULL << i);
                }

                const int cnt1 = __builtin_popcountll(mask);
                const int cnt0 = kBlk - cnt1;
                float k0[kHD] = {}, k1[kHD] = {}, v0[kHD] = {}, v1[kHD] = {};
                for (int i = 0; i < kBlk; ++i) {
                    const float* kp = &K[((size_t) (c0 + i) * n_kv_heads + kvh) * kHD];
                    const float* vp = &V[((size_t) (c0 + i) * n_kv_heads + kvh) * kHD];
                    if ((mask >> i) & 1ULL) {
                        for (int d = 0; d < kHD; ++d) { k1[d] += kp[d]; v1[d] += vp[d]; }
                    } else {
                        for (int d = 0; d < kHD; ++d) { k0[d] += kp[d]; v0[d] += vp[d]; }
                    }
                }
                const size_t base = ((size_t) blk * n_kv_heads + kvh) * kM;
                const float inv0 = cnt0 > 0 ? 1.0f / (float) cnt0 : 0.0f;
                const float inv1 = cnt1 > 0 ? 1.0f / (float) cnt1 : 0.0f;
                for (int d = 0; d < kHD; ++d) {
                    ak[(base + 0) * kHD + d] = f32_to_f16(k0[d] * inv0);
                    av[(base + 0) * kHD + d] = f32_to_f16(v0[d] * inv0);
                    ak[(base + 1) * kHD + d] = f32_to_f16(k1[d] * inv1);
                    av[(base + 1) * kHD + d] = f32_to_f16(v1[d] * inv1);
                }
                alw[base + 0] = cnt0 > 0 ? std::log((float) cnt0) : -1e20f;
                alw[base + 1] = cnt1 > 0 ? std::log((float) cnt1) : -1e20f;
            }
        }
    };

    std::vector<uint16_t> ak32, av32, ak64, av64;
    std::vector<float> alw32, alw64;
    build_atoms(32, ak32, av32, alw32);
    build_atoms(64, ak64, av64, alw64);
    check(ak32 == ak64 && av32 == av64 && alw32 == alw64, "Q4 PHOTON Wave32 vs Wave64 atoms must be bit-identical");

    // Step 2: Run split-K kernel simulation (raw chunks + 32 atom splits + unified LSE merge)
    // and compare against independent FP64 single-pass reference
    double max_abs = 0.0;
    for (int qi = 0; qi < n_q; ++qi) {
        const int width = widths[qi];
        const int32_t* q_ids = &ids[(size_t) qi * cap];
        std::vector<int> covered(n_blks, 0);
        for (int i = 0; i < width; ++i) {
            const int cell = q_ids[i];
            if (cell >= 0 && (cell >> 6) < n_blks) covered[cell >> 6]++;
        }
        check(covered[0] == 64 && covered[1] == 32 && covered[2] == 16 && covered[3] == 0 && covered[11] == 64,
              "Q4 PHOTON coverage count check");

        for (int h = 0; h < n_head; ++h) {
            const int kvh = h / G;
            const float* qp = &Q[((size_t) qi * n_head + h) * kHD];

            // --- Kernel path: raw chunks (64 cells/chunk) + 32 atom splits + LSE merge ---
            const int n_chunks = (cap + 63) / 64;
            std::vector<float> part_m(n_chunks, -FLT_MAX), part_l(n_chunks, 0.0f);
            std::vector<std::vector<float>> part_acc(n_chunks, std::vector<float>(kHD, 0.0f));
            for (int c = 0; c < n_chunks; ++c) {
                for (int off = 0; off < 64; ++off) {
                    const int idx = c * 64 + off;
                    if (idx >= width) break;
                    const int cell = q_ids[idx];
                    const float* kp = &K[((size_t) cell * n_kv_heads + kvh) * kHD];
                    const float* vp = &V[((size_t) cell * n_kv_heads + kvh) * kHD];
                    float dot = 0.0f;
                    for (int d = 0; d < kHD; ++d) dot = std::fma(qp[d], kp[d], dot);
                    dot *= scale;
                    const float m_new = std::fmax(part_m[c], dot);
                    const float e_old = (part_m[c] == -FLT_MAX) ? 0.0f : std::exp(part_m[c] - m_new);
                    const float e_new = std::exp(dot - m_new);
                    part_l[c] = part_l[c] * e_old + e_new;
                    for (int d = 0; d < kHD; ++d) part_acc[c][d] = std::fma(e_new, vp[d], part_acc[c][d] * e_old);
                    part_m[c] = m_new;
                }
            }

            std::vector<float> atom_m(kQ4Splits, -FLT_MAX), atom_l(kQ4Splits, 0.0f);
            std::vector<std::vector<float>> atom_acc(kQ4Splits, std::vector<float>(kHD, 0.0f));
            for (int s = 0; s < kQ4Splits; ++s) {
                for (int blk = s; blk < n_blks; blk += kQ4Splits) {
                    const int rem = kBlk - covered[blk];
                    if (rem <= 0) continue;
                    const float log_adj = log_alpha + (rem < kBlk ? std::log((float) rem / (float) kBlk) : 0.0f);
                    const size_t base = ((size_t) blk * n_kv_heads + kvh) * kM;
                    for (int a = 0; a < kM; ++a) {
                        const float lw = alw32[base + a] + log_adj;
                        if (lw <= -1e10f) continue;
                        float dot = 0.0f;
                        for (int d = 0; d < kHD; ++d) {
                            dot = std::fma(qp[d], f16_to_f32(ak32[(base + a) * kHD + d]), dot);
                        }
                        dot = dot * scale + lw;
                        const float m_new = std::fmax(atom_m[s], dot);
                        const float e_old = (atom_m[s] == -FLT_MAX) ? 0.0f : std::exp(atom_m[s] - m_new);
                        const float e_new = std::exp(dot - m_new);
                        atom_l[s] = atom_l[s] * e_old + e_new;
                        for (int d = 0; d < kHD; ++d) {
                            atom_acc[s][d] = std::fma(e_new, f16_to_f32(av32[(base + a) * kHD + d]), atom_acc[s][d] * e_old);
                        }
                        atom_m[s] = m_new;
                    }
                }
            }

            // Merge
            float M = -FLT_MAX;
            for (int c = 0; c < n_chunks; ++c) M = std::fmax(M, part_m[c]);
            for (int s = 0; s < kQ4Splits; ++s) M = std::fmax(M, atom_m[s]);
            float L = 0.0f;
            float out_k[kHD] = {};
            for (int c = 0; c < n_chunks; ++c) {
                if (part_m[c] == -FLT_MAX) continue;
                const float w = std::exp(part_m[c] - M);
                L = std::fma(part_l[c], w, L);
                for (int d = 0; d < kHD; ++d) out_k[d] = std::fma(part_acc[c][d], w, out_k[d]);
            }
            for (int s = 0; s < kQ4Splits; ++s) {
                if (atom_m[s] == -FLT_MAX) continue;
                const float w = std::exp(atom_m[s] - M);
                L = std::fma(atom_l[s], w, L);
                for (int d = 0; d < kHD; ++d) out_k[d] = std::fma(atom_acc[s][d], w, out_k[d]);
            }
            for (int d = 0; d < kHD; ++d) out_k[d] = L > 0.0f ? out_k[d] / L : 0.0f;

            // --- Independent FP64 single-pass reference ---
            std::vector<double> logits;
            std::vector<std::vector<double>> vals;
            for (int i = 0; i < width; ++i) {
                const int cell = q_ids[i];
                const float* kp = &K[((size_t) cell * n_kv_heads + kvh) * kHD];
                const float* vp = &V[((size_t) cell * n_kv_heads + kvh) * kHD];
                double dot = 0.0;
                for (int d = 0; d < kHD; ++d) dot += (double) qp[d] * (double) kp[d];
                logits.push_back(dot * (double) scale);
                std::vector<double> vr(kHD);
                for (int d = 0; d < kHD; ++d) vr[d] = (double) vp[d];
                vals.push_back(std::move(vr));
            }
            for (int blk = 0; blk < n_blks; ++blk) {
                const int rem = kBlk - covered[blk];
                if (rem <= 0) continue;
                const double log_adj = std::log((double) alpha) + std::log((double) rem / (double) kBlk);
                const size_t base = ((size_t) blk * n_kv_heads + kvh) * kM;
                for (int a = 0; a < kM; ++a) {
                    const double lw = (double) alw32[base + a] + log_adj;
                    if (lw <= -1e10) continue;
                    double dot = 0.0;
                    for (int d = 0; d < kHD; ++d) dot += (double) qp[d] * (double) f16_to_f32(ak32[(base + a) * kHD + d]);
                    logits.push_back(dot * (double) scale + lw);
                    std::vector<double> vr(kHD);
                    for (int d = 0; d < kHD; ++d) vr[d] = (double) f16_to_f32(av32[(base + a) * kHD + d]);
                    vals.push_back(std::move(vr));
                }
            }
            double mx = -1e300;
            for (double x : logits) mx = std::max(mx, x);
            double denom = 0.0;
            std::vector<double> out_ref(kHD, 0.0);
            for (size_t i = 0; i < logits.size(); ++i) {
                const double w = std::exp(logits[i] - mx);
                denom += w;
                for (int d = 0; d < kHD; ++d) out_ref[d] += w * vals[i][d];
            }
            for (int d = 0; d < kHD; ++d) {
                const double ref = denom > 0.0 ? out_ref[d] / denom : 0.0;
                max_abs = std::max(max_abs, std::fabs((double) out_k[d] - ref));
            }
        }
    }
    std::printf("PASS q4_photon_parity (G=%d, Wave32/Wave64): max_abs=%.3e\n", G, max_abs);
    check(max_abs < 1e-5, "Q4 PHOTON Split-K LSE merge must match FP64 reference within 1e-5");
}

// ---------------------------------------------------------------------------
// Test 2: Q36 PHOTON Hierarchical KV parity (#8510):
//         2-iter Modern Hopfield atoms, 256-bin histogram top-k, Split-K merge
// ---------------------------------------------------------------------------
void test_q36_photon_parity() {
    Rng rng;
    const int n_blks = 20;
    const int npos = (n_blks - 1) * kBlk + 37;   // partial final block
    const int last_valid = npos - (n_blks - 1) * kBlk;
    const float scale = 1.0f / std::sqrt((float) kHD);

    std::vector<float> K((size_t) npos * kHD), V((size_t) npos * kHD);
    for (float& x : K) x = f16_to_f32(f32_to_f16(rng.uniform(-0.7f, 0.7f)));
    for (float& x : V) x = f16_to_f32(f32_to_f16(rng.uniform(-0.7f, 0.7f)));
    std::vector<float> Q(kHD), gate(kHD);
    for (float& x : Q) x = rng.uniform(-0.5f, 0.5f);
    for (float& x : gate) x = rng.uniform(-1.0f, 1.0f);

    // Build m=2 Hopfield atoms for all full blocks [0 .. n_blks-2]
    std::vector<uint16_t> ak((size_t) n_blks * 2 * kHD, 0);
    std::vector<uint16_t> av((size_t) n_blks * 2 * kHD, 0);
    std::vector<float> alw((size_t) n_blks * 2, 0.0f);
    for (int blk = 0; blk < n_blks - 1; ++blk) {
        const int p_base = blk * kBlk;
        float s0[kHD] = {}, s1[kHD] = {};
        for (int n = 0; n < 32; ++n)
            for (int d = 0; d < kHD; ++d) s0[d] += K[(size_t) (p_base + n) * kHD + d] * (1.0f / 32.0f);
        for (int n = 32; n < 64; ++n)
            for (int d = 0; d < kHD; ++d) s1[d] += K[(size_t) (p_base + n) * kHD + d] * (1.0f / 32.0f);
        float a0[64], a1[64];
        for (int iter = 0; iter < 2; ++iter) {
            for (int n = 0; n < 64; ++n) {
                float d0 = 0.0f, d1 = 0.0f;
                for (int d = 0; d < kHD; ++d) {
                    const float kv = K[(size_t) (p_base + n) * kHD + d];
                    d0 += kv * s0[d];
                    d1 += kv * s1[d];
                }
                a0[n] = d0 * 0.0625f;
                a1[n] = d1 * 0.0625f;
            }
            auto softmax64 = [](float* a) {
                float mx = -FLT_MAX;
                for (int i = 0; i < 64; ++i) mx = std::fmax(mx, a[i]);
                float sum = 0.0f;
                for (int i = 0; i < 64; ++i) { a[i] = std::exp(a[i] - mx); sum += a[i]; }
                for (int i = 0; i < 64; ++i) a[i] /= sum;
            };
            softmax64(a0);
            softmax64(a1);
            float ns0[kHD] = {}, ns1[kHD] = {};
            for (int n = 0; n < 64; ++n) {
                for (int d = 0; d < kHD; ++d) {
                    const float kv = K[(size_t) (p_base + n) * kHD + d];
                    ns0[d] += a0[n] * kv;
                    ns1[d] += a1[n] * kv;
                }
            }
            std::memcpy(s0, ns0, sizeof(s0));
            std::memcpy(s1, ns1, sizeof(s1));
        }
        float v0[kHD] = {}, v1[kHD] = {};
        for (int n = 0; n < 64; ++n) {
            for (int d = 0; d < kHD; ++d) {
                const float vv = V[(size_t) (p_base + n) * kHD + d];
                v0[d] += a0[n] * vv;
                v1[d] += a1[n] * vv;
            }
        }
        for (int d = 0; d < kHD; ++d) {
            ak[((size_t) blk * 2 + 0) * kHD + d] = f32_to_f16(s0[d]);
            ak[((size_t) blk * 2 + 1) * kHD + d] = f32_to_f16(s1[d]);
            av[((size_t) blk * 2 + 0) * kHD + d] = f32_to_f16(v0[d]);
            av[((size_t) blk * 2 + 1) * kHD + d] = f32_to_f16(v1[d]);
        }
        float m0 = 0.0f;
        for (int n = 0; n < 64; ++n) {
            float d0 = 0.0f, d1 = 0.0f;
            for (int d = 0; d < kHD; ++d) {
                const float kv = K[(size_t) (p_base + n) * kHD + d];
                d0 += kv * s0[d];
                d1 += kv * s1[d];
            }
            m0 += 1.0f / (1.0f + std::exp((d1 - d0) * 0.0625f));
        }
        alw[(size_t) blk * 2 + 0] = std::log(std::fmax(m0, 1e-3f));
        alw[(size_t) blk * 2 + 1] = std::log(std::fmax(64.0f - m0, 1e-3f));
    }

    // Check 1: Dense mode (open_ratio = 1.0) Split-K vs exact FP64 dense attention
    {
        const int total_tiles = n_blks;
        const int tps = (total_tiles + kQ36Splits - 1) / kQ36Splits;
        std::vector<float> pm(kQ36Splits, -INFINITY), pl(kQ36Splits, 0.0f);
        std::vector<std::vector<float>> pacc(kQ36Splits, std::vector<float>(kHD, 0.0f));
        for (int s = 0; s < kQ36Splits; ++s) {
            const int ts = s * tps, te = std::min(ts + tps, total_tiles);
            for (int blk = ts; blk < te; ++blk) {
                const int n_tok = (blk == n_blks - 1) ? last_valid : kBlk;
                for (int off = 0; off < n_tok; ++off) {
                    const int p = blk * kBlk + off;
                    float dot = 0.0f;
                    for (int d = 0; d < kHD; ++d) dot += (Q[d] * scale) * K[(size_t) p * kHD + d];
                    const float m_new = std::fmax(pm[s], dot);
                    const float a = pl[s] > 0.0f ? std::exp(pm[s] - m_new) : 0.0f;
                    const float ew = std::exp(dot - m_new);
                    pl[s] = pl[s] * a + ew;
                    for (int d = 0; d < kHD; ++d) pacc[s][d] = pacc[s][d] * a + ew * V[(size_t) p * kHD + d];
                    pm[s] = m_new;
                }
            }
        }
        float M = -INFINITY;
        for (int s = 0; s < kQ36Splits; ++s) if (pl[s] > 0.0f) M = std::fmax(M, pm[s]);
        double max_abs = 0.0;
        // FP64 reference
        std::vector<double> sc(npos);
        double mx = -1e300;
        for (int p = 0; p < npos; ++p) {
            double dot = 0.0;
            for (int d = 0; d < kHD; ++d) dot += (double) Q[d] * (double) K[(size_t) p * kHD + d];
            sc[p] = dot * (double) scale;
            mx = std::max(mx, sc[p]);
        }
        double denom = 0.0;
        std::vector<double> ref(kHD, 0.0);
        for (int p = 0; p < npos; ++p) {
            const double w = std::exp(sc[p] - mx);
            denom += w;
            for (int d = 0; d < kHD; ++d) ref[d] += w * (double) V[(size_t) p * kHD + d];
        }
        for (int d = 0; d < kHD; ++d) {
            float num = 0.0f, den = 0.0f;
            for (int s = 0; s < kQ36Splits; ++s) {
                if (pl[s] > 0.0f) {
                    const float w = std::exp(pm[s] - M);
                    num += w * pacc[s][d];
                    den += w * pl[s];
                }
            }
            const float sg = 1.0f / (1.0f + std::exp(-gate[d]));
            const float got = (den > 0.0f ? num / den : 0.0f) * sg;
            const double exp_v = (ref[d] / denom) * (1.0 / (1.0 + std::exp(-(double) gate[d])));
            max_abs = std::max(max_abs, std::fabs((double) got - exp_v));
        }
        std::printf("PASS q36_photon_dense_parity: max_abs=%.3e\n", max_abs);
        check(max_abs < 1e-5, "Q36 PHOTON dense Split-K must match FP64 reference within 1e-5");
    }

    // Check 2: 256-bin histogram top-k selector
    {
        const int n_mid = n_blks - 3;
        const int k_req = std::max(4, (int) (n_mid * 0.25f));
        std::vector<float> scores(n_blks, -1e9f);
        for (int b = 1; b <= n_mid; ++b) {
            float best = -1e9f;
            for (int m = 0; m < 2; ++m) {
                float dot = 0.0f;
                for (int d = 0; d < kHD; ++d) dot += (Q[d] * scale) * f16_to_f32(ak[((size_t) b * 2 + m) * kHD + d]);
                best = std::fmax(best, dot + alw[(size_t) b * 2 + m]);
            }
            scores[b] = best;
        }
        float mn = 1e30f, mx = -1e30f;
        for (int b = 1; b <= n_mid; ++b) { mn = std::fmin(mn, scores[b]); mx = std::fmax(mx, scores[b]); }
        const float ispan = (mx - mn > 1e-6f) ? (255.0f / (mx - mn)) : 0.0f;
        int hist[256] = {};
        auto bin_of = [&](float v) {
            int bin = (ispan > 0.0f) ? (int) ((v - mn) * ispan) : 255;
            return std::max(0, std::min(255, bin));
        };
        for (int b = 1; b <= n_mid; ++b) hist[bin_of(scores[b])]++;
        int acc = 0, cut = 0;
        for (int i = 255; i >= 0; --i) { acc += hist[i]; if (acc >= k_req) { cut = i; break; } }
        std::vector<int> opened;
        std::vector<uint8_t> mask(n_blks, 0);
        for (int b = 1; b <= n_mid; ++b) {
            if (bin_of(scores[b]) > cut && (int) opened.size() < k_req) { opened.push_back(b); mask[b] = 1; }
        }
        for (int b = 1; b <= n_mid; ++b) {
            if (bin_of(scores[b]) == cut && (int) opened.size() < k_req) { opened.push_back(b); mask[b] = 1; }
        }
        check((int) opened.size() == k_req, "Q36 PHOTON histogram top-k must select exactly k_req blocks");
        for (int b : opened) check(bin_of(scores[b]) >= cut && mask[b] == 1, "Q36 PHOTON selected block bin >= cut");
        std::printf("PASS q36_photon_hist_topk (n_mid=%d, k_req=%d, cut=%d)\n", n_mid, k_req, cut);
    }
}


// ---------------------------------------------------------------------------
// Test 3: Q4 PHOTON hip-opt algorithm parity:
//   - Per-split local coverage (SPLITS=16 and SPLITS=32) with 4-cell coalesced counting
//   - Exact d_built[2] = {built_blks, last_n_kv} state machine (forward no-op vs rollback rebuild)
// ---------------------------------------------------------------------------
void test_q4_photon_opt_invariants() {
    Rng rng;
    const int n_pblks = 73;
    const int width = 337;  // non-multiple of 4 to test tail path
    std::vector<int32_t> q_ids(width);
    // Mix of 4-aligned same-block runs (QSA 4-tok blocks), mixed runs, out-of-range, and -1 sentinels
    int pos = 0;
    while (pos + 4 <= width - 5) {
        const int mode = (int) (rng.next() % 5);
        if (mode < 3) {
            const int blk = (int) (rng.next() % (n_pblks + 3));
            const int base = blk * 64 + (int) (rng.next() % 15) * 4;
            for (int k = 0; k < 4; ++k) q_ids[pos + k] = base + k;
        } else if (mode == 3) {
            for (int k = 0; k < 4; ++k) q_ids[pos + k] = (int) (rng.next() % ((n_pblks + 2) * 64));
        } else {
            q_ids[pos + 0] = -1;
            q_ids[pos + 1] = (int) (rng.next() % (n_pblks * 64));
            q_ids[pos + 2] = -1;
            q_ids[pos + 3] = (int) (rng.next() % (n_pblks * 64));
        }
        pos += 4;
    }
    while (pos < width) {
        q_ids[pos++] = (int) (rng.next() % (n_pblks * 64));
    }

    // Reference full coverage array
    std::vector<uint32_t> ref_cnt(n_pblks, 0u);
    for (int i = 0; i < width; ++i) {
        if (q_ids[i] >= 0 && (q_ids[i] >> 6) < n_pblks) ref_cnt[q_ids[i] >> 6]++;
    }

    // Verify per-split local counting with 4-cell coalescing for both SPLITS=16 and SPLITS=32
    for (int splits : {16, 32}) {
        const int shift = (splits == 32) ? 5 : 4;
        const int width4 = width & ~3;
        for (int split = 0; split < splits; ++split) {
            const int n_local = (split < n_pblks) ? (((n_pblks - 1 - split) >> shift) + 1) : 0;
            std::vector<uint32_t> s_cnt(n_local, 0u);
            for (int i = 0; i < width4; i += 4) {
                const int c0 = q_ids[i], c1 = q_ids[i + 1], c2 = q_ids[i + 2], c3 = q_ids[i + 3];
                if ((c0 | c1 | c2 | c3) >= 0) {
                    const int b0 = c0 >> 6, b1 = c1 >> 6, b2 = c2 >> 6, b3 = c3 >> 6;
                    if (b0 == b1 && b0 == b2 && b0 == b3) {
                        if (b0 < n_pblks && (b0 & (splits - 1)) == split) {
                            s_cnt[b0 >> shift] += 4u;
                        }
                        continue;
                    }
                }
                const int cs[4] = {c0, c1, c2, c3};
                for (int k = 0; k < 4; ++k) {
                    if (cs[k] >= 0) {
                        const int b = cs[k] >> 6;
                        if (b < n_pblks && (b & (splits - 1)) == split) s_cnt[b >> shift] += 1u;
                    }
                }
            }
            for (int i = width4; i < width; ++i) {
                const int c = q_ids[i];
                if (c >= 0) {
                    const int b = c >> 6;
                    if (b < n_pblks && (b & (splits - 1)) == split) s_cnt[b >> shift] += 1u;
                }
            }
            for (int li = 0; li < n_local; ++li) {
                const int blk = split + (li << shift);
                check(s_cnt[li] == ref_cnt[blk], "per-split 4-cell coalesced count must match reference exactly");
            }
        }
    }

    // Verify d_built[2] = {built, last_nkv} state machine
    auto sync_range = [](int built, int last_nkv, int n_kv, int max_blks, int& out_start, int& out_target) -> bool {
        int target = std::min(max_blks, n_kv / kBlk);
        int start = built;
        if (built == 0 || target < built) {
            start = (built == 0) ? 0 : std::max(0, target - 1);
        } else if (target == built) {
            if (target > 0 && n_kv <= last_nkv) start = target - 1;
            else return false;  // true no-op
        }
        out_start = start;
        out_target = target;
        return start < target;
    };
    int s = 0, t = 0;
    check(sync_range(0, 0, 130, 512, s, t) && s == 0 && t == 2, "initial build must build [0, 2)");
    check(!sync_range(2, 130, 131, 512, s, t), "forward step within same block (n_kv%64<8) must be a no-op");
    check(sync_range(2, 131, 130, 512, s, t) && s == 1 && t == 2, "rollback within same target must rebuild last block");
    check(sync_range(2, 131, 192, 512, s, t) && s == 2 && t == 3, "crossing block boundary must build only [2, 3)");
    check(sync_range(3, 192, 128, 512, s, t) && s == 1 && t == 2, "rollback across boundary must rebuild [1, 2)");
    std::printf("PASS q4_photon_opt_invariants (SPLITS=16/32 coalesced count + d_built rollback)\n");
}


// ---------------------------------------------------------------------------
// 5. Round 2 optimization invariants:
//   - Query-tiled atom scan (QT=2/4, SPLITS=16/32) vs untiled (QT=1) with heterogeneous n_kv/width & tail tiles
//   - Sub-warp 0 parallel DPP merge (1 barrier) vs serial merge across n_act=0..64, n_atom_act=0..32
// ---------------------------------------------------------------------------
void test_q4_photon_opt2_invariants() {
    Rng rng;
    const int n_blks = 45;
    const float scale = 1.0f / std::sqrt((float) kHD);
    const float log_alpha = std::log(1.0f);

    // Build synthetic Hopfield atom bank
    std::vector<float> ak((size_t) n_blks * kM * kHD), av((size_t) n_blks * kM * kHD);
    std::vector<float> alw((size_t) n_blks * kM);
    for (int b = 0; b < n_blks; ++b) {
        for (int a = 0; a < kM; ++a) {
            const int cnt = (b == 7 && a == 1) ? 0 : (16 + (int) (rng.next() % 33));
            alw[(size_t) b * kM + a] = cnt > 0 ? std::log((float) cnt) : -1e20f;
            for (int d = 0; d < kHD; ++d) {
                ak[((size_t) b * kM + a) * kHD + d] = rng.uniform(-0.6f, 0.6f);
                av[((size_t) b * kM + a) * kHD + d] = rng.uniform(-0.6f, 0.6f);
            }
        }
    }

    // Test heterogeneous n_q = 5 (partial tail tile for QT=4) and n_q = 8 (full 2 tiles for QT=4)
    for (int n_q : {3, 5, 7, 8}) {
        const int splits = (n_q >= 6) ? 16 : 32;
        const int shift = (splits == 32) ? 5 : 4;
        const int qt = (n_q >= 4) ? 4 : 2;

        std::vector<int> n_kv_v(n_q), width_v(n_q);
        std::vector<std::vector<uint32_t>> cov(n_q, std::vector<uint32_t>(n_blks, 0u));
        std::vector<std::vector<float>> qv(n_q, std::vector<float>(kHD));
        for (int qi = 0; qi < n_q; ++qi) {
            // Mix active, fully-covered (n_kv == width), and varying block counts in the same tile
            n_kv_v[qi] = (qi == 2) ? 128 : (64 * (20 + qi * 3) + 17);
            width_v[qi] = (qi == 2) ? 128 : (128 + qi * 16);
            for (int d = 0; d < kHD; ++d) qv[qi][d] = rng.uniform(-0.5f, 0.5f);
            const int nb = std::min(n_blks, n_kv_v[qi] / kBlk);
            for (int b = 0; b < nb; ++b) {
                const int m = (int) (rng.next() % 4);
                cov[qi][b] = (m == 0) ? 64u : (m == 1 ? 0u : (uint32_t) (rng.next() % 64));
            }
        }

        auto run_scan = [&](int tile_q, std::vector<float>& out_m, std::vector<float>& out_l,
                            std::vector<float>& out_acc) {
            out_m.assign((size_t) n_q * splits, -FLT_MAX);
            out_l.assign((size_t) n_q * splits, 0.0f);
            out_acc.assign((size_t) n_q * splits * kHD, 0.0f);
            const int z_tiles = (n_q + tile_q - 1) / tile_q;
            for (int z = 0; z < z_tiles; ++z) {
                const int q0 = z * tile_q;
                for (int split = 0; split < splits; ++split) {
                    std::vector<int> n_local(tile_q, 0);
                    std::vector<bool> act(tile_q, false);
                    int max_nl = 0;
                    bool any_act = false;
                    for (int qj = 0; qj < tile_q; ++qj) {
                        const int qi = q0 + qj;
                        if (qi < n_q) {
                            const int nb = std::min(n_blks, n_kv_v[qi] / kBlk);
                            const int nl = (split < nb) ? (((nb - 1 - split) >> shift) + 1) : 0;
                            n_local[qj] = nl;
                            act[qj] = (nl > 0 && n_kv_v[qi] > width_v[qi]);
                            if (act[qj]) { any_act = true; max_nl = std::max(max_nl, nl); }
                        }
                    }
                    if (!any_act) continue;
                    std::vector<float> mr(tile_q, -FLT_MAX), lr(tile_q, 0.0f);
                    std::vector<std::vector<float>> acc(tile_q, std::vector<float>(kHD, 0.0f));
                    for (int li = 0; li < max_nl; ++li) {
                        std::vector<int> rem(tile_q, 0);
                        std::vector<float> ladj(tile_q, 0.0f);
                        bool any_r = false;
                        const int blk = split + (li << shift);
                        for (int qj = 0; qj < tile_q; ++qj) {
                            if (act[qj] && li < n_local[qj]) {
                                const int r = kBlk - (int) cov[q0 + qj][blk];
                                rem[qj] = r;
                                if (r > 0) {
                                    any_r = true;
                                    ladj[qj] = log_alpha + (r < kBlk ? std::log((float) r * (1.0f / (float) kBlk)) : 0.0f);
                                }
                            }
                        }
                        if (!any_r) continue;
                        for (int a = 0; a < kM; ++a) {
                            const float blw = alw[(size_t) blk * kM + a];
                            if (blw <= -1e10f) continue;
                            for (int qj = 0; qj < tile_q; ++qj) {
                                if (rem[qj] <= 0) continue;
                                const float lw = blw + ladj[qj];
                                if (lw <= -1e10f) continue;
                                float dot = 0.0f;
                                for (int d = 0; d < kHD; ++d)
                                    dot = std::fma(qv[q0 + qj][d], ak[((size_t) blk * kM + a) * kHD + d], dot);
                                dot = dot * scale + lw;
                                const float mn = std::fmax(mr[qj], dot);
                                const float eo = (mr[qj] == -FLT_MAX) ? 0.0f : std::exp(mr[qj] - mn);
                                const float en = std::exp(dot - mn);
                                lr[qj] = lr[qj] * eo + en;
                                for (int d = 0; d < kHD; ++d)
                                    acc[qj][d] = std::fma(en, av[((size_t) blk * kM + a) * kHD + d], acc[qj][d] * eo);
                                mr[qj] = mn;
                            }
                        }
                    }
                    for (int qj = 0; qj < tile_q; ++qj) {
                        const int qi = q0 + qj;
                        if (qi >= n_q) continue;
                        const size_t slot = (size_t) qi * splits + split;
                        out_m[slot] = mr[qj];
                        out_l[slot] = lr[qj];
                        if (act[qj]) {
                            for (int d = 0; d < kHD; ++d) out_acc[slot * kHD + d] = acc[qj][d];
                        }
                    }
                }
            }
        };

        std::vector<float> m1, l1, a1, mt, lt, at;
        run_scan(1, m1, l1, a1);
        run_scan(qt, mt, lt, at);
        check(m1 == mt && l1 == lt && a1 == at, "query-tiled atom scan must be bit-identical to untiled");
    }

    // Verify sub-warp 0 parallel DPP merge vs serial reference
    for (int n_act : {0, 1, 17, 32, 33, 64}) {
        for (int n_atom : {0, 1, 16, 32}) {
            std::vector<float> pm(n_act), pl(n_act), pa((size_t) n_act * kHD);
            std::vector<float> am(n_atom), al(n_atom), aa((size_t) n_atom * kHD);
            for (int c = 0; c < n_act; ++c) {
                const bool masked = (c % 5 == 3);
                pm[c] = masked ? -FLT_MAX : rng.uniform(-6.0f, 6.0f);
                pl[c] = masked ? 0.0f : rng.uniform(0.1f, 5.0f);
                for (int d = 0; d < kHD; ++d) pa[(size_t) c * kHD + d] = rng.uniform(-1.0f, 1.0f);
            }
            for (int s = 0; s < n_atom; ++s) {
                const bool masked = (s % 4 == 2);
                am[s] = masked ? -FLT_MAX : rng.uniform(-6.0f, 6.0f);
                al[s] = masked ? 0.0f : rng.uniform(0.1f, 5.0f);
                for (int d = 0; d < kHD; ++d) aa[(size_t) s * kHD + d] = rng.uniform(-1.0f, 1.0f);
            }

            // Serial reference
            float M_ref = -FLT_MAX;
            for (int c = 0; c < n_act; ++c) M_ref = std::fmax(M_ref, pm[c]);
            for (int s = 0; s < n_atom; ++s) M_ref = std::fmax(M_ref, am[s]);
            float L_ref = 0.0f;
            std::vector<float> out_ref(kHD, 0.0f);
            for (int c = 0; c < n_act; ++c) {
                if (pm[c] == -FLT_MAX) continue;
                const float w = std::exp(pm[c] - M_ref);
                L_ref = std::fma(pl[c], w, L_ref);
                for (int d = 0; d < kHD; ++d) out_ref[d] = std::fma(pa[(size_t) c * kHD + d], w, out_ref[d]);
            }
            for (int s = 0; s < n_atom; ++s) {
                if (am[s] == -FLT_MAX) continue;
                const float w = std::exp(am[s] - M_ref);
                L_ref = std::fma(al[s], w, L_ref);
                for (int d = 0; d < kHD; ++d) out_ref[d] = std::fma(aa[(size_t) s * kHD + d], w, out_ref[d]);
            }
            for (int d = 0; d < kHD; ++d) out_ref[d] = L_ref > 0.0f ? (out_ref[d] / L_ref) : 0.0f;

            // Sub-warp 0 parallel model (exact 32-lane butterfly)
            float lane_m[32];
            for (int l = 0; l < 32; ++l) {
                const float m0 = (l < n_act) ? pm[l] : -FLT_MAX;
                const float m1 = (l + 32 < n_act) ? pm[l + 32] : -FLT_MAX;
                const float ma = (l < n_atom) ? am[l] : -FLT_MAX;
                lane_m[l] = std::fmax(std::fmax(m0, m1), ma);
            }
            for (int o = 16; o > 0; o >>= 1) {
                float nxt[32];
                for (int l = 0; l < 32; ++l) nxt[l] = std::fmax(lane_m[l], lane_m[l ^ o]);
                std::memcpy(lane_m, nxt, sizeof(lane_m));
            }
            const float M_par = lane_m[0];
            check(M_par == M_ref, "sub-warp max M must match serial M exactly");

            std::vector<float> sw_raw(64, 0.0f), sw_atom(32, 0.0f);
            float lane_l[32] = {};
            for (int l = 0; l < 32; ++l) {
                if (l < n_act) {
                    const float w0 = (pm[l] == -FLT_MAX) ? 0.0f : std::exp(pm[l] - M_par);
                    sw_raw[l] = w0;
                    if (w0 != 0.0f) lane_l[l] = std::fma(pl[l], w0, lane_l[l]);
                }
                if (l + 32 < n_act) {
                    const float w1 = (pm[l + 32] == -FLT_MAX) ? 0.0f : std::exp(pm[l + 32] - M_par);
                    sw_raw[l + 32] = w1;
                    if (w1 != 0.0f) lane_l[l] = std::fma(pl[l + 32], w1, lane_l[l]);
                }
                if (l < n_atom) {
                    const float wa = (am[l] == -FLT_MAX) ? 0.0f : std::exp(am[l] - M_par);
                    sw_atom[l] = wa;
                    if (wa != 0.0f) lane_l[l] = std::fma(al[l], wa, lane_l[l]);
                }
            }
            for (int o = 16; o > 0; o >>= 1) {
                float nxt[32];
                for (int l = 0; l < 32; ++l) nxt[l] = lane_l[l] + lane_l[l ^ o];
                std::memcpy(lane_l, nxt, sizeof(lane_l));
            }
            const float inv_L = lane_l[0] > 0.0f ? (1.0f / lane_l[0]) : 0.0f;
            double max_d = 0.0;
            for (int d = 0; d < kHD; ++d) {
                float acc = 0.0f;
                for (int c = 0; c < n_act; ++c)
                    if (sw_raw[c] != 0.0f) acc = std::fma(pa[(size_t) c * kHD + d], sw_raw[c], acc);
                for (int s = 0; s < n_atom; ++s)
                    if (sw_atom[s] != 0.0f) acc = std::fma(aa[(size_t) s * kHD + d], sw_atom[s], acc);
                max_d = std::max(max_d, std::fabs((double) (acc * inv_L) - (double) out_ref[d]));
            }
            check(max_d < 1e-5, "sub-warp parallel merge must match serial merge within 1e-5");
        }
    }
    std::printf("PASS q4_photon_opt2_invariants (QT=2/4 query-tiled scan + 1-barrier sub-warp DPP merge)\n");
}

}  // namespace

int main() {
    test_q4_photon_parity(8);   // Qwen4 / q4_lite (H=16, HKV=2 -> G=8)
    test_q4_photon_parity(12);  // Flash-Next (G=12)
    test_q36_photon_parity();   // Qwen3.6 / strata-q36
    test_q4_photon_opt_invariants();
    test_q4_photon_opt2_invariants();
    // Round 3 invariant: reduce8 (G <= 8, saves 32 VGPRs at NC=4) is bit-for-bit identical to reduce12
    {
        Rng rng;
        for (int trial = 0; trial < 32; ++trial) {
            float part16[32][16] = {};
            float part8[32][8] = {};
            for (int l = 0; l < 32; ++l) {
                for (int h = 0; h < 8; ++h) {
                    const float v = rng.uniform(-3.0f, 3.0f);
                    part16[l][h] = v;
                    part8[l][h] = v;
                }
            }
            // Reference reduce12 (shfl_x<M> reads the value computed by source lane l^M)
            float r8_ref[32][8], r4_ref[32][4], r2_ref[32][2], out_ref[32];
            for (int l = 0; l < 32; ++l) {
                const bool hi = (l & 16) != 0, shi = ((l ^ 16) & 16) != 0;
                for (int i = 0; i < 8; ++i)
                    r8_ref[l][i] = (hi ? part16[l][i + 8] : part16[l][i]) +
                                   (shi ? part16[l ^ 16][i] : part16[l ^ 16][i + 8]);
            }
            for (int l = 0; l < 32; ++l) {
                const bool hi = (l & 8) != 0, shi = ((l ^ 8) & 8) != 0;
                for (int i = 0; i < 4; ++i)
                    r4_ref[l][i] = (hi ? r8_ref[l][i + 4] : r8_ref[l][i]) +
                                   (shi ? r8_ref[l ^ 8][i] : r8_ref[l ^ 8][i + 4]);
            }
            for (int l = 0; l < 32; ++l) {
                const bool hi = (l & 4) != 0, shi = ((l ^ 4) & 4) != 0;
                for (int i = 0; i < 2; ++i)
                    r2_ref[l][i] = (hi ? r4_ref[l][i + 2] : r4_ref[l][i]) +
                                   (shi ? r4_ref[l ^ 4][i] : r4_ref[l ^ 4][i + 2]);
            }
            float r1_ref[32];
            for (int l = 0; l < 32; ++l) {
                const bool hi = (l & 2) != 0, shi = ((l ^ 2) & 2) != 0;
                r1_ref[l] = (hi ? r2_ref[l][1] : r2_ref[l][0]) +
                            (shi ? r2_ref[l ^ 2][0] : r2_ref[l ^ 2][1]);
            }
            for (int l = 0; l < 32; ++l) out_ref[l] = r1_ref[l] + r1_ref[l ^ 1];

            // New reduce8
            float r8_new[32][8], r4_new[32][4], r2_new[32][2], r1_new[32], out_new[32];
            for (int l = 0; l < 32; ++l)
                for (int i = 0; i < 8; ++i) r8_new[l][i] = part8[l][i] + part8[l ^ 16][i];
            for (int l = 0; l < 32; ++l) {
                const bool hi = (l & 8) != 0, shi = ((l ^ 8) & 8) != 0;
                for (int i = 0; i < 4; ++i)
                    r4_new[l][i] = (hi ? r8_new[l][i + 4] : r8_new[l][i]) +
                                   (shi ? r8_new[l ^ 8][i] : r8_new[l ^ 8][i + 4]);
            }
            for (int l = 0; l < 32; ++l) {
                const bool hi = (l & 4) != 0, shi = ((l ^ 4) & 4) != 0;
                for (int i = 0; i < 2; ++i)
                    r2_new[l][i] = (hi ? r4_new[l][i + 2] : r4_new[l][i]) +
                                   (shi ? r4_new[l ^ 4][i] : r4_new[l ^ 4][i + 2]);
            }
            for (int l = 0; l < 32; ++l) {
                const bool hi = (l & 2) != 0, shi = ((l ^ 2) & 2) != 0;
                r1_new[l] = (hi ? r2_new[l][1] : r2_new[l][0]) +
                            (shi ? r2_new[l ^ 2][0] : r2_new[l ^ 2][1]);
            }
            for (int l = 0; l < 32; ++l) out_new[l] = r1_new[l] + r1_new[l ^ 1];

            for (int l = 0; l < 16; ++l) {
                if ((l & 1) == 0) {
                    check(std::memcmp(&out_ref[l], &out_new[l], sizeof(float)) == 0,
                          "reduce8 must be bit-for-bit identical to reduce12 for G<=8");
                }
            }
        }
        std::printf("PASS q4_photon_opt3_invariants (reduce8 bit-exact vs reduce12 for G=8)\n");
    }
    {
        // Round-4 invariants:
        // (1) kv_warp_inclusive_scan (Wave32 DPP row_shr 1/2/4/8 + lane-15 cross-row broadcast)
        uint32_t st4 = 20261207u;
        auto next_u32 = [&]() -> uint32_t {
            st4 ^= st4 << 13; st4 ^= st4 >> 17; st4 ^= st4 << 5;
            return st4;
        };
        auto next_f32 = [&]() -> float {
            return ((float) (next_u32() & 0xffffffu) / (float) 0x800000u - 1.0f) * 8.0f;
        };
        for (int trial = 0; trial < 200; ++trial) {
            int v[32], x[32], ref[32];
            for (int l = 0; l < 32; ++l) { v[l] = (int) (next_u32() & 1u); x[l] = v[l]; }
            ref[0] = v[0];
            for (int l = 1; l < 32; ++l) ref[l] = ref[l - 1] + v[l];
            for (int sh : {1, 2, 4, 8}) {
                int tmp[32];
                for (int l = 0; l < 32; ++l) {
                    const int row_base = l & ~15;
                    const int src = l - sh;
                    tmp[l] = x[l] + (src >= row_base ? x[src] : 0);
                }
                for (int l = 0; l < 32; ++l) x[l] = tmp[l];
            }
            const int row0_sum = x[15];
            for (int l = 16; l < 32; ++l) x[l] += row0_sum;
            for (int l = 0; l < 32; ++l) check(x[l] == ref[l], "kv_warp_inclusive_scan DPP mismatch");
        }
        // (2) Flattened (q, i) binary search mapping across varying widths (incl. 0-width queries)
        const int ws[8] = {515, 0, 515, 128, 0, 2051, 1, 512};
        int off[9]; off[0] = 0;
        for (int q = 0; q < 8; ++q) off[q + 1] = off[q] + ws[q];
        int expect_q = 0, expect_i = 0;
        for (int g = 0; g < off[8]; ++g) {
            while (expect_i >= ws[expect_q]) { ++expect_q; expect_i = 0; }
            int lo = 0, hi = 7;
            while (lo < hi) {
                const int mid = (lo + hi + 1) >> 1;
                if (off[mid] <= g) lo = mid; else hi = mid - 1;
            }
            check(lo == expect_q && (g - off[lo]) == expect_i, "kv_stream flattened (q,i) binary search mismatch");
            ++expect_i;
        }
        // (3) Flat copy_block_runs multi-array index mapping for K8V4 (128, 4, 72)
        const int k8v4_lens[4] = {2048, 64, 1152, 0};
        const int n0 = k8v4_lens[0] >> 4, n1 = k8v4_lens[1] >> 4, n2 = k8v4_lens[2] >> 4;
        const int e1 = n0 + n1, e2 = e1 + n2;
        int seen[3] = {0, 0, 0};
        for (int idx = 0; idx < e2; ++idx) {
            int a, i;
            if (idx < n0) { a = 0; i = idx; }
            else if (idx < e1) { a = 1; i = idx - n0; }
            else { a = 2; i = idx - e1; }
            check(i == seen[a], "copy_block_runs K8V4 index mismatch");
            ++seen[a];
        }
        check(seen[0] == 128 && seen[1] == 4 && seen[2] == 72, "copy_block_runs K8V4 counts mismatch");
        // (4) Wave-uniform online softmax (dot <= m_run vs dot > m_run) vs 2-exp formulation
        for (int trial = 0; trial < 50; ++trial) {
            float m_ref = -FLT_MAX, l_ref = 0.0f, acc_ref[8] = {};
            float m_new = -FLT_MAX, l_new = 0.0f, acc_new[8] = {};
            for (int step = 0; step < 64; ++step) {
                const float dot = next_f32();
                float v8[8];
                for (int j = 0; j < 8; ++j) v8[j] = next_f32();
                const float mn = std::fmax(m_ref, dot);
                const float eo = (m_ref == -FLT_MAX) ? 0.0f : std::exp(m_ref - mn);
                const float en = std::exp(dot - mn);
                l_ref = l_ref * eo + en;
                for (int j = 0; j < 8; ++j) acc_ref[j] = std::fma(en, v8[j], acc_ref[j] * eo);
                m_ref = mn;
                if (dot <= m_new) {
                    const float e = std::exp(dot - m_new);
                    l_new += e;
                    for (int j = 0; j < 8; ++j) acc_new[j] = std::fma(e, v8[j], acc_new[j]);
                } else {
                    const float e = (m_new == -FLT_MAX) ? 0.0f : std::exp(m_new - dot);
                    l_new = std::fma(l_new, e, 1.0f);
                    for (int j = 0; j < 8; ++j) acc_new[j] = std::fma(acc_new[j], e, v8[j]);
                    m_new = dot;
                }
            }
            check(std::fabs(m_ref - m_new) == 0.0f, "wave-uniform softmax m mismatch");
            check(std::fabs(l_ref - l_new) <= 1e-6f * std::max(1.0f, l_ref), "wave-uniform softmax l mismatch");
            for (int j = 0; j < 8; ++j)
                check(std::fabs(acc_ref[j] - acc_new[j]) <= 1e-5f * std::max(1.0f, std::fabs(acc_ref[j])),
                      "wave-uniform softmax acc mismatch");
        }
        // (5) Incremental prefill sync range [min(built, first_blk), target) incl. continuation & rollback
        auto prefill_range = [](int built, int p0, int n_kv, int max_blks) {
            int target = std::min(n_kv / 64, max_blks);
            int first_blk = std::min(p0 > 0 ? p0 / 64 : 0, target);
            int start = std::min(built, first_blk);
            return std::pair<int, int>{start, target};
        };
        check(prefill_range(0, 0, 512, 8192) == std::pair<int, int>(0, 8), "prefill chunk 0 range");
        check(prefill_range(8, 512, 1024, 8192) == std::pair<int, int>(8, 16), "prefill chunk 1 range");
        check(prefill_range(1, 100, 150, 8192) == std::pair<int, int>(1, 2), "prefill non-64 continuation");
        check(prefill_range(500, 1000, 1200, 8192) == std::pair<int, int>(15, 18), "prefill rollback rebuild");
        check(prefill_range(500, 1000, 1010, 8192) == std::pair<int, int>(15, 15), "prefill rollback tiny chunk");
        check(prefill_range(0, 512, 1024, 8192) == std::pair<int, int>(0, 16), "prefill after invalidate");
        std::printf("PASS q4_photon_opt4_invariants (DPP scan + flat resolve/copy + wave-uniform softmax + prefill sync + 512K)\n");
    }
    std::printf("ALL PHOTON PARITY TESTS PASSED\n");
    return 0;
}
