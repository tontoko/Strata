// Standalone CPU test. Link with section GC to drop unused GPU entry points.
#define STRATA_VISION_CUDA 1
#include "../glimmer_vision.cpp"

int main() {
    using namespace strata::glimmer;
    constexpr int K = 96;
    for (int N : {1, 255, 256, 259, 1025}) {
        const size_t stride = (K / 32) * 34;
        std::vector<uint8_t> data(N * stride);
        for (size_t i = 0; i < data.size(); ++i)
            data[i] = static_cast<uint8_t>(i * 73 + i / 17);
        RawTensor w{data.data(), 8, K, N, stride};
        std::vector<uint16_t> ref(N * K), out(N * K);
        std::vector<float> row(K);
        for (int i = 0; i < N; ++i) {
            if (!dequant_row(8, data.data() + i * stride, row.data(), K)) return 1;
            for (int j = 0; j < K; ++j)
                ref[i * K + j] = f32_to_bf16_rne_host(row[j]);
        }
        for (int threads : {1, 2, 7, 8, 32}) {
            std::fill(out.begin(), out.end(), 0xdead);
            if (!prepare_bf16(w, out.data(), threads) || ref != out) return 2;
        }
    }
    std::puts("25 Q8_0 -> BF16 bitwise comparisons passed");
}
