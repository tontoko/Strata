#pragma once

namespace strata::kernels {
constexpr int hc_q8_fast_rows(int requested, bool q4_lite_cuda, int lr, int warps) {
    const int rows = requested == 0 ? (q4_lite_cuda ? 2 : 4) : requested;
    return (rows == 1 || rows == 2 || rows == 4) && lr % (warps * rows) == 0 ? rows : 4;
}
}  // namespace strata::kernels
