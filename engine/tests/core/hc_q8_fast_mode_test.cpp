#include "strata/kernels/hc_q8_fast_mode.hpp"

using strata::kernels::hc_q8_fast_rows;
static_assert(hc_q8_fast_rows(0, false, 320, 8) == 4);
static_assert(hc_q8_fast_rows(0, true, 256, 8) == 2);
static_assert(hc_q8_fast_rows(0, false, 256, 8) == 4);
static_assert(hc_q8_fast_rows(1, true, 256, 8) == 1);
static_assert(hc_q8_fast_rows(2, false, 320, 8) == 2);
static_assert(hc_q8_fast_rows(4, true, 256, 8) == 4);
static_assert(hc_q8_fast_rows(3, true, 256, 8) == 4);
static_assert(hc_q8_fast_rows(2, false, 24, 8) == 4);
int main() {}
