# Offline HIP screening

This runner assumes the local two-device layout in clean_bench.py. It expects
RX on ROCR 0 / card1 and Halo on ROCR 1 / card2. Verify enumeration first.
The two service units must already be inactive. The runner does not manage
services or install candidates. Keep the machine otherwise idle. Memory
sampling at 20 ms cannot guarantee detection of sub-sample peaks.

From engine/src/glimmer with TMPDIR on disk, run
`python3 -B probes/clean_bench.py --check-only`, then
`systemd-run --user --scope -p MemorySwapMax=0 python3 -B probes/clean_bench.py`. Repeat with `--tokens 16384` for long prefill.
Both arms use the same v0239 binary with different settings. Logs, hashes, jobs, TF files
and screen.json stay in a new directory under TMPDIR. An error aborts the run.
A parity mismatch returns nonzero after the matrix.

* A checks solo prefill and paged solo at four configured slots. This does
  not measure four concurrent requests. GLIMMER_BATCH_PREFILL_CHUNK accepts
  256 (default), 512, 1024 or 2048 at 2–15 slots. With another active slot
  admission is limited to 256. GLIMMER_PAGED_GPU_EMBED=1 opts into gather.
* B compares RX selector placement and IQ repack headroom.
  GLIMMER_IQ_REPACK_RESERVE_MIB applies only to discrete GPUs (minimum 512).
* C varies draft width and suffix policy on both devices.
* D compares Halo GPU vision with two distinct PNG hashes for identical pixels.
  This is a C1 repeatability check with automatic upstream memory management.
  The old WMMA and cache-limit options no longer apply.
  GLIMMER_PROFILE enables host elapsed times including transfers and waits.

The screening rule requires three repeats, exact TF top-64 and LSE bytes
across 64 positions, identical greedy IDs (at least 64), or equal BF16 image
cache payloads for D. A candidate needs a 1.05x median speedup in A prefill,
B/C decode, or D whole process including startup. Treat this as a shortlist.
Validate on real prompts, image tasks, concurrent traffic and long-context
peak memory before changing production. Synthetic IDs are not a quality test.

CPU checks from the same directory with DEV set to the RX dev build directory:

```sh
python3 -B -m pytest -p no:cacheprovider -q probes/test_screen.py
g++ -std=c++20 -pthread -O2 -ffunction-sections -fdata-sections -Wl,--gc-sections -I../../third_party/stb -I../../include probes/vision_rne.cpp -o "$DEV/test-vision-rne"
"$DEV/test-vision-rne"
python3 -B probes/check_spill.py "$DEV/strata-glimmer" gfx1201
```

## HIP prefill panels

GLIMMER_TILE_DEQ_POOL_MIB overrides the planned total with an even integer
from 32 through 256. Two equal panels share this pool. At K=6656, the
32/96/160 MiB settings fit 1216/3776/6272 rows per panel after rounding
down to 64 rows. A larger pool can reduce the number of launches but
also leave fewer tiles available for overlap.

GLIMMER_DEQ_OVERLAP=1 enables a separate nonblocking stream for BF16
weight unpack on multi-tile WMMA projections with T > 16 outside graph
capture. The default is serial. No extra tensor buffer is allocated.
Runtime stream/event overhead and throughput need measurement on device.

For isolated Halo C1 tests, keep chunk 4096 and compare each pool with
overlap off and on, using the same fixed prompt and continuation. Check
the startup tile_mib field. The clean_bench.py runner strips GLIMMER_*
from the inherited environment, so pass these options through run()'s
flags argument when using it. Its TF check covers top-64 plus LSE only.

CPU-only boundary test from engine/src/glimmer:

```sh
g++ -std=c++20 -fsanitize=undefined -fno-sanitize-recover=all probes/test_panels.cpp -o "$DEV/test-panels"
"$DEV/test-panels"
```
