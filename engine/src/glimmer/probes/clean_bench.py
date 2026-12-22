"""Offline RX/Halo screening only. Never installs, restarts or switches services."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import struct
import subprocess
import tempfile
import time

from check_spill import audit

SHARE = Path.home() / ".local/share"
ROOT = SHARE / "strata-qwen4-opt"
TMP = ROOT / "tmp"
MODELS = SHARE / "muse-glimmer-opt/models/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF"
UNITS = ["muse-glimmer-halo.service", "muse-glimmer-rx.service"]
MIB = 1 << 20


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def memory(card, key):
    return int(Path(f"/sys/class/drm/card{card}/device/mem_info_{key}").read_text())


def idle(rx):
    subprocess.run(["journalctl", "--user", "-n", "10", "--no-pager",
                    "-u", UNITS[0], "-u", UNITS[1]], check=True)
    mem = [(memory(c, "vram_used"), memory(c, "gtt_used")) for c in (1, 2)]
    print("card1/2 VRAM,GTT", mem, flush=True)
    require(memory(1, "vram_total") > 15000*MIB and memory(2, "vram_total") < 4096*MIB,
            "unexpected DRM mapping")
    for unit in UNITS:
        state = subprocess.check_output(["systemctl", "--user", "show", unit,
                                         "-p", "ActiveState", "--value"], text=True).strip()
        require(state == "inactive", f"{unit} {state}: refusing to run")
    require(mem[0][0] < 500*MIB if rx else mem[1][1] < 2048*MIB, "device busy")


def text_result(out):
    gen = json.loads((out / "probe.gen.json").read_text())
    data = (out / "probe.tf.bin").read_bytes()
    require(len(data) == 8 + 64*64*8 + 64*4 and struct.unpack_from("<ii", data) == (64, 64),
            "invalid TF file")
    require(all(math.isfinite(x) for x, in struct.iter_unpack("<f", data[8+64*64*4:])),
            "nonfinite logits")
    require(gen["nan"] is False and gen["gen_ids"] and
            all(math.isfinite(gen[k]) and gen[k] > 0 for k in ("pp_tok_s", "decode_tok_s")),
            "invalid generation")
    gen["tf_sha"] = hashlib.sha256(data).hexdigest()
    return gen


def vision_result(out, wmma, dev):
    log = (out / "stderr").read_text()
    times = re.findall(r"vision_ms=([\d.]+).*?linear=(\d+) attention=(\d+) fallback=(\d+)", log)
    if dev:
        require(len(times) == 2 and all(int(l) and int(a) and int(f) == 0 for _, l, a, f in times),
                "missing vision profile or CPU fallback")
        require(("dispatch=rdna_bf16_wmma" in log) == wmma, "wrong vision dispatch")
    hashes = []
    for p in (out / "cache").rglob("*.ncimg"):
        raw = p.read_bytes()
        n, dim = struct.unpack_from("<ii", raw, 12)
        require(raw[:8] == b"NCIMG\0\0\0" and n > 0 and dim == 6656 and len(raw) == 48+2*n*dim,
                "invalid image cache")
        require(all((x & 0x7f80) != 0x7f80 for x, in struct.iter_unpack("<H", raw[48:])),
                "nonfinite image embedding")
        hashes.append(hashlib.sha256(raw[48:]).hexdigest())
    require(len(hashes) == 2 and hashes[0] == hashes[1], "cold/warm image mismatch")
    require(len(re.findall(r"^IMG_OK [1-9]\d*$", (out / "stdout").read_text(), re.M)) == 2,
            "incomplete vision run")
    return dict(embedding_sha=hashes[0], vision_ms=[float(t[0]) for t in times])


def run(root, gpu, name, parallel, dev, extra, flags):
    rx = gpu == "rx9070"
    out = root / name
    out.mkdir()
    binary = ROOT / (f"build-v0238-glimmer-{gpu}" + ("-dev" if dev else "")) / "strata-glimmer"
    cmd = [binary, "--model", MODELS / "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf",
           "--draft", MODELS / "dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf",
           "--ctx", "131072" if rx else "262144", "--parallel", str(parallel),
           "--kv", "q8_0", "--kv-swa", "q8_0", "--cpu-ffn", "0"]
    if "--host-selector" not in extra:
        cmd += ["--host-selector", "1" if rx else "0"]
    cmd += extra
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("GLIMMER_", "STRATA_", "HIP_VISIBLE_", "CUDA_VISIBLE_", "HSA_OVERRIDE_"))}
    env.update(ROCR_VISIBLE_DEVICES="0" if rx else "1", GLIMMER_PROFILE="1", **flags)
    vision = name.startswith("D")
    if vision:
        cmd += ["--serve", "--mmproj", MODELS / "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf",
                "--vision-mode", "gpu", "--image-cache-dir", out / "cache",
                "--image-cache-mib", "0", "--image-cache-disk-mib", "128"]
        commands = "".join(f"ENC_IMG 0 {root / img}\n" for img in ("cold.png", "warm.png")) + "QUIT\n"
    else:
        cmd += ["--jobs", root / "jobs.jsonl", "--jobs-out", out]
        commands = ""
    (out / "config.json").write_text(json.dumps(dict(cmd=list(map(str, cmd)), flags=flags,
                                                     sha256=hashlib.sha256(binary.read_bytes()).hexdigest())))
    idle(rx)
    cgroup = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[1].lstrip("/")
    limit = (cgroup / "memory.swap.max").read_text().strip()
    require(limit == "0", "use systemd-run --user --scope -p MemorySwapMax=0")
    peak = samples = 0
    start = time.monotonic()
    with (out / "stdout").open("w") as stdout, (out / "stderr").open("w") as stderr:
        with subprocess.Popen(cmd, cwd=out, env=env, text=True, stdin=subprocess.PIPE,
                              stdout=stdout, stderr=stderr) as proc:
            try:
                proc.stdin.write(commands)
                proc.stdin.close()
                while proc.poll() is None:
                    try:
                        status = Path(f"/proc/{proc.pid}/status").read_text()
                    except (ProcessLookupError, FileNotFoundError):
                        continue
                    swap = re.search(r"^VmSwap:\s+(\d+)", status, re.M)
                    if swap:
                        require(int(swap[1]) == 0, "engine swapped")
                        samples += 1
                    peak = max(peak, memory(1, "vram_used") if rx else memory(2, "gtt_used"))
                    require(not rx or memory(1, "vram_total") - peak >= 576*MIB, "VRAM safety margin reached")
                    require(time.monotonic() - start < 1500, "timeout")
                    time.sleep(0.02)
            finally:
                if proc.poll() is None:
                    proc.terminate()  # only our own child
            require(proc.returncode == 0, f"failed: {out}")
    elapsed = time.monotonic() - start
    if vision:
        result = vision_result(out, flags.get("GLIMMER_VISION_WMMA") == "1", dev)
    else:
        result = text_result(out)
        log = (out / "stderr").read_text()
        if dev and parallel > 1:
            chunk = flags.get("GLIMMER_BATCH_PREFILL_CHUNK", "256")
            require(f"paged=1 effective_prefill_chunk={chunk} " in log and
                    f"pos=0 rows={chunk}\n" in log, "unexpected paged chunk")
            require(not flags.get("GLIMMER_PAGED_GPU_EMBED") or "gpu_emb=1" in log, "no gather")
    require(samples > 0, "missing swap samples")
    result.update(memory_swap_max=int(limit), vm_swap_kib=0, samples=samples,
                  wall=elapsed, peak_mib=peak/MIB)
    (out / "metrics.json").write_text(json.dumps(result))
    return result


def cases(rx):
    if rx:
        yield "B", 1, [("default", [], {}), ("gpu_selector", ["--host-selector", "0"], {}),
                      ("reserve832", [], {"GLIMMER_IQ_REPACK_RESERVE_MIB": "832"})]
    else:
        yield "A1", 1, [(str(c), ["--prefill-chunk", str(c)], {}) for c in (256, 512, 1024, 2048)]
        yield "A4", 4, [(str(c), [], {"GLIMMER_BATCH_PREFILL_CHUNK": str(c)})
                         for c in (256, 512, 1024, 2048)] + [("gather", [], {"GLIMMER_PAGED_GPU_EMBED": "1"})]
    yield "C", 1, [(f"k{k}s{s}", ["--draft-k", str(k), "--suffix", str(s)], {})
                   for k, s in ((4, 1), (8, 1), (15, 1), (8, 0))]
    if not rx:
        yield "D", 4, [("tiled", [], {}), ("wmma", [], {"GLIMMER_VISION_WMMA": "1"})]


def screen(group, reference, samples):
    keys = ["embedding_sha"] if group == "D" else ["tf_sha", "gen_ids"]
    require(len(reference) == len(samples) and reference, "incomplete comparison")
    parity = all(row[k] == reference[0][k] for k in keys for row in reference + samples)
    def metric(row):
        if group == "D":
            return row["wall"]
        return 1 / row["pp_tok_s" if group.startswith("A") else "decode_tok_s"]
    if group != "D" and len(reference[0]["gen_ids"]) < 64:
        parity = False
    gain = statistics.median(map(metric, reference)) / statistics.median(map(metric, samples))
    return dict(parity=parity, speedup=gain,
                candidate=parity and len(reference) >= 3 and gain >= 1.05)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", choices=["rx9070", "halo", "both"], default="both")
    parser.add_argument("--tokens", type=int, choices=(4096, 16384), default=4096)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    require(args.repeat >= 1, "bad repeat")
    os.environ["TMPDIR"] = str(TMP)
    gpus = ["rx9070", "halo"] if args.gpu == "both" else [args.gpu]
    for gpu in gpus:
        audit(ROOT / f"build-v0238-glimmer-{gpu}-dev/strata-glimmer",
              "gfx1201" if gpu == "rx9070" else "gfx1151")
        idle(gpu == "rx9070")
    if args.check_only:
        return
    root = Path(tempfile.mkdtemp(prefix="glimmer-", dir=TMP))
    print(root, flush=True)
    rng = random.Random(238)
    job = dict(id="probe", gen=128, tf=64, prompt_ids=rng.sample(range(100, 30000), args.tokens),
               cont_ids=rng.sample(range(100, 30000), 64))
    (root / "jobs.jsonl").write_text(json.dumps(job) + "\n")
    if "halo" in gpus:
        image = (ROOT / "dual_gpu/results/m5_vision/test_vision_card.png").read_bytes()
        (root / "cold.png").write_bytes(image)
        (root / "warm.png").write_bytes(image + b"\0")  # same pixels, distinct file hashes
    report = {}
    for gpu in gpus:
        for group, variants_parallel, variants in cases(gpu == "rx9070"):
            arms = [("baseline", [], {})] + variants
            results = {arm[0]: [] for arm in arms}
            for i in range(args.repeat):
                for tag, extra, flags in (arms if i % 2 == 0 else reversed(arms)):
                    name = f"{group}-{gpu}-{i}-{tag}"
                    results[tag].append(run(root, gpu, name, variants_parallel, tag != "baseline", extra, flags))
            for tag, _, _ in variants:
                report[f"{gpu}-{group}-{tag}"] = screen(group, results["baseline"], results[tag])
            (root / "screen.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not all(row["parity"] for row in report.values()):
        raise SystemExit("parity mismatch: review screen.json; no changes deployed")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
