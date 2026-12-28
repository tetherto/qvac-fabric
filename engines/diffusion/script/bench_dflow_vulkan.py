#!/usr/bin/env python3
"""Compare two DFlow Vulkan builds on the same GPU and require identical PNGs."""

import argparse
import csv
import hashlib
import json
import os
import re
import struct
import subprocess
import time
from pathlib import Path
from statistics import median

from prepare_dflow_vulkan import GGUF


WIDTH, HEIGHT = 1120, 1664
PROFILE_STEPS = 3
FULL_STEPS = 50
PROFILE_ENV = {"GGML_VK_PERF_LOGGER": "1", "GGML_VK_PERF_LOGGER_FREQUENCY": "1000"}
TIMING = re.compile(r"^(.+?): (\d+) x ([\d.eE+-]+) us", re.MULTILINE)
ATTENTION = "FLASH_ATTN_EXT dst(128,18,7329,1)"
MATMUL = "MUL_MAT q4_K "
TRANSPOSE = "FA_V_TRANSPOSE (sub-op)"
VARIANTS = ("baseline", "candidate")


def gpu_name(log, expected):
    backend = re.search(r"Initializing backend: Vulkan(\d+)\b", log)
    if not backend:
        raise ValueError("DFlow did not initialize Vulkan")
    device = re.search(rf"ggml_vulkan: {backend[1]} = (.+?) \([^)]+\) \|", log)
    if not device or not expected.strip() or expected.lower() not in device[1].lower():
        raise ValueError(f"Expected Vulkan device matching {expected!r}")
    return f"Vulkan{backend[1]} {device[1]}"


def profile(log):
    ops = {}
    for name, calls, mean_us in TIMING.findall(log):
        row = ops.setdefault(name, {"calls": 0, "ms": 0.0})
        row["calls"] += int(calls)
        row["ms"] += int(calls) * float(mean_us) / 1000
    return ops


def metrics(ops):
    attention = sum(row["ms"] for key, row in ops.items() if ATTENTION in key)
    matmul = sum(row["ms"] for key, row in ops.items() if MATMUL in key)
    if attention <= 0 or matmul <= 0:
        raise ValueError("Missing DFlow denoiser attention or Q4_K matmul timings")
    transpose = ops.get(TRANSPOSE, {}).get("ms", 0)
    return {
        "Denoiser attention including V transpose": (attention + transpose) / 1000,
        "Q4_K matmul": matmul / 1000,
        "All profiled GPU operations": sum(row["ms"] for row in ops.values()) / 1000,
    }


def per_call(row):
    if not row or not row["calls"]:
        return 0, "", 0
    return row["calls"], round(row["ms"] / row["calls"], 6), round(row["ms"], 6)


def write_profile(path, baseline, candidate):
    with path.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["operation", "baseline_calls", "baseline_mean_ms", "baseline_total_ms",
                         "candidate_calls", "candidate_mean_ms", "candidate_total_ms"])
        for key in sorted(baseline.keys() | candidate.keys()):
            writer.writerow([key, *per_call(baseline.get(key)), *per_call(candidate.get(key))])


def png_bytes(path):
    data = path.read_bytes()
    header = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + struct.pack(">II", WIDTH, HEIGHT)
    if not data.startswith(header) or not data.endswith(b"\0\0\0\0IEND\xaeB\x60\x82"):
        raise ValueError(f"Invalid PNG or unexpected resolution in {path}")
    return data


def environment(cli, profiling):
    env = os.environ.copy()
    for key in (*PROFILE_ENV, "GGML_VK_PERF_LOGGER_CONCURRENT", "GGML_VK_ALLOW_CPU_DEVICES"):
        env.pop(key, None)
    if profiling:
        env.update(PROFILE_ENV)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(cli.parent), env.get("LD_LIBRARY_PATH"))))
    return env


def command(cli, assets, steps, image):
    return [
        cli, "--diffusion-model", assets / GGUF,
        "--llm", assets / "dflow_2b/text_encoder/model.safetensors",
        "--tokenizer", assets / "dflow_2b/text_encoder/tokenizer.json",
        "--vae", assets / "dinac3_96/model.safetensors", "--prompt-file", assets / "prompt.txt",
        "--backend", "vulkan", "--rng", "cpu", "--sampling-method", "euler_a", "--cfg-scale", "2.5",
        "--seed", "7002", "--width", str(WIDTH), "--height", str(HEIGHT), "--steps", str(steps),
        "--log-level", "verbose", "--output", image,
    ]


def render(args, name, steps, suffix=""):
    cli = getattr(args, name).resolve(strict=True)
    prefix = args.results / f"{name}-{steps}{suffix}"
    image = prefix.with_suffix(".png")
    log = prefix.with_suffix(".log")
    if image.exists():
        raise FileExistsError(image)
    profiling = steps == PROFILE_STEPS
    print(f"Running {prefix.name}", flush=True)
    with log.open("x") as output:
        start = time.monotonic()
        subprocess.run(command(cli, args.assets, steps, image), env=environment(cli, profiling),
                       stdout=output, stderr=subprocess.STDOUT, check=True)
        elapsed = time.monotonic() - start
    text = log.read_text(errors="replace")
    if f"DFlow: native denoising ({steps} steps," not in text:
        raise ValueError(f"Unexpected DFlow workload in {log}")
    png = png_bytes(image)
    result = {"device": gpu_name(text, args.device), "sha256": hashlib.sha256(png).hexdigest(),
              "wall_seconds": elapsed}
    if profiling:
        result["operations"] = profile(text)
        result["seconds"] = metrics(result["operations"])
    else:
        result["seconds"] = {"End-to-end render including PNG write": elapsed}
    return result, png


def run_pair(args, steps, index, reference, device):
    order = VARIANTS if index % 2 == 0 else VARIANTS[::-1]
    suffix = "-warmup" if index < 0 else f"-{index + 1}" if args.repeats > 1 else ""
    pair = {"order": order, "warmup": index < 0, "identical": True}
    for name in order:
        result, png = render(args, name, steps, suffix)
        if device is None:
            device = result["device"]
        if device != result["device"]:
            raise ValueError("Different Vulkan devices reported between runs")
        if reference is None:
            reference = png
        pair[name] = result
        pair["identical"] &= png == reference
    print(f"{steps} steps{suffix} in {' then '.join(order)} order, "
          f"baseline {pair['baseline']['wall_seconds']:.4f} s, candidate {pair['candidate']['wall_seconds']:.4f} s",
          flush=True)
    return pair, reference, device


def median_operations(samples):
    keys = set().union(*(s["operations"] for s in samples))
    return {
        key: {field: median(s["operations"].get(key, {}).get(field, 0) for s in samples)
              for field in ("calls", "ms")}
        for key in keys
    }


def summarize(samples):
    first = samples[0]
    result = dict(first)
    result["wall_seconds"] = median(s["wall_seconds"] for s in samples)
    result["seconds"] = {key: median(s["seconds"][key] for s in samples) for key in first["seconds"]}
    if "operations" in first:
        result["operations"] = median_operations(samples)
    return result


def comparison(steps, base, candidate, pairs):
    lines = [f"### DFlow Q4_K at {WIDTH}×{HEIGHT}, {steps} steps on {base['device']}", "",
             f"{len(pairs)} measured pairs. Warmups excluded.", "",
             "| Median time (s) | Baseline | Candidate | Change |", "| --- | ---: | ---: | ---: |"]
    for key, before in base["seconds"].items():
        after = candidate["seconds"][key]
        lines.append(f"| {key} | {before:.4f} | {after:.4f} | {(after / before - 1):+.2%} |")
    if steps == FULL_STEPS:
        lines.extend(["", "| Pair | First | Baseline (s) | Candidate (s) | Change |",
                      "| ---: | --- | ---: | ---: | ---: |"])
        for i, pair in enumerate(pairs, 1):
            before = pair["baseline"]["wall_seconds"]
            after = pair["candidate"]["wall_seconds"]
            lines.append(f"| {i} | {pair['order'][0]} | {before:.4f} | {after:.4f} | {(after / before - 1):+.2%} |")
    lines.extend(["", "PNG bytes match.", "",
                  f"Baseline SHA-256 `{base['sha256']}`", "",
                  f"Candidate SHA-256 `{candidate['sha256']}`", ""])
    return "\n".join(lines)


def publish(args, steps, report, summary):
    (args.results / f"comparison-{steps}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(summary, flush=True)
    with (args.results / "summary.md").open("a") as out:
        print(summary, file=out)


def compare(args, steps, device=None):
    reference = None
    pairs = []
    for index in range(-int(args.warmup), args.repeats):
        pair, reference, device = run_pair(args, steps, index, reference, device)
        pairs.append(pair)
        if not pair["identical"]:
            publish(args, steps, {"steps": steps, "pairs": pairs, **pair}, f"**PNG bytes differ at {steps} steps.**")
            raise ValueError(f"PNG mismatch at {steps} steps")
    measured = [p for p in pairs if not p["warmup"]]
    base = summarize([p["baseline"] for p in measured])
    candidate = summarize([p["candidate"] for p in measured])
    if steps == PROFILE_STEPS:
        write_profile(args.results / "profile.csv", base["operations"], candidate["operations"])
    report = {"steps": steps, "baseline": base, "candidate": candidate, "pairs": pairs, "identical": True}
    publish(args, steps, report, comparison(steps, base, candidate, measured))
    return device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--device", required=True, help="Expected Vulkan device name substring")
    parser.add_argument("--full", action="store_true", help="Also compare unprofiled 50-step renders")
    parser.add_argument("--warmup", action="store_true", help="Discard one pair per workload after checking its PNGs")
    parser.add_argument("--repeats", type=int, default=1, help="Number of measured pairs with alternating order")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    args.results.mkdir(parents=True, exist_ok=True)
    device = compare(args, PROFILE_STEPS)
    if args.full:
        compare(args, FULL_STEPS, device)


if __name__ == "__main__":
    main()
