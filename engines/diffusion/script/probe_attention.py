import csv
import hashlib
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from statistics import mean, median

import bench_dflow_vulkan as bench


TRIALS = "0123456789abcdef"
ROUNDS = 7
PAIRS = 5
DEVICE = "RTX 4000 SFF Ada"
FIELDS = "timestamp,clocks.current.sm,clocks.current.memory,power.draw,power.limit,temperature.gpu,utilization.gpu"
SAMPLE_MS = 25
TIME_FORMAT = "%Y/%m/%d %H:%M:%S.%f"


def choose(results):
    data = {}
    with (results / "q4-candidate.csv").open() as source:
        for row in csv.reader(source):
            if row[0] == "trial":
                _, mask, run, mode, us = row
                data[mask, mode, int(run)] = float(us)
    flags = (results / "routes.log").read_text()
    plan = ""
    with (results / "attention.csv").open("w") as out:
        writer = csv.writer(out)
        writer.writerow(["mask", "code", "median_us", "paired_pct", "wins", *range(1, ROUNDS + 1)])
        for mask in "01":
            rank = {}
            for code in TRIALS:
                if f"ATTENTION_TRIAL {mask} {code} " not in flags:
                    raise ValueError(f"Inactive attention route {mask}/{code}")
                samples = [data[mask, code, r] for r in range(1, ROUNDS + 1)]
                ratios = [t / data[mask, "0", r] for r, t in enumerate(samples, 1)]
                rank[code] = median(ratios)
                writer.writerow([mask, code, median(samples), round(100 * (rank[code] - 1), 3),
                                 sum(x < 1 for x in ratios), *samples])
            plan += min(rank, key=rank.get)
    print(f"Selected dense and masked attention {plan}", flush=True)
    (results / "attention-plan.txt").write_text(plan + "\n")
    return plan


def monitor(stream):
    for query in (FIELDS + ",clocks_event_reasons.sw_power_cap", FIELDS):
        cmd = ["nvidia-smi", "-i", "0", "--query-gpu=" + query, "--format=csv,noheader,nounits"]
        if subprocess.run(cmd, stdout=subprocess.DEVNULL).returncode == 0:
            return subprocess.Popen([*cmd, "-lms", str(SAMPLE_MS)], stdout=stream)
    raise RuntimeError("NVIDIA clock query failed")


def run_profile(cmd, env, log):
    graphs = []
    with log.open("x") as output, subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE,
                                                   stderr=subprocess.STDOUT, text=True) as proc:
        for line in proc.stdout:
            if line.startswith(bench.ATTENTION):
                graphs.append(time.time())
            output.write(line)
        if proc.wait() or len(graphs) != 2 * bench.PROFILE_STEPS:
            raise RuntimeError(f"Unexpected DFlow profile in {log}")
    return graphs


def clocks(path, times):
    with path.open() as stream:
        samples = [row for row in csv.reader(stream, skipinitialspace=True)
                   if times[0] <= datetime.strptime(row[0], TIME_FORMAT).timestamp() <= times[-1]]
    if not samples:
        raise ValueError(f"Missing denoiser clock samples in {path}")
    return mean(float(row[1]) for row in samples)


def render(root, name, plan, inline):
    cli = root / "candidate/bin/sd-cli"
    stem = root / "results" / name
    image = stem.with_suffix(".png")
    log = stem.with_suffix(".log")
    power = stem.with_suffix(".csv")
    env = bench.environment(cli, True, True, False)
    env["DFLOW_FA_TRIAL"] = plan
    env.pop("DFLOW_INLINE_Q4", None)
    if inline:
        env["DFLOW_INLINE_Q4"] = "1"
    with power.open("x") as stream:
        sampler = monitor(stream)
        try:
            times = run_profile(bench.command(cli, root / "assets", bench.PROFILE_STEPS, image), env, log)
        finally:
            sampler.terminate()
            sampler.wait()
    text = log.read_text()
    bench.gpu_name(text, DEVICE)
    routes = [f"ATTENTION_TRIAL {m} {code} " for m, code in enumerate(plan)]
    routes.append(f"Q4_PREDECODE {int(not inline)}")
    if any(route not in text for route in routes):
        raise ValueError(f"Unexpected routes in {name}")
    ops = bench.profile(text)
    metrics = bench.metrics(ops)
    sm = clocks(power, times)
    fa = metrics["Denoiser attention including V transpose"]
    q4 = metrics["Q4_K matmul"]
    print(f"{name} {plan} {fa:.5f} s attention, {q4:.5f} s Q4_K, {sm:.1f} MHz", flush=True)
    png = bench.png_bytes(image)
    return png, [name, plan, fa, q4, sm, hashlib.sha256(png).hexdigest(), *times]


def compare(root):
    results = root / "results"
    plan = choose(results)
    modes = [("inline", "00", True), ("packed", "00", False), ("tuned", plan, False)]
    reference = None
    with (results / "controls.csv").open("w") as out:
        writer = csv.writer(out)
        writer.writerow(["name", "plan", "attention_s", "q4_s", "sm_mhz", "sha256", *range(2 * bench.PROFILE_STEPS)])
        for index in range(PAIRS + 1):
            order = modes if index % 2 else modes[::-1]
            slot = index // 2
            for name, trial, inline in order[slot:] + order[:slot]:
                png, row = render(root, f"control-{name}-{index}", trial, inline)
                if reference is None:
                    reference = png
                if png != reference:
                    raise ValueError(f"PNG mismatch in {name}")
                writer.writerow(row)
                out.flush()


if __name__ == "__main__":
    compare(Path(sys.argv[1]).resolve())
