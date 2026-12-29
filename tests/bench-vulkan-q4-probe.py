"""Report warmed Vulkan timings after exact Q4_K output comparisons."""

import csv
import re
import sys
from pathlib import Path
from statistics import median

ROUTES = ("standard", "direct", "scalar", "packed")
ROUNDS = 7
SAMPLES = 9
MIN_GAIN = 0.02
MIN_WINS = 5
TIMING = re.compile(r"MUL_MAT q4_K (decode|m=.*?): 1 x ([\d.eE+-]+) us")


def parse(text):
    if "NV_coopmat2" not in text or "NVIDIA" not in text:
        raise ValueError("Expected NVIDIA cooperative matrix 2")
    records = {}
    for chunk in text.split("SHAPE ")[1:]:
        shape = tuple(map(int, chunk.splitlines()[0].split()))
        trials = records.setdefault(shape, {})
        for block in chunk.split("MODE ")[1:]:
            code, mode, m, n, panel = block.splitlines()[0].split()
            trial = trials.setdefault(code, dict(route=ROUTES[int(mode)], tile=m + "x" + n, panel_mib=panel,
                                                 total=[], decode=[], remaining=[]))
            add_sample(trial, code, block)
    if len(records) != 4 or any(len(trials) != 18 for trials in records.values()):
        raise ValueError("Incomplete shape or variant coverage")
    return records


def add_sample(trial, code, block):
    index = int(re.search(rf"START {code} (-?\d+)", block)[1])
    if f"MATCH {code} {index}\n" not in block:
        raise ValueError("Missing byte comparison")
    if index < 0:
        return
    timings = TIMING.findall(block)
    decode = [float(us) for name, us in timings if name == "decode"]
    remaining = [float(us) for name, us in timings if name != "decode"]
    if trial["route"] in ("standard", "direct"):
        if decode:
            raise ValueError("Unexpected decode dispatch")
        decode = [0] * len(remaining)
    if len(decode) != SAMPLES + 1 or len(remaining) != len(decode) or index != len(trial["total"]):
        raise ValueError(f"Missing GPU timings for {code} in round {index}")
    trial["decode"].append(median(decode[1:]))
    trial["remaining"].append(median(remaining[1:]))
    trial["total"].append(median(a + b for a, b in zip(decode[1:], remaining[1:])))


def summarize(shape, code, trial, baseline):
    elapsed = trial["total"]
    if len(elapsed) != ROUNDS or min(baseline) <= 0 or min(elapsed) <= 0:
        raise ValueError("Invalid trial")
    ratios = [a / b for a, b in zip(elapsed, baseline)]
    return dict(m=shape[0], k=shape[1], code=code, route=trial["route"], tile=trial["tile"],
                panel_mib=trial["panel_mib"], decode_us=median(trial["decode"]),
                remaining_us=median(trial["remaining"]), total_us=median(elapsed),
                paired_change_pct=round(100 * (median(ratios) - 1), 3),
                wins=sum(r < 1 for r in ratios), **{f"round_{i+1}": v for i, v in enumerate(elapsed)})


def winner(rows):
    eligible = [r for r in rows if r["wins"] >= MIN_WINS and r["paired_change_pct"] <= -100 * MIN_GAIN]
    return min(eligible, key=lambda x: x["paired_change_pct"])["code"] if eligible else "b"


def report(folder):
    records = parse((folder / "q4-probe.log").read_text())
    plan = ""
    result = []
    for shape, trials in records.items():
        rows = [summarize(shape, code, trial, trials["b"]["total"]) for code, trial in trials.items()]
        plan += winner(rows)
        result.extend(rows)
    with (folder / "q4-probe.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=result[0].keys())
        writer.writeheader()
        writer.writerows(result)
    (folder / "q4-plan.txt").write_text(plan + "\n")
    print("Selected", plan)
    print((folder / "q4-probe.csv").read_text())


def validate_routes(folder):
    plan = (folder / "q4-plan.txt").read_text().strip()
    logs = list(folder.glob("candidate-*.log"))
    if len(plan) != 4 or not logs:
        raise ValueError("Missing selected plan or renders")
    for path in logs:
        log = path.read_text(errors="replace")
        for i, code in enumerate(plan):
            if f"Q4_ROUTE {i} {code}\n" not in log:
                raise ValueError(f"{path} did not run route {code} at projection {i}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        import unittest

        class Check(unittest.TestCase):
            def test_requires_consistent_win(self):
                rows = [{"code": "i", "wins": 4, "paired_change_pct": -9},
                        {"code": "m", "wins": 7, "paired_change_pct": -1}]
                self.assertEqual(winner(rows), "b")
                rows.append({"code": "p", "wins": 6, "paired_change_pct": -5})
                self.assertEqual(winner(rows), "p")

            def test_requires_decode_and_match(self):
                trial = dict(route="packed", total=[], decode=[], remaining=[])
                mm = "MUL_MAT q4_K m=2304 n=7329 k=9216: 1 x 9000 us\n"
                decode = "MUL_MAT q4_K decode: 1 x 100 us\n"
                header, footer = "START p 0\n", "MATCH p 0\n"
                with self.assertRaises(ValueError):
                    add_sample(trial, "p", header + mm * (SAMPLES + 1) + footer)
                sample = header + (decode + mm) * (SAMPLES + 1)
                with self.assertRaises(ValueError):
                    add_sample(trial, "p", sample)
                add_sample(trial, "p", sample + footer)
                self.assertEqual(trial["total"], [9100])

        unittest.main(argv=[sys.argv[0]])
    elif sys.argv[1] == "--validate":
        validate_routes(Path(sys.argv[2]))
    else:
        report(Path(sys.argv[1]))
