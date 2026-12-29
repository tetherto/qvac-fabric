#!/usr/bin/env python3

import csv
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import bench_dflow_vulkan as bench
import probe_attention as probe


GPU = "ggml_vulkan: 0 = NVIDIA Test GPU (nvidia) | uma: 0\n[V] Initializing backend: Vulkan0\n"
TIMINGS = """FLASH_ATTN_EXT dst(128,18,7329,1), m(0,0,0,0): 2 x 1200 us
FLASH_ATTN_EXT dst(128,18,7329,1), m(7329,7360,1,1): 1 x 1.5e+03 us
FLASH_ATTN_EXT dst(64,18,7280,1): 1 x 2000 us
FA_V_TRANSPOSE (sub-op): 3 x 100 us
MUL_MAT q4_K m=2304 n=7329 k=2304: 2 x 3000 us
MUL_MAT q4_K m=2304 n=7329 k=2304: 1 x 8000 us
"""
PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + struct.pack(">II", 1120, 1664)


class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.args = SimpleNamespace(assets=root, results=root, device="NVIDIA", repeats=1, warmup=False, profile_full=False,
                                    baseline=root / "baseline", candidate=root / "candidate")
        self.args.baseline.touch()
        self.args.candidate.touch()

    def test_device_and_profile_required(self):
        for log in ("Initializing backend: CPU", GPU.replace("NVIDIA", "llvmpipe"), GPU.replace("Vulkan0", "Vulkan1")):
            with self.assertRaises(ValueError):
                bench.gpu_name(log, "NVIDIA")
        for text in ("", TIMINGS.replace("q4_K", "f16"), TIMINGS.replace("FLASH_ATTN_EXT", "RMS_NORM")):
            with self.assertRaises(ValueError):
                bench.metrics(bench.profile(text))

    def test_select_independent_attention_routes(self):
        root = self.args.results
        flags = []
        with (root / "q4-candidate.csv").open("w") as data:
            for mask, fastest in enumerate("5c"):
                for code in probe.TRIALS:
                    flags.append(f"ATTENTION_TRIAL {mask} {code} flags=0")
                    for run in range(probe.ROUNDS + 1):
                        us = 7 if code == fastest and run > 1 else 9
                        print(f"trial,{mask},{run},{code},{us}", file=data)
        routes = root / "routes.log"
        routes.write_text("\n".join(flags))
        self.assertEqual(probe.choose(root), "5c")
        routes.write_text("\n".join(flags[:-1]))
        with self.assertRaisesRegex(ValueError, "Inactive"):
            probe.choose(root)

    def test_clock_window(self):
        from datetime import datetime
        path = self.args.results / "time.csv"
        path.write_text("".join(f"2026/01/01 00:00:0{i}.000, {sm}\n" for i, sm in enumerate((300, 1800, 1700, 300))))
        start = datetime(2026, 1, 1).timestamp()
        self.assertEqual(probe.clocks(path, [start + 1, start + 2]), 1750)
        with self.assertRaisesRegex(ValueError, "Missing"):
            probe.clocks(path, [start + 4, start + 5])

    def test_weighted_times_with_repeated_groups(self):
        ops = bench.profile(TIMINGS)
        self.assertEqual(ops["MUL_MAT q4_K m=2304 n=7329 k=2304"]["calls"], 3)
        times = bench.metrics(ops)
        self.assertAlmostEqual(times["Denoiser attention including V transpose"], 0.0042)
        self.assertAlmostEqual(times["Q4_K matmul"], 0.014)
        self.assertAlmostEqual(times["All profiled GPU operations"], 0.0202)

    def test_rounding_family_includes_replaced_and_fused_operations(self):
        ops = bench.profile(TIMINGS + "CPY: 3 x 100 us\nROUND_ADD ADD: 1 x 500 us\nGELU_ERF: 1 x 20 us\n")
        self.assertAlmostEqual(bench.metrics(ops)["ADD, MUL, CPY, GELU_ERF and rounded variants"], 0.00082)
        self.assertEqual(bench.metrics(bench.profile(TIMINGS))["ADD, MUL, CPY, GELU_ERF and rounded variants"], 0)

    def test_profile_preserves_removed_and_new_operations(self):
        path = self.args.results / "profile.csv"
        bench.write_profile(path, bench.profile("ADD: 3 x 400 us"), bench.profile("ROUND_ADD ADD: 2 x 500 us"))
        with path.open(newline="") as data:
            old, new = csv.DictReader(data)
        self.assertEqual(old["candidate_calls"], "0")
        self.assertAlmostEqual(float(old["baseline_total_ms"]), 1.2)
        self.assertEqual(new["baseline_mean_ms"], "")
        self.assertAlmostEqual(float(new["candidate_mean_ms"]), 0.5)

    def simulate(self, cmd, *, env, stdout, stderr, check):
        steps = cmd[cmd.index("--steps") + 1]
        self.assertEqual(env["LD_LIBRARY_PATH"].split(os.pathsep)[0], str(cmd[0].parent))
        full_profile = "-50-profile" in Path(cmd[-1]).name
        self.assertEqual("GGML_VK_PERF_LOGGER" in env, steps == "3" or full_profile)
        if full_profile:
            self.assertEqual(env["GGML_VK_PERF_LOGGER_FREQUENCY"], "1")
        self.assertNotIn("GGML_VK_ALLOW_CPU_DEVICES", env)
        stdout.write(GPU + f"DFlow: native denoising ({steps} steps, PDG 2.500)\n")
        if steps == "3" or full_profile:
            stdout.write(TIMINGS)
        extra = self.extra if cmd[0] == self.args.candidate else b""
        Path(cmd[-1]).write_bytes(PNG + extra + b"\0\0\0\0IEND\xaeB\x60\x82")

    @patch.dict(os.environ, {"GGML_VK_PERF_LOGGER": "1", "GGML_VK_ALLOW_CPU_DEVICES": "1"})
    def test_pairing_and_unprofiled_full_render(self):
        self.extra = b""
        with patch("subprocess.run", side_effect=self.simulate):
            device, _ = bench.compare(self.args, bench.PROFILE_STEPS)
            bench.compare(self.args, bench.FULL_STEPS, device)
        report = json.loads((self.args.results / "comparison-50.json").read_text())
        self.assertTrue(report["identical"])
        self.assertNotIn("operations", report["candidate"])
        self.assertIn("PNG bytes match", (self.args.results / "summary.md").read_text())

    @patch.dict(os.environ, {"GGML_VK_FUSE_ROUND_GELU_ERF": "0", "GGML_VK_FUSE_ROUND_BF16": "0",
                             "GGML_VK_DISABLE_FUSION": "1", "GGML_VK_PERF_LOGGER_CONCURRENT": "1"})
    def test_full_profile_and_control(self):
        self.extra = b""
        self.args.profile_full = True
        self.args.repeats = 3
        self.args.warmup = True
        with patch("subprocess.run", side_effect=self.simulate) as calls:
            device, reference = bench.compare(self.args, bench.FULL_STEPS)
            bench.compare(self.args, bench.FULL_STEPS, device, reference, profile_full=True)
        self.assertEqual(calls.call_count, 20)
        for call in calls.call_args_list:
            env = call.kwargs["env"]
            command = call.args[0]
            control = Path(command[-1]).name.startswith(bench.CONTROL)
            self.assertNotIn("GGML_VK_FUSE_ROUND_BF16", env)
            self.assertNotIn("GGML_VK_DISABLE_FUSION", env)
            self.assertNotIn("GGML_VK_PERF_LOGGER_CONCURRENT", env)
            self.assertEqual(env.get("GGML_VK_FUSE_ROUND_GELU_ERF"), "0" if control else None)
            if control:
                self.assertEqual(command[0], self.args.candidate)
        full = json.loads((self.args.results / "comparison-50.json").read_text())
        profile = json.loads((self.args.results / "comparison-50-profile.json").read_text())
        self.assertEqual([p["order"].index(bench.CONTROL) for p in full["pairs"][1:]], [2, 0, 1])
        self.assertNotIn("operations", full[bench.CONTROL])
        self.assertNotIn(bench.CONTROL, profile)
        self.assertIn("operations", profile["baseline"])
        self.assertTrue((self.args.results / "profile-50.csv").is_file())

    def test_profile_must_reproduce_unprofiled_bytes(self):
        self.extra = b""
        with patch("subprocess.run", side_effect=self.simulate), self.assertRaisesRegex(ValueError, "PNG mismatch"):
            bench.compare(self.args, bench.FULL_STEPS, reference=b"different", profile_full=True)

    def test_mismatch_preserves_evidence(self):
        self.extra = b"x"
        with patch("subprocess.run", side_effect=self.simulate), self.assertRaisesRegex(ValueError, "PNG mismatch"):
            bench.compare(self.args, bench.PROFILE_STEPS)
        report = json.loads((self.args.results / "comparison-3.json").read_text())
        self.assertFalse(report["identical"])
        self.assertNotEqual(report["baseline"]["sha256"], report["candidate"]["sha256"])

    def test_warmup_and_alternating_pairs(self):
        self.args.warmup = True
        self.args.repeats = 5
        self.extra = b""
        durations = [900, 999, 10, 8, 9, 12, 20, 90, 6, 13, 11, 7]
        clock = [tick for duration in durations for tick in (0, duration)]
        with patch("subprocess.run", side_effect=self.simulate) as calls, patch("time.monotonic", side_effect=clock):
            bench.compare(self.args, bench.FULL_STEPS)
        order = [call.args[0][0].name for call in calls.call_args_list]
        self.assertEqual(order, ["candidate", "baseline", "baseline", "candidate"] * 3)
        report = json.loads((self.args.results / "comparison-50.json").read_text())
        self.assertEqual(len(report["pairs"]), 6)
        self.assertTrue(report["pairs"][0]["warmup"])
        self.assertEqual(report["baseline"]["wall_seconds"], 12)
        self.assertEqual(report["candidate"]["wall_seconds"], 8)
        self.assertIn("-33.33%", (self.args.results / "summary.md").read_text())

    def test_profile_medians_use_whole_run_totals(self):
        def sample(a, b):
            ops = bench.profile(f"ADD: 1 x {a} us\nMUL: 1 x {b} us")
            return {"operations": ops, "wall_seconds": 1, "seconds": {"total": (a + b) / 1e6}}

        result = bench.summarize([sample(100, 100), sample(400, 50), sample(50, 900)])
        self.assertEqual(result["seconds"]["total"], 450 / 1e6)
        self.assertAlmostEqual(result["operations"]["ADD"]["ms"], 0.1)

    def test_intermittent_operations_count_absent_runs_as_zero(self):
        samples = [{"operations": bench.profile(text)} for text in
                   ("ADD: 3 x 100 us", "ROUND_ADD ADD: 2 x 200 us", "ROUND_ADD ADD: 2 x 300 us")]
        ops = bench.median_operations(samples)
        self.assertEqual(bench.per_call(ops["ADD"]), (0, "", 0))
        self.assertEqual(bench.per_call(ops["ROUND_ADD ADD"]), (2, 0.2, 0.4))

    def test_rejects_drift_between_matching_pairs(self):
        self.args.warmup = True

        def render(args, name, steps, suffix, profile_full):
            return {"device": GPU, "wall_seconds": 1}, suffix.encode()

        with patch.object(bench, "render", side_effect=render), self.assertRaisesRegex(ValueError, "PNG mismatch"):
            bench.compare(self.args, bench.PROFILE_STEPS)
        report = json.loads((self.args.results / "comparison-3.json").read_text())
        self.assertFalse(report["identical"])

    def test_warmup_must_match(self):
        self.args.warmup = True
        self.extra = b"different"
        with patch("subprocess.run", side_effect=self.simulate) as calls, self.assertRaisesRegex(ValueError, "PNG mismatch"):
            bench.compare(self.args, bench.FULL_STEPS)
        self.assertEqual(calls.call_count, 2)

    def test_rejects_stale_or_invalid_output(self):
        image = self.args.results / "baseline-3.png"
        image.write_bytes(b"invalid")
        with self.assertRaises(ValueError):
            bench.png_bytes(image)
        with self.assertRaises(FileExistsError):
            bench.render(self.args, "baseline", bench.PROFILE_STEPS)


if __name__ == "__main__":
    unittest.main()
