#!/usr/bin/env python3

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import prepare_dflow_vulkan as dflow


class PrepareDFlowTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.assets = Path(tmp.name)

    def test_prepare_shared_inputs(self):
        def run(command, *, check, env=None):
            self.assertTrue(check)
            if command[0] == "curl":
                self.assertEqual(command[command.index("--proto-redir") + 1], "=https")
                Path(command[command.index("--output") + 1]).write_bytes(command[-1].encode())
                return
            self.assertEqual(command[:-1], ["sd-cli", "--backend", "cpu", "-M", "convert", "-m",
                                            self.assets / "dflow_2b/model.safetensors",
                                            "--tensor-type-rules", dflow.RULES, "-o"])
            self.assertEqual(env["GGML_DISABLE_VULKAN"], "1")
            Path(command[-1]).write_bytes(b"GGUF")

        checksums = {}
        for name in dflow.SHA256:
            repo, file = name.split("/", 1)
            url = f"https://huggingface.co/data-archetype/{repo}/resolve/{dflow.REVISIONS[repo]}/{file}"
            checksums[name] = hashlib.sha256(url.encode()).hexdigest()
        with patch.object(dflow, "SHA256", checksums), patch("subprocess.run", side_effect=run) as calls:
            dflow.prepare(self.assets, "sd-cli")
        self.assertEqual(calls.call_count, 5)
        self.assertEqual((self.assets / "dflow-2b-v0.7-Q4_K.gguf").read_bytes(), b"GGUF")
        prompt = (self.assets / "prompt.txt").read_bytes()
        self.assertIn(b"perfume", prompt)
        self.assertFalse(prompt.endswith(b"\n"))

    def test_rejects_bad_download_before_installing_or_converting(self):
        def corrupt(command, *, check):
            Path(command[command.index("--output") + 1]).write_bytes(b"corrupt")

        with patch("subprocess.run", side_effect=corrupt) as calls, self.assertRaisesRegex(SystemExit, "SHA256 mismatch"):
            dflow.prepare(self.assets, "sd-cli")
        calls.assert_called_once()
        self.assertFalse((self.assets / dflow.MODEL).exists())

    def test_rechecks_cached_model_before_conversion(self):
        model = self.assets / dflow.MODEL
        model.parent.mkdir()
        model.write_bytes(b"wrong revision")
        with patch("subprocess.run") as calls, self.assertRaisesRegex(SystemExit, "SHA256 mismatch"):
            dflow.prepare(self.assets, "sd-cli")
        calls.assert_not_called()


if __name__ == "__main__":
    unittest.main()
