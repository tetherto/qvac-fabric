"""Run on macOS 15+ with coremltools and the repository's gguf-py on PYTHONPATH."""

import importlib.util
import math
import platform
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(
    sys.platform == "darwin"
    and int(platform.mac_ver()[0].split(".")[0]) >= 15
    and importlib.util.find_spec("coremltools")
    and importlib.util.find_spec("gguf"),
    "requires macOS 15+, coremltools and gguf",
)
class DFlowPrefixTest(unittest.TestCase):
    def test_split_projection_matches_dense_gelu(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        self.addCleanup(sys.path.pop, 0)
        import export_dflow_prefix as export

        rng = np.random.default_rng(123)
        width, tokens = 16, 8
        hidden = width * export.BRANCHES
        weights = {}
        for name, shape in (
            ("up.weight", (hidden, width)),
            ("down.weight", (width, hidden)),
            ("up.bias", (hidden,)),
            ("down.bias", (width,)),
        ):
            weights[name] = rng.normal(0, 0.15, shape).astype(np.float16).astype(np.float32)
        tensors = {
            f"denoiser.prefix_layers.0.mlp.{name}": SimpleNamespace(
                data=data, shape=data.shape[::-1], tensor_type=export.gguf.GGMLQuantizationType.F32
            )
            for name, data in weights.items()
        }
        x = rng.normal(size=(1, tokens, width)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp, patch.multiple(export, WIDTH=width, HIDDEN=hidden):
            export.export_layer(tensors, 0, tokens, Path(tmp))
            model = export.ct.models.CompiledMLModel(
                str(Path(tmp) / "prefix_layers.0.mlmodelc"), compute_units=export.ct.ComputeUnit.CPU_ONLY
            )
            actual = model.predict({"x": x})["y"]

        h = x @ weights["up.weight"].T + weights["up.bias"]
        h = 0.5 * h * (1 + np.vectorize(math.erf)(h / math.sqrt(2)))
        expected = h @ weights["down.weight"].T + weights["down.bias"]
        np.testing.assert_allclose(actual, expected, atol=0.002, rtol=0.005)
