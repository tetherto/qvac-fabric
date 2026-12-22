#!/usr/bin/env python3
"""Offline regression tests for the native llama-server streaming benchmark."""

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import long_context_bench as bench


def sse(event):
    return b"data: " + json.dumps(event).encode() + b"\n\n"


def partial(count, *tokens):
    return sse({"stop": False, "tokens_predicted": count, "tokens": tokens})


def final(prompt=1024, predicted=4):
    return {
        "stop": True, "stop_type": "limit", "truncated": False,
        "tokens_evaluated": prompt, "tokens_predicted": predicted,
        "timings": {"cache_n": 0, "prompt_n": prompt, "predicted_n": predicted, "predicted_per_second": 25.5},
    }


class LongContextBenchTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.args = SimpleNamespace(
            output=self.root / "run", url="http://localhost:8080/", curl="curl", timeout=60, tokens=4,
        )
        self.prompt = [97] * 1024
        popen = patch("long_context_bench.subprocess.Popen")
        self.popen = popen.start()
        self.addCleanup(popen.stop)
        self.process = self.popen.return_value.__enter__.return_value
        self.process.wait.return_value = 0

    def test_fresh_request_and_speculative_token_capture(self):
        self.args.tokens = 1024
        tokens = list(range(1024))
        # llama-server sends a separate partial for each accepted draft token.
        stream = b"".join(partial(i, token) for i, token in enumerate(tokens, 1))
        for size in (1024, 128 * 1024):
            with self.subTest(size=size):
                output = self.args.output = self.root / str(size)
                prompt = [3, 1, 4, 1] * (size // 4)
                end = final(size, 1024)
                end["timings"].update(draft_n=300, draft_n_accepted=240)
                raw = stream + sse(end)
                self.process.stdout = io.BytesIO(raw)
                result = bench.measure(self.args, prompt)

                command = self.popen.call_args.args[0]
                self.assertEqual(command[1], "-q")
                self.assertIn("--globoff", command)
                self.assertEqual(command[command.index("--proto") + 1], "=http,https")
                self.assertEqual(command[-2:], ["--url", "http://localhost:8080/completion"])
                self.assertIn("-N", command)
                self.assertEqual(command[command.index("--data-binary") + 1], "@-")
                body = self.process.stdin.write.call_args.args[0]
                self.assertEqual((output / "request.json").read_bytes(), body + b"\n")
                request = json.loads(body)
                self.assertEqual(request.pop("prompt"), prompt)
                self.assertCountEqual(request.pop("response_fields"), end)
                self.assertEqual(request, {
                    "n_predict": 1024, "stream": True, "return_tokens": True,
                    "cache_prompt": False, "ignore_eos": True, "seed": 42, "temperature": 0.0,
                    "samplers": ["temperature"], "backend_sampling": False,
                })
                self.assertEqual((output / "stream.sse").read_bytes(), raw)
                self.assertEqual(json.loads((output / "result.json").read_text()), result)
                self.assertEqual(result["prompt_tokens"], size)
                self.assertEqual(result["emitted"], 1024)
                self.assertEqual(result["generated_tokens"], tokens)
                self.assertTrue(result["token_ids_complete"])
                self.assertEqual(result["timings"], end["timings"])
        self.assertEqual(self.popen.call_count, 2)

    def test_ttft_uses_first_token_and_wall_time_ends_at_final_event(self):
        def stream():
            yield from io.BytesIO(b': keepalive\r\n\r\ndata: {"prompt_progress": {}, "tokens": [-1]}\r\n\r\n')
            yield from io.BytesIO(partial(0))
            marker = self.args.output / "first-token.json"
            self.assertFalse(marker.exists())
            yield from io.BytesIO(b'data:{"stop": false, "tokens": [0],\r\ndata: "tokens_predicted": 1}\r\n\r\n')
            self.assertEqual(json.loads(marker.read_text()), {
                "ttft_seconds": 1.5, "first_token_monotonic_ns": 2_500_000_000,
            })
            yield from io.BytesIO(partial(4, 7, 8, 9) + sse(final()) + b"data: [DONE]\n\n")

        self.process.stdout = stream()
        times_ms = [1000, 1200, 1300, 2500, 2900, 3000, 5000]
        with patch("long_context_bench.time.monotonic_ns", side_effect=[t * 10**6 for t in times_ms]):
            result = bench.measure(self.args, self.prompt)
        self.assertEqual(result["generated_tokens"], [0, 7, 8, 9])
        self.assertEqual(result["ttft_seconds"], 1.5)
        self.assertEqual(result["request_wall_seconds"], 2.0)
        self.assertEqual(result["decode_tok_s"], 25.5)
        self.assertEqual(result["emitted_request_tok_s"], 2.0)

    def test_missing_ids_keep_their_positions(self):
        self.process.stdout = io.BytesIO(partial(1, 10) + partial(3, 30) + sse(final()))
        result = bench.measure(self.args, self.prompt)
        self.assertEqual(result["generated_tokens"], [10, None, 30, None])
        self.assertFalse(result["token_ids_complete"])
        self.assertEqual(result["emitted"], 4)

    def test_invalid_stream_never_produces_result(self):
        first = partial(1, 42)
        end = sse(final())
        cases = {
            "no first token": end,
            "missing final": first + b"data: [DONE]\n\n",
            "incomplete final": first + end.rstrip(),
            "incomplete trailing event": first + end + b'data: {"stop":false}',
            "early end marker": first + b"data: [DONE]\n\n" + end,
            "duplicate end marker": first + end + b"data: [DONE]\n\ndata: [DONE]\n\n",
            "invalid JSON": first + b"data: {\n\n" + end,
            "not an object": sse([]) + end,
            "server error": first + sse({"error": {"message": "aborted"}}) + end,
            "duplicate final": first + end + end,
            "bad ID": first + partial(2, True) + end,
            "bad token list": first + sse({"stop": False, "tokens": False, "tokens_predicted": 2}) + end,
            "missing token list": first + sse({"stop": False, "tokens_predicted": 2}) + end,
            "missing partial token count": first + sse({"stop": False, "tokens": [7]}) + end,
            "missing stop flag": first + sse({"tokens": [7], "tokens_predicted": 2}) + end,
            "empty partial with increased count": first + partial(2) + end,
            "overlapping IDs": first + partial(2, 7, 8) + end,
            "excess count": first + partial(5, 7) + end,
        }
        for name, raw in cases.items():
            with self.subTest(name=name):
                self.args.output = self.root / name
                self.process.stdout = io.BytesIO(raw)
                with self.assertRaises(ValueError):
                    bench.measure(self.args, self.prompt)
                self.assertFalse((self.args.output / "result.json").exists())

    def test_failed_transfer_preserves_evidence_and_cannot_be_overwritten(self):
        raw = partial(4, 5, 6, 7, 8) + sse(final())
        self.process.stdout = io.BytesIO(raw)
        self.process.wait.return_value = self.process.returncode = 28
        with self.assertRaisesRegex(ValueError, "curl exited with code 28"):
            bench.measure(self.args, self.prompt)
        with self.assertRaises(FileExistsError):
            bench.measure(self.args, [9])
        self.popen.assert_called_once()
        self.assertEqual((self.args.output / "stream.sse").read_bytes(), raw)
        self.assertFalse((self.args.output / "result.json").exists())

    def test_rejects_incomplete_or_cached_final_event(self):
        for key, bad_values in {
            "truncated": [True, None], "stop_type": ["eos", "word"],
            "tokens_evaluated": [1023, 1024.0], "tokens_predicted": [3, 4.0],
            "prompt_n": [1023, 1024.0], "predicted_n": [3, 4.0], "cache_n": [1, False, None],
            "predicted_per_second": [0, -1, float("nan"), float("inf"), True],
        }.items():
            for value in bad_values:
                with self.subTest(key=key, value=value):
                    event = final()
                    fields = event if key in event else event["timings"]
                    if value is None:
                        del fields[key]
                    else:
                        fields[key] = value
                    with self.assertRaises(ValueError):
                        bench.validate_final(event, 1024, 4)

    def test_invalid_prompt_ids(self):
        path = self.root / "prompt.json"
        for data in ([], {}, [False], [-1], [2**31], [2.0], [1, "2"]):
            with self.subTest(data=data):
                path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    bench.load_prompt(path)


if __name__ == "__main__":
    unittest.main()
