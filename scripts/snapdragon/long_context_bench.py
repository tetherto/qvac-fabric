#!/usr/bin/env python3
"""Measure a single fresh llama-server /completion request with fixed token IDs.

Start the server with enough context for the prompt and output and disable context
shifting. TTFT is measured on receipt of the first streamed token ID.
"""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time


FINAL_FIELDS = (
    "stop", "stop_type", "truncated", "tokens_predicted", "tokens_evaluated", "timings",
)


def is_token_id(value):
    return type(value) is int and 0 <= value <= 2**31 - 1


def load_prompt(path):
    tokens = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(tokens, list) or not tokens or not all(map(is_token_id, tokens)):
        raise ValueError(f"{path} must contain a nonempty JSON list of token IDs")
    return tokens


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def sse_events(stream, capture):
    data = []
    for line in stream:
        capture.write(line)
        line = line.rstrip(b"\r\n")
        if not line and data:
            yield b"\n".join(data), time.monotonic_ns()
            data.clear()
        elif line.startswith(b"data:"):
            value = line[5:]
            data.append(value[1:] if value.startswith(b" ") else value)
    if data:
        raise ValueError("Completion stream ended inside an event")


def read_completion(stream, capture, output, started_ns, requested):
    tokens = []
    first_ns = None
    final = None
    finished_ns = None
    done = False
    for data, received_ns in sse_events(stream, capture):
        if data == b"[DONE]":
            if final is None or done:
                raise ValueError("Unexpected end marker in the completion stream")
            done = True
            continue
        event = json.loads(data)
        if not isinstance(event, dict):
            raise ValueError("Expected a JSON object in the completion stream")
        if "error" in event:
            raise ValueError(f"Server rejected completion: {event['error']}")
        if final is not None:
            raise ValueError("Received a completion event after the final event")
        if event.get("stop") is True:
            final = event
            finished_ns = received_ns
            continue
        if "prompt_progress" in event:
            continue
        if event.get("stop") is not False:
            raise ValueError("Missing stop flag in the completion stream")
        new_tokens = event.get("tokens")
        if not isinstance(new_tokens, list) or not all(map(is_token_id, new_tokens)):
            raise ValueError("Invalid token IDs in the completion stream")
        count = event.get("tokens_predicted")
        expected = len(tokens) + len(new_tokens)
        if (type(count) is not int or not expected <= count <= requested
                or (not new_tokens and count != expected)):
            raise ValueError("Unexpected generated token position in the completion stream")
        if not new_tokens:
            continue

        # The server can withhold a partial event while a UTF-8 character is incomplete.
        tokens.extend([None] * (count - expected))
        tokens.extend(new_tokens)
        if first_ns is None:
            first_ns = received_ns
            marker = {
                "ttft_seconds": (first_ns - started_ns) / 1e9,
                "first_token_monotonic_ns": first_ns,
            }
            temporary = output / ".first-token.json.tmp"
            write_json(temporary, marker)
            temporary.replace(output / "first-token.json")

    return final, tokens, first_ns, finished_ns


def count_matches(value, expected):
    return type(value) is int and value == expected


def validate_final(event, prompt_count, requested):
    if event is None:
        raise ValueError("Completion stream ended before the final event")
    if event.get("truncated") is not False or event.get("stop_type") != "limit":
        raise ValueError("Completion was truncated or did not reach the token limit")
    timings = event.get("timings")
    if not isinstance(timings, dict) or not count_matches(timings.get("cache_n"), 0):
        raise ValueError("Completion reused prompt cache or omitted cache accounting")
    if not count_matches(event.get("tokens_evaluated"), prompt_count) or not count_matches(
        timings.get("prompt_n"), prompt_count
    ):
        raise ValueError("Server did not process every input token")
    if not count_matches(event.get("tokens_predicted"), requested) or not count_matches(
        timings.get("predicted_n"), requested
    ):
        raise ValueError("Server did not emit the requested number of tokens")
    decode = timings.get("predicted_per_second")
    if type(decode) not in (int, float) or not math.isfinite(decode) or decode < 0 or (requested > 1 and decode == 0):
        raise ValueError("Invalid server decode throughput")
    return timings


def measure(args, prompt):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    request = {
        "prompt": prompt,
        "n_predict": args.tokens,
        "stream": True,
        "return_tokens": True,
        "cache_prompt": False,
        "ignore_eos": True,
        "seed": 42,
        "temperature": 0.0,
        "samplers": ["temperature"],
        "backend_sampling": False,
        "response_fields": FINAL_FIELDS,
    }
    body = json.dumps(request, separators=(",", ":")).encode("utf-8")
    # Keep one request per evidence directory, including failed attempts.
    with (output / "request.json").open("xb") as record:
        record.write(body + b"\n")

    command = [
        args.curl, "-q", "--globoff", "--proto", "=http,https",
        "--noproxy", "*", "-N", "-sS", "--max-time", str(args.timeout),
        "-H", "Content-Type: application/json", "--data-binary", "@-",
        "--url", args.url.rstrip("/") + "/completion",
    ]
    with (output / "stream.sse").open("wb") as capture, (output / "curl.stderr").open("wb") as stderr:
        started_ns = time.monotonic_ns()
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr) as process:
            try:
                if process.stdin is None or process.stdout is None:
                    raise ValueError("curl did not open the request and response pipes")
                with process.stdin:
                    process.stdin.write(body)
                final, tokens, first_ns, finished_ns = read_completion(
                    process.stdout, capture, output, started_ns, args.tokens,
                )
                if process.wait() != 0:
                    raise ValueError(f"curl exited with code {process.returncode}. See {stderr.name}")
            finally:
                if process.poll() is None:
                    process.kill()

    timings = validate_final(final, len(prompt), args.tokens)
    if first_ns is None:
        raise ValueError("Completion stream did not contain a measurable first token")
    tokens.extend([None] * (args.tokens - len(tokens)))
    elapsed = (finished_ns - started_ns) / 1e9
    result = {
        "prompt_tokens": len(prompt),
        "emitted": args.tokens,
        "generated_tokens": tokens,
        "token_ids_complete": None not in tokens,
        "ttft_seconds": (first_ns - started_ns) / 1e9,
        "request_wall_seconds": elapsed,
        "decode_tok_s": timings["predicted_per_second"],
        "emitted_request_tok_s": args.tokens / elapsed,
        "timings": timings,
    }
    write_json(output / "result.json", result)
    return result


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main():
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog="Example: %(prog)s --url http://127.0.0.1:8080 --prompt prompt-128k.json --output run-128k",
    )
    parser.add_argument("--url", required=True, help="Base URL of a fresh llama-server")
    parser.add_argument("--prompt", required=True, type=Path, help="JSON list of prompt token IDs")
    parser.add_argument("--tokens", type=positive_int, default=1024, help="Number of tokens to emit (default: 1024)")
    parser.add_argument("--output", required=True, type=Path, help="Evidence directory for this run")
    parser.add_argument("--curl", default="curl", help="Path to curl or curl.exe")
    parser.add_argument("--timeout", type=positive_int, default=3600, help="curl timeout in seconds (default: 3600)")
    args = parser.parse_args()
    try:
        prompt = load_prompt(args.prompt)
        result = measure(args, prompt)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    sys.stdout.write(json.dumps({key: value for key, value in result.items() if key != "generated_tokens"}) + "\n")


if __name__ == "__main__":
    main()
