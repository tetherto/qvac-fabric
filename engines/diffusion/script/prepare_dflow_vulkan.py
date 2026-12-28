#!/usr/bin/env python3
"""Prepare shared DFlow 2B inputs for Vulkan benchmark runs."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path


REVISIONS = {
    "dflow_2b": "df87cbeabc1a1e16980614ab74746e4ab1b0e024",
    "dinac3_96": "8f80cbfff730a12f3ad6d7fb47db565225aabe43",
}
MODEL = "dflow_2b/model.safetensors"
SHA256 = {
    MODEL: "40fe7304c2f64bc6bf9512d2fb63409b9fc9c781e0d163fcc3f2f7b0c0f5ab4f",
    "dflow_2b/text_encoder/model.safetensors": "b311240dbb5d694fb17e028a1d67a6cdf91d8290d549fac3a01ba39e79dc95dc",
    "dflow_2b/text_encoder/tokenizer.json": "4c76318660cc87c3029535cc1596717df67132d231ce4ecf088ba2a8ec07c098",
    "dinac3_96/model.safetensors": "1b9144694c96167f0aa741fabe0f19eb378d04b2b12d0c98612780a7a4b0d569",
}
PROMPT_SHA256 = "a175c893c6ae412c722467c36d30d10b5ad886b581998efdc283d85d2d4e8e6b"
CASES = Path(__file__).resolve().parents[1] / "tests" / "dflow-tokenizer-cases.json"
GGUF = "dflow-2b-v0.7-Q4_K.gguf"
RULES = "^denoiser[.](prefix|middle|suffix)_layers[.][0-9]+[.](attn[.](qkv|proj_out)|mlp[.](up|down))[.]weight$=q4_K"
CHUNK_SIZE = 1 << 20


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise SystemExit(f"SHA256 mismatch for {path}: expected {expected}, got {digest.hexdigest()}")


def download(assets, name, expected):
    destination = assets / name
    if destination.exists():
        return verify(destination, expected)
    repo, file = name.split("/", 1)
    url = f"https://huggingface.co/data-archetype/{repo}/resolve/{REVISIONS[repo]}/{file}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        path = Path(tmp) / destination.name
        subprocess.run(["curl", "--disable", "--fail", "--location", "--proto", "=https", "--proto-redir", "=https",
                        "--retry", "3", "--retry-all-errors", "--silent", "--show-error", "--output", path, url],
                       check=True)
        verify(path, expected)
        path.replace(destination)


def write_prompt(path):
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    prompt = next(row["prompt"] for row in cases if "perfume" in row["prompt"])
    path.write_bytes(prompt.encode("utf-8"))
    verify(path, PROMPT_SHA256)


def download_inputs(assets):
    for name, expected in SHA256.items():
        download(assets, name, expected)


def prepare(assets, cli):
    download_inputs(assets)
    with tempfile.TemporaryDirectory(dir=assets) as tmp:
        prompt = Path(tmp) / "prompt.txt"
        write_prompt(prompt)
        output = Path(tmp) / GGUF
        subprocess.run([cli, "--backend", "cpu", "-M", "convert", "-m", assets / MODEL,
                        "--tensor-type-rules", RULES, "-o", output],
                       check=True, env={**os.environ, "GGML_DISABLE_VULKAN": "1"})
        output.replace(assets / GGUF)
        prompt.replace(assets / prompt.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--cli", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.assets.resolve(), args.cli.resolve(strict=True))


if __name__ == "__main__":
    main()
