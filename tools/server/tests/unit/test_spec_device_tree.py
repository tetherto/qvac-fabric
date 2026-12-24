import os
import re

import pytest
from utils import ServerProcess

# Device trees (LLAMA_TREE_DEV, on by default for one greedy DFlash2 slot where the GPU has the tree ops): the drafter
# builds each next tree on the device and the verify reads it there. They start past the dense QSA steps (position
# 4096 for Qwen4-35B-A3B), so the prompt is longer than that, and the counting text makes the drafter's chains of two
# and more tokens get accepted (the parents the accept checks come from the device). The greedy output must match the
# host's trees (LLAMA_TREE_DEV=0).
# Needs a Qwen4 target with a k-pool indexer and its DFlash2 draft on a GPU with the tree ops (Metal):
# SPEC_TREE_DEV_TARGET=<target gguf> SPEC_TREE_DEV_DRAFT=<DFlash2 gguf>

TARGET = os.environ.get("SPEC_TREE_DEV_TARGET")
DRAFT = os.environ.get("SPEC_TREE_DEV_DRAFT")

N_PREDICT = 192
PROMPT = "Count upwards, separated by commas: " + ", ".join(str(i) for i in range(1, 1101)) + ","


def run(tree_dev: str | None, log_path: str, prompt: str = PROMPT, draft_vocab: str | None = None) -> tuple[list[int], dict[str, float], int]:
    server = ServerProcess()
    server.model_hf_repo = None
    server.model_hf_file = None
    server.model_file = TARGET
    server.model_draft = DRAFT
    server.n_ctx = 8192
    server.n_slots = 1
    server.n_gpu_layer = int(os.environ.get("N_GPU_LAYERS", 99))
    server.spec_draft_n_gpu_layer = server.n_gpu_layer
    server.fa = "on"
    server.temperature = 0.0
    server.server_metrics = True
    server.spec_type = "draft-dflash"
    server.spec_draft_n_max = 7
    server.log_path = log_path

    saved = os.environ.pop("LLAMA_TREE_DEV", None)
    if tree_dev is not None:
        os.environ["LLAMA_TREE_DEV"] = tree_dev
    saved_vocab = os.environ.pop("LLAMA_ARG_SPEC_DRAFT_VOCAB", None)
    if draft_vocab is not None:
        os.environ["LLAMA_ARG_SPEC_DRAFT_VOCAB"] = draft_vocab
    try:
        server.start(timeout_seconds=1800)
        res = server.make_request(
            "POST",
            "/completion",
            data={
                "prompt": prompt,
                "temperature": 0.0,
                "top_k": 1,
                "n_predict": N_PREDICT,
                "cache_prompt": False,
                "return_tokens": True,
            },
        )
        assert res.status_code == 200
        assert res.body["timings"]["prompt_n"] > 4096
        tokens = res.body["tokens"]
        m = server.make_request("GET", "/metrics")
        assert m.status_code == 200
        metrics = {}
        for name in ("draft_tokens", "accepted_tokens", "drafts"):
            v = re.search(rf"^llamacpp:spec_decode_num_{name}_total (\S+)$", m.body, re.MULTILINE)
            assert v is not None
            metrics[name] = float(v.group(1))
    finally:
        server.stop()
        os.environ.pop("LLAMA_TREE_DEV", None)
        if saved is not None:
            os.environ["LLAMA_TREE_DEV"] = saved
        os.environ.pop("LLAMA_ARG_SPEC_DRAFT_VOCAB", None)
        if saved_vocab is not None:
            os.environ["LLAMA_ARG_SPEC_DRAFT_VOCAB"] = saved_vocab

    with open(log_path) as f:
        n_dev = len(re.findall(r"device trees: trees of", f.read()))
    return tokens, metrics, n_dev


@pytest.mark.heavy
@pytest.mark.slow
@pytest.mark.skipif(not TARGET or not DRAFT, reason="needs SPEC_TREE_DEV_TARGET and SPEC_TREE_DEV_DRAFT")
def test_spec_device_tree_matches_host(tmp_path):
    tok_dev, m_dev, n_dev = run(None, str(tmp_path / "dev.log"))
    tok_host, m_host, n_host = run("0", str(tmp_path / "host.log"))

    assert n_dev == 1, "device trees are off: the GPU lacks the tree ops or the drafter is not DFlash2"
    assert n_host == 0
    assert len(tok_dev) == N_PREDICT
    # many speculative steps past position 4096, most accepting two or more draft tokens
    assert m_dev["drafts"] >= 8
    assert m_dev["accepted_tokens"] >= 2 * m_dev["drafts"]
    assert tok_dev == tok_host


@pytest.mark.heavy
@pytest.mark.slow
@pytest.mark.skipif(not TARGET or not DRAFT, reason="needs SPEC_TREE_DEV_TARGET and SPEC_TREE_DEV_DRAFT")
def test_spec_device_tree_wider_than_selector(tmp_path):
    # ggml_spec_tree grows at most the selector's top_k nodes (16 for the Qwen4 DFlash2 drafters): a larger LLAMA_TREE_DEV
    # falls back to host trees
    log_path = str(tmp_path / "wide.log")
    tok_wide, _, n_wide = run("64", log_path)
    tok_host, _, _ = run("0", str(tmp_path / "host.log"))

    assert n_wide == 0
    with open(log_path) as f:
        assert "selector_top_k" in f.read()
    assert tok_wide == tok_host


# --spec-draft-vocab auto:N: the drafter starts on the prefix [0, N) and switches to the full vocabulary once the recent
# tokens miss it. The prompt's tail is digits, commas and spaces (ids below 256 in the Qwen vocabulary), the sentence the
# pattern continues with is not, so the switch comes at a device tree's step. A switch re-reserves the drafter's
# scheduler, which a pending device accept cannot take: that step falls back to the host's, whose draft() switches.
# The host trees (LLAMA_TREE_DEV=0) switch in a draft() that may read a deferred lattice and decode nothing: the next
# deferred accept is refused while the reserve is pending
VOCAB_BLOCK = ", ".join(str(i) for i in range(1, 31)) + ". The quick brown fox jumps over the lazy dog.\n"
VOCAB_PROMPT = VOCAB_BLOCK * 45 + ", ".join(str(i) for i in range(1, 31))


@pytest.mark.heavy
@pytest.mark.slow
@pytest.mark.skipif(not TARGET or not DRAFT, reason="needs SPEC_TREE_DEV_TARGET and SPEC_TREE_DEV_DRAFT")
def test_spec_device_tree_auto_vocab(tmp_path):
    tok_dev, m_dev, n_dev = run(None, str(tmp_path / "dev.log"), VOCAB_PROMPT, "auto:256")
    tok_host, _, _ = run("0", str(tmp_path / "host.log"), VOCAB_PROMPT, "auto:256")

    assert n_dev == 1
    assert len(tok_dev) == N_PREDICT
    assert m_dev["drafts"] >= 8
    # the output leaves the prefix: the drafter switched to the full vocabulary
    assert any(t >= 256 for t in tok_dev)
    assert tok_dev == tok_host
