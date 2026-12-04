"""Offline release tests for the loopback native completion service."""
from __future__ import annotations

import hashlib
import json
import threading
import urllib.error
import urllib.request

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from Agonist.cpu_runner import native_backend as nb
from Agonist.cpu_runner.engine import AlephCPU, Config
from Agonist.cpu_runner.serve import Runtime, Server, check_packed_header, load_model, verify_native

pytestmark = pytest.mark.skipif(not nb.is_available(), reason="native engine not built")


@pytest.fixture
def runtime(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(137)
    cfg = Config(width=32, vocab=64, heads=4, kv=2, core_ff=64, context=32)
    source = tmp_path / "model.safetensors"
    save_file(AlephCPU(cfg).state_dict(), str(source))
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    packed = tmp_path / "model.alephp"
    tok = Tokenizer(WordLevel({f"t{i}": i for i in range(64)}, unk_token="t0"))
    tok.pre_tokenizer = Whitespace()
    model = load_model(source, sha, packed, cfg, "fp32", "row_major")
    model.close()
    check_packed_header(packed, sha, cfg, "fp32", "row_major")
    with pytest.raises(ValueError, match="precision"):
        check_packed_header(packed, sha, cfg, "q4", "row_major")
    with pytest.raises(ValueError, match="SHA-256"):
        verify_native(source, "0" * 64, cfg)
    model = load_model(None, sha, packed, cfg, "fp32", "row_major")
    try:
        with nb.NativePool(1, "os_default") as pool:
            yield Runtime(
                model, pool, tok, "fixture", dtype="fp32", threads=1, packing="row_major",
                max_batch=4, max_tokens=8, min_free_mib=1, isa="scalar",
            )
    finally:
        model.close()


def test_batch_greedy_and_sampling(runtime):
    first = runtime.request({"prompt": "t1 t2", "max_tokens": 4})
    batch = runtime.request({"prompt": ["t1 t2", "t3 t4", "t5"], "max_tokens": 4})
    assert first["choices"][0]["text"] == batch["choices"][0]["text"]
    assert batch["usage"] == {"prompt_tokens": 5, "completion_tokens": 12, "total_tokens": 17}
    request = {"prompt": [1, 2], "temperature": 0.2, "top_p": 0.9, "seed": 3, "max_tokens": 4}
    assert runtime.request(request)["choices"] == runtime.request(request)["choices"]
    legacy = runtime.request({"prompt": "t1 t2", "n_predict": 4, "cache_prompt": False}, legacy=True)
    assert legacy["content"] == first["choices"][0]["text"]
    assert legacy["tokens_predicted"] == 4


@pytest.mark.parametrize("payload", [
    {"prompt": "", "max_tokens": 1},
    {"prompt": [-1], "max_tokens": 1},
    {"prompt": [1] * 32, "max_tokens": 1},
    {"prompt": [1], "max_tokens": 9},
    {"prompt": [1], "stream": True},
    {"prompt": [1], "temperature": 0, "top_p": 0.5},
    {"prompt": [1], "model": "wrong"},
    {"prompt": [1], "tools": []},
])
def test_request_guards(runtime, payload):
    with pytest.raises(ValueError):
        runtime.request(payload)


def test_http_loopback(runtime):
    with Server(0, runtime) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            with urllib.request.urlopen(url + "/health", timeout=10) as response:
                assert json.load(response)["device"] == "cpu"
            req = urllib.request.Request(
                url + "/v1/completions",
                data=json.dumps({"prompt": [1, 2], "max_tokens": 2}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=10) as response:
                assert json.load(response)["usage"]["completion_tokens"] == 2
            with pytest.raises(urllib.error.HTTPError) as err:
                urllib.request.urlopen(url + "/v1/chat/completions", timeout=10)
            assert err.value.code == 404
        finally:
            server.shutdown()
            thread.join(timeout=10)
