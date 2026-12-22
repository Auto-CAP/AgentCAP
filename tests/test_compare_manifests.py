"""The pairs of H100 and H200 manifests of the faster-GPU comparison differ in the GPU and nothing else."""

import copy
import json
import os
import socket
import subprocess
import time
from pathlib import Path

import pytest
import yaml

K8S = Path(__file__).resolve().parents[1] / "k8s"
FILES = {  # setup -> (file, app label, the other server's variable and its value)
    "h100x4": ("serve_dsv41_flash_1214_sglang", "sglang-dsv41-cmp", "KV_POOL_FROM", ""),
    "h200x4": ("serve_dsv41_flash_1214_sglang", "sglang-dsv41-cmp", "KV_POOL_FROM", "h100x4"),
    "h100x2": ("serve_qwen38_27b_fp8_vllm", "vllm-qwen38-cmp", "COMPARE_WITH", "h200x2"),
    "h200x2": ("serve_qwen38_27b_fp8_vllm", "vllm-qwen38-cmp", "COMPARE_WITH", "h100x2"),
}


def _load(gpu):
    job, service = yaml.safe_load_all((K8S / f"{FILES[gpu][0]}_{gpu}_compare.yaml").read_text())
    return job, service


def _container(gpu):
    return _load(gpu)[0]["spec"]["template"]["spec"]["containers"][0]


@pytest.mark.parametrize("a, b", [("h100x4", "h200x4"), ("h100x2", "h200x2")])
def test_only_the_gpu_and_the_names_differ(a, b):
    def neutral(gpu):
        job, service = copy.deepcopy(_load(gpu))
        pod = job["spec"]["template"]["spec"]
        pod["nodeSelector"].pop("nvidia.com/gpu.product")
        env = {e["name"]: e["value"] for e in pod["containers"][0]["env"]}
        assert env.pop("GPU_SETUP") == gpu
        assert env.pop(FILES[gpu][2]) == FILES[gpu][3]
        pod["containers"][0]["env"] = env
        return json.dumps([job, service]).replace(gpu, "GPU")
    assert neutral(a) == neutral(b)
    assert "@sha256:" in _container(a)["image"]  # a moving tag could be another engine on each node


@pytest.mark.parametrize("gpu", FILES)
def test_the_service_reaches_only_its_own_server(gpu):
    job, service = _load(gpu)
    app = f"{FILES[gpu][1]}-{gpu}"
    assert service["metadata"]["name"] == app and service["spec"]["selector"] == {"app": app}
    assert job["spec"]["template"]["metadata"]["labels"]["app"] == app


FAKE_ENGINE = '''
import json, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
args = sys.argv[1:]
opt = lambda name, default=None: args[args.index(name) + 1] if name in args else default
capacity = int(open("capacity").read())
info = {"max_total_num_tokens": min(capacity, int(opt("--max-total-tokens", capacity))), "random_seed": time.time(),
        "chunked_prefill_size": int(opt("--chunked-prefill-size")), "gpu_id": capacity, "launch_command": args}
born = time.time()
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        ready = time.time() - born > 0.5
        self.send_response(200 if ready else 503); self.end_headers()
        self.wfile.write(json.dumps(info).encode() if self.path == "/server_info" else b"")
    def log_message(self, *a): pass
HTTPServer(("127.0.0.1", int(opt("--port"))), H).serve_forever()
'''

FAKE_VLLM = '''#!/usr/bin/env python3
import sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
args = sys.argv[1:]
opt = lambda name, default=None: args[args.index(name) + 1] if name in args else default
blocks = int(opt("--kv-cache-memory-bytes", int(open("capacity").read()) * 2**20)) // 2**20
born = time.time()
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if time.time() - born > 0.5 else 503); self.end_headers()
        self.wfile.write(f'vllm:cache_config_info{{block_size="16",num_gpu_blocks="{blocks}"}} 1.0\\n'.encode())
    def log_message(self, *a): pass
HTTPServer(("127.0.0.1", int(opt("--port"))), H).serve_forever()
'''


def _start(gpu, root, capacity, wait_for, **env_changes):
    """Run the container's script against a stand-in for the engine; its output until ``wait_for``."""
    work = root / f"{gpu}-{len(list(root.iterdir())) if root.exists() else 0}"
    (work / "sglang").mkdir(parents=True)
    (work / "sglang" / "launch_server.py").write_text(FAKE_ENGINE)
    (work / "huggingface_hub.py").write_text("def snapshot_download(**k): return k['local_dir']\n")
    (work / "capacity").write_text(str(capacity))
    (work / "nvidia-smi").write_text(f"#!/bin/sh\necho {gpu[:4]}, 580.1\n")
    (work / "vllm").write_text(FAKE_VLLM)
    (work / "vllm-0.35.0.dist-info").mkdir()
    (work / "vllm-0.35.0.dist-info" / "METADATA").write_text("Metadata-Version: 2.1\nName: vllm\nVersion: 0.35.0\n")
    for tool in ("nvidia-smi", "vllm"):
        (work / tool).chmod(0o755)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = str(s.getsockname()[1])
    c = _container(gpu)
    script = c["args"][0]
    for old, new in (("/workspace", str(root / "workspace")), ("/root/.cache", str(root / "cache")),
                     ("8000", port), ("time.sleep(10)", "time.sleep(0.1)")):
        script = script.replace(old, new)
    env = {**os.environ, **{e["name"]: e["value"] for e in c["env"]}, "PATH": f"{work}:{os.environ['PATH']}", "PYTHONPATH": str(work), **env_changes}
    log = (work / "log").open("w+")
    proc = subprocess.Popen([*c["command"], script], cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        deadline = time.time() + 20
        while time.time() < deadline and proc.poll() is None and wait_for not in (work / "log").read_text():
            time.sleep(0.05)
        time.sleep(0.2)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, 9)
        proc.wait()
    return proc.returncode, (work / "log").read_text()


def test_the_h200_server_gets_the_h100_kv_pool_and_reports_other_differences(tmp_path):
    code, out = _start("h200x4", tmp_path / "early", 900_000, "never")
    assert code == 1 and "start the h100x4 server first" in out and "Downloaded" not in out

    _, out = _start("h100x4", tmp_path, 250_000, "is up")
    assert "KV pool as large as fits" in out and "compare: h100x4 is up, KV pool 250000 tokens" in out
    _, out = _start("h200x4", tmp_path, 900_000, "settings differ")
    assert "compare: starting h200x4, KV pool 250000" in out and "h200x4 is up, KV pool 250000 tokens" in out
    # the pool and the prefill chunks agree; what does differ is named, the seed and command are not
    assert "compare: 1 settings differ from h100x4" in out and "gpu_id: h100x4 250000, h200x4 900000" in out


def test_the_qwen_servers_have_the_same_kv_pool_in_any_order(tmp_path):
    _, out = _start("h200x2", tmp_path, 100_000, "has not been up yet")
    assert "--kv-cache-memory-bytes 42949672960" in out and "h200x2 is up, KV blocks 40960" in out
    _, out = _start("h100x2", tmp_path, 60_000, "settings differ")
    assert "h100x2 is up, KV blocks 40960" in out
    assert "compare: 1 settings differ from h200x2" in out and "gpu: h200x2 'h200', h100x2 'h100'" in out
    # with the pool left to the engine, the larger GPU has a larger one, and the log says so
    _, out = _start("h200x2", tmp_path, 100_000, "settings differ", KV_POOL_BYTES="")
    assert "--gpu-memory-utilization 0.90" in out and "cache.num_gpu_blocks: h100x2 '40960', h200x2 '100000'" in out
