"""Start an inference engine so that AgentCAP can open profiling windows on it.

``profiled_command`` turns a server command into a profiled one:

* vLLM + ``torch``: adds ``--profiler-config`` with ``torch_profiler_dir`` (one
  Kineto trace per worker rank per window, flushed by ``/stop_profile``) and
  ``torch_profiler_with_stack: false`` to keep overhead and trace size down.
* vLLM + ``nsys``: runs the server under ``nsys profile`` with
  ``--capture-range=cudaProfilerApi --capture-range-end=repeat`` and
  ``--cuda-graph-trace=node`` (kernels inside CUDA graphs, i.e. decode, are
  recorded one by one), and ``--profiler-config '{"profiler": "cuda"}'`` so that
  ``/start_profile`` and ``/stop_profile`` open and close nsys capture ranges.
  Reports land in the output directory, possibly only once the server exits.
* SGLang + ``torch``: sets ``SGLANG_TORCH_PROFILER_DIR``.

The flags follow vLLM's profiling guide (vLLM >= 0.13); check it for the
installed version.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

NSYS_FLAGS = [
    "--trace=cuda,nvtx",
    "--sample=none",
    "--cpuctxsw=none",
    "--trace-fork-before-exec=true",
    "--cuda-graph-trace=node",
    "--capture-range=cudaProfilerApi",
    "--capture-range-end=repeat",
]


def detect_engine(cmd: Sequence[str]) -> str:
    text = " ".join(cmd)
    if "sglang" in text:
        return "sglang"
    if "vllm" in text:
        return "vllm"
    raise ValueError("cannot tell the engine from the command; pass --engine vllm|sglang")


def profiled_command(
    cmd: Sequence[str],
    backend: str,
    out_dir: Path,
    *,
    engine: Optional[str] = None,
    nsys: str = "nsys",
) -> Tuple[List[str], Dict[str, str]]:
    """(command, extra environment) for running ``cmd`` with ``backend`` profiling."""
    out_dir = Path(out_dir).resolve()
    engine = engine or detect_engine(cmd)
    cmd = list(cmd)
    if any(a == "--profiler-config" or a.startswith("--profiler-config") for a in cmd):
        raise ValueError("the command already sets --profiler-config; drop it or run it as is")
    if engine == "vllm":
        if backend == "torch":
            cfg = {"profiler": "torch", "torch_profiler_dir": str(out_dir), "torch_profiler_with_stack": False}
            return cmd + ["--profiler-config", json.dumps(cfg)], {}
        if backend == "nsys":
            prefix = [nsys, "profile", *NSYS_FLAGS, "--force-overwrite=true", "-o", str(out_dir / "agentcard")]
            return prefix + cmd + ["--profiler-config", json.dumps({"profiler": "cuda"})], {
                "VLLM_WORKER_MULTIPROC_METHOD": "spawn"}
    elif engine == "sglang":
        if backend == "torch":
            return cmd, {"SGLANG_TORCH_PROFILER_DIR": str(out_dir)}
        if backend == "nsys":
            raise ValueError("nsys windows are only wired up for vLLM; use --backend torch with SGLang")
    raise ValueError(f"unsupported engine/backend: {engine}/{backend}")


__all__ = ["NSYS_FLAGS", "detect_engine", "profiled_command"]
