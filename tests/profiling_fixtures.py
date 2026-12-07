"""Synthetic engine traces for the kernel-profiling tests (nsys sqlite and Kineto JSON)."""

from __future__ import annotations

import gzip
import json
import sqlite3
from pathlib import Path
from typing import Iterable, List, Tuple

GEMM = "sm90_xmma_gemm_bf16bf16_bf16f32_f32_tn_n_tilesize128x128x64_warpgroupsize1x1x1_execute_segment_k_off"
ATTN = "void cutlass::device_kernel<flash::enable_sm90_or_later<flash::FlashAttnFwdSm90<flash::CollectiveMainloopFwdSm90<2>>>>"
NORM = "void vllm::fused_add_rms_norm_kernel<c10::BFloat16, 8>(c10::BFloat16 *, long, c10::BFloat16 *, const c10::BFloat16 *, float, int, int)"
COMM = "ncclDevKernel_AllReduce_Sum_bf16_RING_LL(ncclDevKernelArgsStorage<4096ul>)"

# (start_ns, end_ns, device, name), absolute epoch ns
Kern = Tuple[int, int, int, str]


def request_kernels(start_ns: int, ttft_ns: int, end_ns: int, devices: Iterable[int] = (0,)) -> List[Kern]:
    """Prefill: 2 ms GEMM + 1 ms attention right after start; decode: 1 ms GEMM + 0.5 ms norm every 5 ms."""
    ms = 1_000_000
    out: List[Kern] = []
    for d in devices:
        t = start_ns + ms
        out += [(t, t + 2 * ms, d, GEMM), (t + 2 * ms, t + 3 * ms, d, ATTN)]
        t = start_ns + ttft_ns + ms
        while t + 2 * ms < end_ns:
            out += [(t, t + ms, d, GEMM), (t + ms, t + ms + ms // 2, d, NORM)]
            t += 5 * ms
    return out


def write_nsys_sqlite(path: Path, kernels: List[Kern], session_start_ns: int, *, with_clock: bool = True,
                      memcpy: List[Tuple[int, int, int]] = ()) -> Path:
    """The tables and columns AgentCAP reads from ``nsys export --type sqlite``."""
    path = Path(path)
    path.unlink(missing_ok=True)
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT NOT NULL)")
    con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER NOT NULL, end INTEGER NOT NULL, deviceId INTEGER, "
                "streamId INTEGER, demangledName INTEGER, shortName INTEGER, correlationId INTEGER)")
    con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INTEGER NOT NULL, end INTEGER NOT NULL, deviceId INTEGER, bytes INTEGER, copyKind INTEGER)")
    if with_clock:
        con.execute("CREATE TABLE TARGET_INFO_SESSION_START_TIME (utcEpochNs INTEGER, utcTime TEXT, localTime TEXT)")
        con.execute("INSERT INTO TARGET_INFO_SESSION_START_TIME VALUES (?, '', '')", (session_start_ns,))
    ids = {}
    for _, _, _, name in kernels:
        if name not in ids:
            ids[name] = len(ids) + 1
            con.execute("INSERT INTO StringIds VALUES (?, ?)", (ids[name], name))
    con.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, 7, ?, ?, 0)",
                    [(a - session_start_ns, b - session_start_ns, d, ids[n], ids[n]) for a, b, d, n in kernels])
    con.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, ?, 1024, 1)",
                    [(a - session_start_ns, b - session_start_ns, d) for a, b, d in memcpy])
    con.commit()
    con.close()
    return path


def write_torch_trace(path: Path, kernels: List[Kern], base_ns: int, *, with_base: bool = True) -> Path:
    """A Kineto trace: ts/dur in microseconds, relative to baseTimeNanoseconds."""
    events = [{"ph": "X", "cat": "cpu_op", "name": "aten::mm", "pid": 1, "tid": 1, "ts": 0.0, "dur": 5.0}]
    for a, b, d, name in kernels:
        events.append({"ph": "X", "cat": "kernel", "name": name, "pid": d, "tid": 7,
                       "ts": (a - base_ns) / 1000.0, "dur": (b - a) / 1000.0, "args": {"device": d, "stream": 7}})
    data = {"schemaVersion": 1, "displayTimeUnit": "ms", "traceEvents": events}
    if with_base:
        data["baseTimeNanoseconds"] = base_ns
    path = Path(path)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(data, f)
    return path
