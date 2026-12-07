"""GPU kernel records and the categories AgentCARD reports them under.

A kernel is one GPU activity from a trace: a CUDA kernel, or a memcpy/memset.
Times are absolute (Unix epoch, nanoseconds) once the trace reader has applied
the trace's clock; see :mod:`agent_cap.profiling.traces`.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import List, NamedTuple, Tuple


class Kernel(NamedTuple):
    start_ns: int
    end_ns: int
    device: int
    name: str
    category: str

    @property
    def dur_ns(self) -> int:
        return max(0, self.end_ns - self.start_ns)

    @property
    def mid_ns(self) -> float:
        return (self.start_ns + self.end_ns) / 2.0


# First match wins, so the order matters: a fused MoE GEMM is "moe", the KV-cache
# write "reshape_and_cache_flash" is "kv_cache" (not attention), flashinfer's
# sampling kernels are "sampling" (not attention), a FlashAttention kernel built
# on CUTLASS is "attention" (not gemm).
CATEGORY_RULES: List[Tuple[str, str]] = [
    ("comm", r"nccl|all_?reduce|all_?gather|reduce_?scatter|cross_device_reduce|one_shot|two_shot|all_?to_?all|custom_ar"),
    ("moe", r"moe|expert|topk_?gating|grouped_?gemm|align_block_size"),
    ("kv_cache", r"reshape_and_cache|concat_and_cache|copy_blocks|swap_blocks|cache_kernel|kv_?cache_(?:write|copy|store)"),
    ("sampling", r"::sampling::|sampling_?from|topktopp"),  # flashinfer's sampling kernels, before "flashinfer"
    ("attention", r"flash|fmha|attention|attn|flashinfer|paged|\bmla|_mla|batchprefill|batchdecode|merge_state|_fwd_kernel|sdpa|xformers"),
    ("gemm", r"gemm|gemv|matmul|cublas|cutlass|xmma|nvjet|wgmma|splitk|scaled_mm|marlin|machete|s16816|s1688|hmma|tensorop|bmm"),
    ("sampling", r"sampl|top_?k|top_?p|argmax|gumbel|multinomial|logit|penalt|softmax"),
    ("norm", r"norm"),
    ("activation", r"silu|gelu|swiglu|act_and_mul|relu|activation"),
    ("rope", r"rotary|rope"),
    ("elementwise", r"elementwise|vectorized|reduce_kernel|index|gather|scatter|fill|copy|cat_|unrolled|triton_(?:poi|red|per)"),
]
_COMPILED = [(cat, re.compile(rx)) for cat, rx in CATEGORY_RULES]
CATEGORIES = list(dict.fromkeys(cat for cat, _ in CATEGORY_RULES)) + ["memcpy", "memset", "other"]


@lru_cache(maxsize=65536)
def categorize(name: str) -> str:
    """Category of a CUDA kernel by its (demangled) name."""
    low = name.lower()
    for cat, rx in _COMPILED:
        if rx.search(low):
            return cat
    return "other"


def short_name(name: str, limit: int = 160) -> str:
    """A readable kernel name: no leading ``void``, cut to ``limit`` characters."""
    name = name.strip()
    if name.startswith("void "):
        name = name[5:]
    return name if len(name) <= limit else name[: limit - 3] + "..."


__all__ = ["Kernel", "CATEGORY_RULES", "CATEGORIES", "categorize", "short_name"]
