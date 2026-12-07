"""Kernel-level profiling for AgentCAP: GPU kernels per task, role, request and phase.

1. Start the engine profiled (``python -m agent_cap.profiling wrap --backend torch|nsys ...``).
2. Run AgentCAP with ``--profile-kernels``: each task opens a profiling window on
   the engine (``/start_profile`` ... ``/stop_profile``).
3. ``python -m agent_cap.profiling attribute`` (run automatically with
   ``--profile-traces``) reads the traces and adds ``agentcard.kernels`` to each
   result row: GPU busy/idle time, kernel time by category, by role, and by
   prefill/decode.

See docs/profiling.md.
"""

from agent_cap.profiling.engine import KERNEL_WINDOW_FILENAME, ProfileConfig

__all__ = ["KERNEL_WINDOW_FILENAME", "ProfileConfig"]
