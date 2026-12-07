"""Open and close profiling windows on an inference engine over HTTP.

vLLM (>= 0.13, started with ``--profiler-config``) and SGLang expose
``POST /start_profile`` and ``POST /stop_profile``. Whatever profiler the server
was started with (torch, or cuda under ``nsys --capture-range=cudaProfilerApi``)
records between the two calls. vLLM's start takes an optional JSON body:
``profile_prefix`` (prepended to torch trace file names), ``delay_iterations``
and ``max_iterations`` (limit how many engine steps are recorded). Only one
window can be open at a time: a second start returns HTTP 409.

A window never fails the benchmark run: errors are recorded in the window
record (``kernel_window.json``) and logged.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

import aiohttp

log = logging.getLogger(__name__)
KERNEL_WINDOW_FILENAME = "kernel_window.json"
_PREFIX_BAD = re.compile(r"[^A-Za-z0-9._-]+")


def profile_prefix(label: str) -> str:
    """vLLM's profile_prefix rules: 1-128 of [A-Za-z0-9._-], starting with a letter or digit."""
    out = _PREFIX_BAD.sub("-", label).lstrip("._-")[:128]
    return out or "agentcard"


def engine_root(url: str) -> str:
    """http://host:30000/v1 -> http://host:30000 (the profiling endpoints are at the root)."""
    url = url.rstrip("/")
    return url[: -len("/v1")] if url.endswith("/v1") else url


@dataclass
class ProfileConfig:
    url: str
    engine: str = "vllm"  # vllm | sglang
    backend: Optional[str] = None  # torch | nsys: how the server was started (recorded only)
    max_iterations: int = 0
    delay_iterations: int = 0
    timeout_s: float = 3600.0  # stop waits for the trace flush, which can take minutes
    recover: bool = True  # on 409 at start: stop the stale window, then start again

    @classmethod
    def coerce(cls, value: Union["ProfileConfig", Mapping[str, Any], str, None]) -> Optional["ProfileConfig"]:
        """From an agent kwarg: a dict, a JSON string, or a bare URL."""
        if value is None or value is False or value == "":
            return None
        if isinstance(value, ProfileConfig):
            return value
        if isinstance(value, str):
            text = value.strip()
            if text.startswith("{"):
                import yaml  # JSON, or YAML flow style ({url: http://...})

                value = yaml.safe_load(text)
            else:
                value = {"url": text}
        data = dict(value)
        if not data.get("url"):
            raise ValueError("profile needs `url`: the inference engine, e.g. http://localhost:30000")
        known = {k: data[k] for k in cls.__dataclass_fields__ if k in data}
        known["url"] = engine_root(str(known["url"]))
        for key in ("max_iterations", "delay_iterations"):
            if key in known:
                known[key] = int(known[key])
        return cls(**known)

    def start_body(self, label: str) -> Dict[str, Any]:
        if self.engine != "vllm":
            return {}
        body: Dict[str, Any] = {"profile_prefix": profile_prefix(label)}
        if self.max_iterations:
            body["max_iterations"] = int(self.max_iterations)
        if self.delay_iterations:
            body["delay_iterations"] = int(self.delay_iterations)
        return body

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class KernelWindow:
    """One profiling window (async), recorded as a dict for ``kernel_window.json``."""

    def __init__(self, config: ProfileConfig, label: str):
        self.config = config
        self.label = label
        self.record: Dict[str, Any] = {
            "label": label, "url": config.url, "engine": config.engine, "backend": config.backend,
            "start_body": config.start_body(label), "start_ms": None, "end_ms": None,
            "started": False, "stopped": False, "errors": [],
        }

    async def _post(self, session: aiohttp.ClientSession, path: str, body: Optional[Dict[str, Any]]) -> int:
        kwargs: Dict[str, Any] = {"json": body} if body else {}
        async with session.post(self.config.url + path, **kwargs) as resp:
            text = await resp.text()
            if resp.status >= 400:
                self.record["errors"].append(f"POST {path}: HTTP {resp.status} {text[:200]}")
            return resp.status

    async def start(self) -> bool:
        timeout = aiohttp.ClientTimeout(total=120)
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                status = await self._post(session, "/start_profile", self.record["start_body"])
                if status == 409 and self.config.recover:
                    await self._post(session, "/stop_profile", None)
                    status = await self._post(session, "/start_profile", self.record["start_body"])
                    self.record["recovered_stale_window"] = True
        except Exception as exc:
            self.record["errors"].append(f"start: {type(exc).__name__}: {exc}"[:300])
            log.warning("kernel profiling window %s did not start: %s", self.label, exc)
            return False
        self.record["started"] = status < 400
        self.record["start_ms"] = round(time.time() * 1000.0, 3)
        if not self.record["started"]:
            log.warning("kernel profiling window %s did not start: %s", self.label, self.record["errors"][-1:])
        return self.record["started"]

    async def stop(self) -> Dict[str, Any]:
        self.record["end_ms"] = round(time.time() * 1000.0, 3)
        if self.record["started"]:
            timeout = aiohttp.ClientTimeout(total=self.config.timeout_s)
            try:
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    status = await self._post(session, "/stop_profile", None)
                self.record["stopped"] = status < 400
            except Exception as exc:
                self.record["errors"].append(f"stop: {type(exc).__name__}: {exc}"[:300])
                log.warning("kernel profiling window %s did not stop: %s", self.label, exc)
            self.record["flushed_ms"] = round(time.time() * 1000.0, 3)
        return self.record

    def write(self, logs_dir: Path) -> Path:
        logs_dir = Path(logs_dir)
        logs_dir.mkdir(parents=True, exist_ok=True)
        path = logs_dir / KERNEL_WINDOW_FILENAME
        path.write_text(json.dumps(self.record, indent=1), encoding="utf-8")
        return path


def post_sync(url: str, path: str, body: Optional[Dict[str, Any]] = None, timeout_s: float = 3600.0) -> int:
    """POST without asyncio (job-level windows from the CLI)."""
    data = json.dumps(body).encode() if body else b""
    req = urllib.request.Request(url.rstrip("/") + path, data=data, method="POST",
                                 headers={"Content-Type": "application/json"} if body else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return int(resp.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)


class SyncWindow:
    """A profiling window around a whole job (``--profile-scope job``)."""

    def __init__(self, config: ProfileConfig, label: str):
        self.window = KernelWindow(config, label)

    def start(self) -> bool:
        w = self.window
        try:
            status = post_sync(w.config.url, "/start_profile", w.record["start_body"], 120)
            if status == 409 and w.config.recover:
                post_sync(w.config.url, "/stop_profile", None, w.config.timeout_s)
                status = post_sync(w.config.url, "/start_profile", w.record["start_body"], 120)
                w.record["recovered_stale_window"] = True
            if status >= 400:
                w.record["errors"].append(f"POST /start_profile: HTTP {status}")
            w.record["started"] = status < 400
        except Exception as exc:
            w.record["errors"].append(f"start: {type(exc).__name__}: {exc}"[:300])
        w.record["start_ms"] = round(time.time() * 1000.0, 3)
        return w.record["started"]

    def stop(self) -> Dict[str, Any]:
        w = self.window
        w.record["end_ms"] = round(time.time() * 1000.0, 3)
        if w.record["started"]:
            try:
                status = post_sync(w.config.url, "/stop_profile", None, w.config.timeout_s)
                w.record["stopped"] = status < 400
                if status >= 400:
                    w.record["errors"].append(f"POST /stop_profile: HTTP {status}")
            except Exception as exc:
                w.record["errors"].append(f"stop: {type(exc).__name__}: {exc}"[:300])
            w.record["flushed_ms"] = round(time.time() * 1000.0, 3)
        return w.record


async def run_in_window(config: Optional[ProfileConfig], label: str, logs_dir: Path, coro):
    """Await ``coro`` inside a profiling window (or plainly, without a config); writes kernel_window.json."""
    if config is None:
        return await coro
    window = KernelWindow(config, label)
    await window.start()
    try:
        return await coro
    finally:
        try:
            await asyncio.shield(window.stop())
        finally:
            window.write(logs_dir)


__all__ = [
    "KERNEL_WINDOW_FILENAME", "ProfileConfig", "KernelWindow", "SyncWindow",
    "engine_root", "profile_prefix", "post_sync", "run_in_window",
]
