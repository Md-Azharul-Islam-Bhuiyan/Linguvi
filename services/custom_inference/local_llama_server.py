"""Managed Local CPU Llama.cpp Server for Built-In $0 Offline Neural Rewriting.

Automatically discovers downloaded llama-server.exe and models/gguf/*.gguf
(default: Qwen2.5-1.5B-Instruct Q4_K_M), launches a single persistent OpenAI-
compatible loopback server once on demand, and cleans up gracefully on exit.
"""

from __future__ import annotations

import asyncio
import atexit
import logging
import os
import pathlib
import socket
import subprocess
import threading
import time
from typing import Dict, Iterable, Optional

import httpx

logger = logging.getLogger(__name__)

_PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _pick_free_port(preferred: int = 18080) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if sock.connect_ex(("127.0.0.1", preferred)) != 0:
            return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class LocalLlamaServerManager:
    """Singleton lifecycle manager for embedded local GGUF inference via llama-server."""

    _instance: Optional["LocalLlamaServerManager"] = None
    _init_lock = threading.Lock()

    def __init__(self) -> None:
        self._proc: Optional[subprocess.Popen] = None
        self._port: Optional[int] = None
        self._model_path: Optional[pathlib.Path] = None
        self._exe_path: Optional[pathlib.Path] = None
        self._start_lock = threading.Lock()
        self._tok_cache: Dict[str, int] = {}
        atexit.register(self.shutdown)

    @classmethod
    def get_instance(cls) -> "LocalLlamaServerManager":
        with cls._init_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def discover_artifacts(self) -> tuple[Optional[pathlib.Path], Optional[pathlib.Path]]:
        """Finds llama-server binary and local GGUF weights if installed."""
        env_enabled = os.getenv("ENABLE_LOCAL_GGUF", "true").strip().lower()
        if env_enabled not in ("1", "true", "yes", "on"):
            return None, None

        bin_dir = _PROJECT_ROOT / "models" / "bin" / "llama_cpp"
        exe = next(bin_dir.rglob("llama-server.exe"), None) if bin_dir.is_dir() else None
        if exe is None:
            exe = next(bin_dir.rglob("llama-server"), None) if bin_dir.is_dir() else None

        explicit_gguf = os.getenv("LOCAL_GGUF_MODEL_PATH", "").strip()
        if explicit_gguf and pathlib.Path(explicit_gguf).is_file():
            gguf = pathlib.Path(explicit_gguf)
        else:
            gguf_dir = _PROJECT_ROOT / "models" / "gguf"
            ggufs = sorted(gguf_dir.rglob("*.gguf")) if gguf_dir.is_dir() else []
            gguf = ggufs[0] if ggufs else None

        self._exe_path = exe
        self._model_path = gguf
        return exe, gguf

    def is_available(self) -> bool:
        exe, gguf = self.discover_artifacts()
        return bool(exe and gguf)

    def model_label(self) -> str:
        _, gguf = self.discover_artifacts()
        return gguf.stem if gguf else "none"

    def ensure_running(self, timeout_seconds: float = 20.0) -> Optional[str]:
        """Ensures local llama-server HTTP endpoint is alive; returns base URL or None."""
        exe, gguf = self.discover_artifacts()
        if exe is None or gguf is None:
            return None

        with self._start_lock:
            if self._proc is not None and self._proc.poll() is None and self._port:
                return f"http://127.0.0.1:{self._port}/v1/chat/completions"

            preferred = int(os.getenv("LOCAL_LLAMA_PORT", "18080"))
            port = _pick_free_port(preferred)
            threads = max(2, min(8, os.cpu_count() or 4))
            cmd = [
                str(exe),
                "-m",
                str(gguf),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "-c",
                "2048",
                "-t",
                str(threads),
                "--log-disable",
            ]
            try:
                creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                self._proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=creation_flags,
                )
                self._port = port
            except Exception as exc:
                logger.warning("Failed to start embedded llama-server: %s", exc)
                self._proc = None
                self._port = None
                return None

        deadline = time.monotonic() + timeout_seconds
        health_url = f"http://127.0.0.1:{port}/health"
        while time.monotonic() < deadline:
            if self._proc is None or self._proc.poll() is not None:
                return None
            try:
                resp = httpx.get(health_url, timeout=1.0)
                if resp.status_code == 200:
                    return f"http://127.0.0.1:{port}/v1/chat/completions"
            except Exception:
                pass
            time.sleep(0.25)

        logger.warning("Timed out waiting for embedded llama-server health on port %s", port)
        return None

    async def ensure_running_async(self, timeout_seconds: float = 20.0) -> Optional[str]:
        return await asyncio.to_thread(self.ensure_running, timeout_seconds)

    def build_ban_logit_bias(
        self,
        ban_words: Iterable[str],
        exclude_terms: Iterable[str] = (),
        bias_value: int = -100,
    ) -> Dict[str, int]:
        """Resolves leading subword token IDs via /tokenize for logit-level cliché suppression."""
        if not self._port:
            return {}
        blocked_lower = {w.strip().lower() for t in exclude_terms for w in t.split() if w.strip()}
        bias: Dict[str, int] = {}
        url = f"http://127.0.0.1:{self._port}/tokenize"
        missing: list[str] = []
        for raw in ban_words:
            w = raw.strip()
            if not w or w.lower() in blocked_lower:
                continue
            for form in (f" {w}", w, f" {w.capitalize()}", w.capitalize()):
                if form in self._tok_cache:
                    tid = self._tok_cache[form]
                    if tid >= 0:
                        bias[str(tid)] = bias_value
                else:
                    missing.append(form)

        if missing:
            try:
                with httpx.Client(timeout=2.0) as client:
                    for form in missing:
                        resp = client.post(url, json={"content": form})
                        toks = resp.json().get("tokens", []) if resp.status_code == 200 else []
                        if toks and isinstance(toks[0], int):
                            self._tok_cache[form] = int(toks[0])
                            bias[str(toks[0])] = bias_value
                        else:
                            self._tok_cache[form] = -1
            except Exception as exc:
                logger.debug("Tokenize cache fill skipped: %s", exc)
        return bias

    def shutdown(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
