"""Sandboxed execution of generated Python code.

DockerSandbox: isolated container, no network, memory/CPU/pid limits.
SubprocessSandbox: same interface, plain subprocess with a timeout (only with SANDBOX=subprocess).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

from trustml.config import ROOT, get_settings
from trustml.errors import SandboxError

@dataclass
class SandboxResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    backend: str

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out


class Sandbox:
    backend = "base"

    def run(self, code: str, files: dict[str, Path] | None = None, timeout: int = 300) -> SandboxResult:
        raise NotImplementedError

    @staticmethod
    def _prepare(code: str, files: dict[str, Path] | None) -> Path:
        work = Path(tempfile.mkdtemp(prefix="trustml_sbx_"))
        (work / "main.py").write_text(code, encoding="utf-8")
        for name, src in (files or {}).items():
            shutil.copy(src, work / name)
        return work


class SubprocessSandbox(Sandbox):
    backend = "subprocess"

    def run(self, code, files=None, timeout=300):
        work = self._prepare(code, files)
        env = {k: v for k, v in os.environ.items() if k.upper() in {"PATH", "SYSTEMROOT", "TEMP", "TMP", "HOME", "USERPROFILE"}}
        env["PYTHONHASHSEED"] = "0"
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "main.py"],
                cwd=work, capture_output=True, text=True, timeout=timeout, env=env,
            )
            return SandboxResult(proc.returncode, proc.stdout, proc.stderr, False, self.backend)
        except subprocess.TimeoutExpired as exc:
            return SandboxResult(-1, exc.stdout or "", exc.stderr or "", True, self.backend)
        finally:
            shutil.rmtree(work, ignore_errors=True)


class DockerSandbox(Sandbox):
    backend = "docker"

    def __init__(self, image: str, memory: str, cpus: str):
        self.image, self.memory, self.cpus = image, memory, cpus

    def run(self, code, files=None, timeout=300):
        work = self._prepare(code, files)
        name = f"trustml-sbx-{uuid.uuid4().hex[:10]}"
        cmd = [
            "docker", "run", "--rm", "--pull", "never", "--name", name,
            "--network", "none",
            "--memory", self.memory, "--cpus", self.cpus, "--pids-limit", "256",
            "--mount", f"type=bind,src={work},dst=/work",
            "-w", "/work", self.image, "python", "main.py",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            if proc.returncode == 125:  # Docker itself failed (daemon/image), not the user code
                raise SandboxError(f"Docker could not start the sandbox container: {proc.stderr.strip()[:300]}")
            return SandboxResult(proc.returncode, proc.stdout, proc.stderr, False, self.backend)
        except subprocess.TimeoutExpired as exc:
            subprocess.run(["docker", "kill", name], capture_output=True)
            return SandboxResult(-1, exc.stdout or "", exc.stderr or "", True, self.backend)
        finally:
            shutil.rmtree(work, ignore_errors=True)


_STATUS_CACHE: dict = {"t": 0.0, "value": None}


def docker_status(max_age: float = 60.0) -> dict:
    """Is the Docker daemon reachable and is the sandbox image built? (cached for `max_age` s)"""
    import time

    if _STATUS_CACHE["value"] is not None and time.time() - _STATUS_CACHE["t"] < max_age:
        return _STATUS_CACHE["value"]
    _STATUS_CACHE.update(value=_docker_status(), t=time.time())
    return _STATUS_CACHE["value"]


docker_status.cache_clear = lambda: _STATUS_CACHE.update(value=None)  # type: ignore[attr-defined]


def _docker_status() -> dict:
    image = get_settings().sandbox_image
    if shutil.which("docker") is None:
        return {"daemon": False, "image": False, "reason": "docker CLI not found"}
    try:
        info = subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"],
                              capture_output=True, text=True, timeout=15)
        if info.returncode != 0 or not info.stdout.strip():
            return {"daemon": False, "image": False, "reason": "Docker daemon not running"}
        # `docker image inspect` is flaky on some Docker Desktop setups; `docker images -q` is not
        found = False
        for _ in range(2):
            img = subprocess.run(["docker", "images", "-q", image], capture_output=True, text=True, timeout=30)
            if img.returncode == 0 and img.stdout.strip():
                found = True
                break
        if not found:
            return {"daemon": True, "image": False,
                    "reason": f"image {image} not built (docker build -t {image} -f docker/sandbox.Dockerfile .)"}
        return {"daemon": True, "image": True, "reason": "ok"}
    except (subprocess.TimeoutExpired, OSError) as exc:
        return {"daemon": False, "image": False, "reason": str(exc)}


def get_sandbox() -> Sandbox:
    """Docker sandbox, or SandboxError. SANDBOX=subprocess is an explicit opt-out (no isolation)."""
    s = get_settings()
    if s.sandbox == "subprocess":
        return SubprocessSandbox()
    status = docker_status()
    if status["daemon"] and status["image"]:
        return DockerSandbox(s.sandbox_image, s.sandbox_memory, s.sandbox_cpus)
    raise SandboxError(f"Docker sandbox unavailable: {status['reason']}. Start Docker Desktop and build the "
                       f"image (scripts\\build_sandbox.ps1), or turn off 'Verify reproducible script'.")


def sandbox_label() -> str:
    """What get_sandbox() would use right now, for the UI (never raises)."""
    s = get_settings()
    if s.sandbox == "subprocess":
        return "subprocess (no isolation, chosen in settings)"
    st = docker_status()
    if st["daemon"] and st["image"]:
        return "docker"
    return "unavailable"


DOCKERFILE = ROOT / "docker" / "sandbox.Dockerfile"
