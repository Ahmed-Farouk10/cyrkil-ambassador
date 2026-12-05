"""Provenance for an evaluation run: hardware, software, model files, dataset files.

Everything here is measured from the machine and the files at hand, never typed in.
"""

import hashlib
import importlib.metadata as md
import json
import os
import platform
import subprocess
import threading
from pathlib import Path

PACKAGES = ["faster-whisper", "ctranslate2", "av", "numpy", "onnxruntime", "websockets", "pydantic"]
SECRET_MARKERS = ("SECRET", "TOKEN", "KEY", "CERT", "PASSWORD")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _run(*cmd: str) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=True)  # noqa: S603
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def _ram_gib() -> float | None:
    if os.name == "nt":
        import ctypes

        class Mem(ctypes.Structure):
            _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong)
                for n in ("total", "avail", "ptot", "pavail", "vtot", "vavail", "ext")
            ]

        m = Mem()
        m.len = ctypes.sizeof(Mem)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))  # type: ignore[attr-defined]
        return round(m.total / 2**30, 1)
    try:
        return round(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30, 1)
    except (ValueError, OSError):
        return None


def gpu_query(fields: str) -> list[list[str]]:
    out = _run("nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits")
    return [[c.strip() for c in line.split(",")] for line in out.splitlines()] if out else []


def hardware() -> dict:
    gpus = gpu_query("name,memory.total,driver_version")
    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu": platform.processor() or platform.machine(),
        "cpu_threads": os.cpu_count(),
        "ram_gib": _ram_gib(),
        "gpus": [{"name": n, "memory_mib": int(m), "driver": d} for n, m, d in gpus],
    }


def packages() -> dict:
    out = {}
    for name in PACKAGES:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = None
    return out


def git_state(root: Path) -> dict:
    commit = _run("git", "-C", str(root), "rev-parse", "HEAD")
    dirty = _run(  # the evidence output itself must not count as a modification
        "git", "-C", str(root), "status", "--porcelain", "--",
        "stt", "eval", "capture", ":(exclude)eval/evidence/runs",
    )  # fmt: skip
    return {"commit": commit, "dirty": bool(dirty)}


def env_settings() -> dict:
    """STT_*/VAD_* settings that change results; credential-like names are left out."""
    return {
        k: v
        for k, v in sorted(os.environ.items())
        if k.startswith(("STT_", "VAD_", "VOXTRAL_")) and not any(m in k for m in SECRET_MARKERS)
    }


def model_files(engine) -> dict:
    """Model identity and sha256 of every weight file, where this host can see them."""
    if engine.name == "whisper":
        from faster_whisper.utils import download_model

        path = Path(download_model(engine.model_name, local_files_only=True))
        parts = path.parts
        repo = parts[parts.index("snapshots") - 1].removeprefix("models--").replace("--", "/")
        files = {p.name: sha256_file(p) for p in sorted(path.iterdir()) if p.is_file()}
        return {"id": repo, "revision": path.name, "files_sha256": files}
    return {
        "id": getattr(engine, "model", engine.name),
        "revision": None,
        "files_sha256": None,
        "note": "served by an external server (vLLM); weights are not visible to, or hashed on, "
        "this host: record them on the serving host",
    }


def dataset_files(manifest: Path, items: list[dict]) -> dict:
    meta_path = manifest.with_name("manifest.meta.json")
    meta = json.loads(meta_path.read_text("utf-8")) if meta_path.exists() else None
    shas = {it["audio"]: sha256_file(manifest.parent / it["audio"]) for it in items}
    digest = hashlib.sha256("".join(f"{k}:{v}\n" for k, v in sorted(shas.items())).encode())
    return {
        "manifest": manifest.name,
        "manifest_sha256": sha256_file(manifest),
        "meta": meta,
        "files": len(shas),
        "files_digest_sha256": digest.hexdigest(),
        "audio_sha256": shas,
    }


class GpuSampler:
    """Polls nvidia-smi at 1 Hz; reports the baseline before the run and the peak during it."""

    def __init__(self) -> None:
        self.baseline_mib: int | None = None
        self.peak_mib: int | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _sample(self) -> int | None:
        rows = gpu_query("memory.used")
        return int(rows[0][0]) if rows else None

    def _loop(self) -> None:
        while not self._stop.wait(1.0):
            used = self._sample()
            if used is not None:
                self.peak_mib = max(self.peak_mib or 0, used)

    def __enter__(self) -> "GpuSampler":
        self.baseline_mib = self.peak_mib = self._sample()
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def result(self) -> dict:
        grown = None if self.peak_mib is None else self.peak_mib - (self.baseline_mib or 0)
        return {
            "baseline_mib": self.baseline_mib,
            "peak_mib": self.peak_mib,
            "growth_mib": grown,
            "note": "whole-GPU memory.used sampled at 1 Hz; growth includes the model "
            "load and any other process that started during the run",
        }
