#!/usr/bin/env python3
"""Fetch & extract official NVIDIA GSP firmware blobs matching open-gpu-kernel-modules version.mk.

Streams NVIDIA-Linux-x86_64-<VERSION>.run directly from download.nvidia.com without executing the
Linux installer and extracts firmware/*.bin into <out-dir>.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FALLBACK_REQUIRED_BLOBS = ("gsp_ga10x.bin", "gsp_tu10x.bin")


def parse_required_blobs(ogkm_root: Path) -> tuple[str, ...]:
    fw_hdr = ogkm_root / "kernel-open" / "common" / "inc" / "nv-firmware.h"
    if fw_hdr.is_file():
        names = re.findall(r'NV_FIRMWARE_DECLARE_GSP\("([^"]+)"\)', fw_hdr.read_text(encoding="utf-8"))
        if names:
            return tuple(f"{n}.bin" for n in names)
    return FALLBACK_REQUIRED_BLOBS


def parse_version_mk(ogkm_root: Path) -> str:
    ver_mk = ogkm_root / "version.mk"
    m = re.search(r"^\s*NVIDIA_VERSION\s*=\s*(\S+)", ver_mk.read_text(encoding="utf-8"), re.M)
    if not m:
        raise RuntimeError(f"Could not parse NVIDIA_VERSION from {ver_mk}")
    return m.group(1)


def missing_blobs(directory: Path, names: tuple[str, ...]) -> list[str]:
    return [name for name in names if not (directory / name).is_file() or (directory / name).stat().st_size == 0]


def is_cached(out_dir: Path, version: str, required_blobs: tuple[str, ...]) -> bool:
    marker = out_dir / ".version"
    if not marker.exists() or marker.read_text(encoding="utf-8").strip() != version:
        return False
    return not missing_blobs(out_dir, required_blobs)


def skip_makeself_header(stream: io.BufferedIOBase) -> tuple[int, bytes]:
    """Read the makeself shell prefix up to line `skip` and return (skip_lines, leftover_payload_bytes)."""
    buf = bytearray()
    skip_lines = None
    newlines = 0

    while True:
        chunk = stream.read(65536)
        if not chunk:
            raise RuntimeError("Unexpected EOF while parsing NVIDIA .run header")
        start_idx = len(buf)
        buf.extend(chunk)

        if skip_lines is None:
            head_end = min(len(buf), 8192)
            m = re.search(rb"^skip=(\d+)\r?$", bytes(buf[:head_end]), re.M)
            if m:
                skip_lines = int(m.group(1))

        if skip_lines is not None:
            # Count newlines from start to locate exact payload byte offset after (skip_lines - 1) '\n'
            pos = 0
            newlines = 0
            target = skip_lines - 1
            while newlines < target:
                idx = buf.find(b"\n", pos)
                if idx == -1:
                    break
                pos = idx + 1
                newlines += 1
            if newlines == target:
                return skip_lines, bytes(buf[pos:])
        elif start_idx > 65536:
            raise RuntimeError("Could not find makeself skip= header in NVIDIA .run")


class PrefixedReader(io.RawIOBase):
    """Combines leftover bytes already read from the makeself header with the remaining HTTP stream."""

    def __init__(self, prefix: bytes, stream: io.BufferedIOBase) -> None:
        self._prefix = memoryview(prefix)
        self._pos = 0
        self._stream = stream

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        if self._pos < len(self._prefix):
            if size is None or size < 0:
                rem = self._prefix[self._pos :].tobytes()
                self._pos = len(self._prefix)
                return rem + self._stream.read()
            end = min(len(self._prefix), self._pos + size)
            out = self._prefix[self._pos : end].tobytes()
            self._pos = end
            return out
        return self._stream.read(size)

    def readinto(self, b: bytearray) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n


def extract_tar_stream(tar_stream: io.BufferedIOBase, out_dir: Path, required_blobs: tuple[str, ...]) -> list[Path]:
    extracted: list[Path] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=tar_stream, mode="r|") as tf:
        for member in tf:
            norm = member.name.lstrip("./")
            if not member.isfile():
                continue
            if not (norm.startswith("firmware/") and norm.endswith(".bin")):
                continue
            fname = Path(norm).name
            dest = out_dir / fname
            tmp = out_dir / f".{fname}.tmp"
            src = tf.extractfile(member)
            if src is None:
                continue
            h = hashlib.sha256()
            with open(tmp, "wb") as f:
                while True:
                    block = src.read(1024 * 1024)
                    if not block:
                        break
                    f.write(block)
                    h.update(block)
            tmp.replace(dest)
            size_mib = dest.stat().st_size / (1024 * 1024)
            print(f"  [FW  ] {fname:20s} ({size_mib:6.2f} MiB, sha256={h.hexdigest()[:16]}...)")
            extracted.append(dest)
            if all((out_dir / req).is_file() for req in required_blobs):
                break
    return extracted


def extract_from_zstd_stream(zstd_stream: io.RawIOBase, out_dir: Path, required_blobs: tuple[str, ...]) -> list[Path]:
    # Backend 1: Python zstandard (Windows venv / pip)
    try:
        import zstandard as zstd  # type: ignore

        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(zstd_stream, closefd=False) as reader:
            return extract_tar_stream(io.BufferedReader(reader, buffer_size=1024 * 1024), out_dir, required_blobs)
    except ImportError:
        pass

    # Backend 2: zstd CLI (macOS Homebrew Intel/Apple Silicon / Linux)
    zstd_bin = shutil.which("zstd")
    if not zstd_bin:
        for candidate in ("/opt/homebrew/bin/zstd", "/usr/local/bin/zstd"):
            if Path(candidate).exists():
                zstd_bin = candidate
                break
    if zstd_bin:
        proc = subprocess.Popen(
            [zstd_bin, "-dc", "-"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdin is not None and proc.stdout is not None

        import threading

        def pump() -> None:
            try:
                while True:
                    chunk = zstd_stream.read(1024 * 1024)
                    if not chunk:
                        break
                    proc.stdin.write(chunk)
            except BrokenPipeError:
                pass
            finally:
                try:
                    proc.stdin.close()
                except OSError:
                    pass

        t = threading.Thread(target=pump, daemon=True)
        t.start()
        extracted = extract_tar_stream(proc.stdout, out_dir, required_blobs)
        proc.stdout.close()
        proc.terminate()
        t.join(timeout=5)
        rc = proc.wait()
        if rc != 0 and not extracted:
            err = proc.stderr.read().decode("utf-8", "ignore") if proc.stderr else ""
            raise RuntimeError(f"zstd decompression failed (rc={rc}): {err}")
        return extracted

    # Backend 3: macOS native /usr/bin/tar (libarchive supports zstd directly)
    tar_bin = shutil.which("tar") or "/usr/bin/tar"
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [tar_bin, "-xf", "-", "-C", str(out_dir), "--include", "*firmware/*.bin"],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None
    try:
        while True:
            chunk = zstd_stream.read(1024 * 1024)
            if not chunk:
                break
            proc.stdin.write(chunk)
    except BrokenPipeError:
        pass
    finally:
        proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        err = proc.stderr.read().decode("utf-8", "ignore") if proc.stderr else ""
        raise RuntimeError(f"tar extraction failed (rc={rc}): {err}")
    for nested in list(out_dir.rglob("*.bin")):
        if nested.parent != out_dir:
            nested.replace(out_dir / nested.name)
    fw_sub = out_dir / "firmware"
    if fw_sub.is_dir():
        shutil.rmtree(fw_sub, ignore_errors=True)
    return sorted(out_dir.glob("*.bin"))


def open_url_stream(url: str):
    """Stream URL using native curl on macOS/POSIX (Keychain TLS + retries), or urllib on Windows."""
    curl_bin = None if os.name == "nt" else (shutil.which("curl") or ("/usr/bin/curl" if Path("/usr/bin/curl").exists() else None))
    if curl_bin:
        proc = subprocess.Popen(
            [
                curl_bin,
                "-fsSL",
                "--retry", "3",
                "--retry-delay", "2",
                "--connect-timeout", "30",
                "-A", "NVDriver-Builder/1.0",
                url,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdout is not None
        return proc, proc.stdout
    req = urllib.request.Request(url, headers={"User-Agent": "NVDriver-Builder/1.0"})
    resp = urllib.request.urlopen(req, timeout=120)
    return None, resp


def fetch_and_extract(version: str, out_dir: Path, required_blobs: tuple[str, ...]) -> list[Path]:
    mirrors = (
        f"https://us.download.nvidia.com/XFree86/Linux-x86_64/{version}/NVIDIA-Linux-x86_64-{version}.run",
        f"https://download.nvidia.com/XFree86/Linux-x86_64/{version}/NVIDIA-Linux-x86_64-{version}.run",
    )
    last_err: Exception | None = None
    for url in mirrors:
        print(f"=== Streaming NVIDIA {version} GSP firmware from {url} ===")
        proc = None
        stream = None
        try:
            proc, stream = open_url_stream(url)
            skip_lines, prefix = skip_makeself_header(stream)
            magic = prefix[:4]
            if magic != b"\x28\xb5\x2f\xfd":
                raise RuntimeError(f"Unexpected payload magic {magic.hex()} after skip={skip_lines} (expected zstd)")
            zstd_stream = PrefixedReader(prefix, stream)
            return extract_from_zstd_stream(zstd_stream, out_dir, required_blobs)
        except Exception as exc:
            err_detail = ""
            if proc is not None and proc.stderr is not None:
                try:
                    proc.terminate()
                    err_detail = proc.stderr.read().decode("utf-8", "ignore").strip()
                except Exception:
                    pass
            msg = f"{exc} ({err_detail})" if err_detail else str(exc)
            print(f"  [WARN] Mirror failed ({url}): {msg}", file=sys.stderr)
            last_err = RuntimeError(msg)
        finally:
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
            if proc is not None:
                try:
                    proc.terminate()
                    proc.wait(timeout=5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
    raise RuntimeError(f"Failed to fetch NVIDIA {version} GSP firmware from all mirrors: {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch & extract NVIDIA GSP firmware blobs for NVRMOpen.kext.")
    parser.add_argument("--ogkm-root", default=os.environ.get("OGKM_ROOT", str(ROOT / "open-gpu-kernel-modules")))
    parser.add_argument("--out-dir", default=os.environ.get("NVRM_FIRMWARE_DIR", str(ROOT / "firmware")))
    parser.add_argument("--version", default=None, help="Override NVIDIA driver version (default: from version.mk)")
    parser.add_argument("--force", action="store_true", help="Re-download even if cached")
    args = parser.parse_args()

    ogkm_root = Path(args.ogkm_root)
    version = args.version or parse_version_mk(ogkm_root)
    required_blobs = parse_required_blobs(ogkm_root)
    out_dir = Path(args.out_dir).resolve()

    if not args.force and is_cached(out_dir, version, required_blobs):
        blobs = sorted(p.name for p in out_dir.glob("*.bin"))
        print(f"[FW  ] Cached NVIDIA {version} GSP firmware in {out_dir} ({', '.join(blobs)})")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        staging = Path(tmp)
        fetch_and_extract(version, staging, required_blobs)
        missing = missing_blobs(staging, required_blobs)
        if missing:
            raise SystemExit(f"FAIL: Missing or empty firmware blobs: {missing}")

        marker = out_dir / ".version"
        marker.unlink(missing_ok=True)
        for name in required_blobs:
            (staging / name).replace(out_dir / name)
        marker.write_text(f"{version}\n", encoding="utf-8")
    print(f"=== Extracted {len(required_blobs)} firmware blobs for NVIDIA {version} into {out_dir} ===")


if __name__ == "__main__":
    main()
