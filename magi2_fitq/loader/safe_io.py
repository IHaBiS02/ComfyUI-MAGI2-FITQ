# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Cross-platform zero-mmap positional file I/O and safetensors readers (POSIX + Windows).

Avoids `safetensors.safe_open(..., framework="pt")` / `torch.UntypedStorage.from_file()` memory
mapping on Windows, which triggers native `0xC0000005` Access Violations on 24–152 GB checkpoints.
On POSIX, delegates directly to stateless `os.pread`. On Windows, uses 64-bit `kernel32.ReadFile`
with `OVERLAPPED` (`Offset` + `OffsetHigh`) directly into preallocated buffers under a bounded
per-fd lock table (with locked `os.lseek` + `os.read` fallback when emulated in tests).
"""

from __future__ import annotations

import ctypes
import json
import math
import os
from pathlib import Path
import struct
import threading
from typing import Any, Optional

import torch

O_RDONLY_BIN: int = os.O_RDONLY | getattr(os, "O_BINARY", 0)
SUPPORTS_POSITIONAL_FD_READ: bool = hasattr(os, "pread") or os.name == "nt"
MAX_SAFETENSORS_HEADER_BYTES: int = 100 * 1024 * 1024

_WIN_ERROR_HANDLE_EOF: int = 38
_WIN_MAX_CHUNK_BYTES: int = 16 << 20  # 16 MiB per ReadFile call (< DWORD max)
_FD_LOCKS: tuple[threading.Lock, ...] = tuple(threading.Lock() for _ in range(64))

_WIN_READFILE_LOCK = threading.Lock()
_WIN_READFILE_PROBED: bool = False
_WIN_READFILE_FN: Optional[Any] = None


class _WinOverlapped(ctypes.Structure):
    """Exact Win32 `OVERLAPPED` layout (32 bytes on x64, 20 bytes on x86) for 64-bit file offsets."""

    _fields_ = [
        ("Internal", ctypes.c_size_t),
        ("InternalHigh", ctypes.c_size_t),
        ("Offset", ctypes.c_uint32),
        ("OffsetHigh", ctypes.c_uint32),
        ("hEvent", ctypes.c_void_p),
    ]


class _WinMemoryStatusEx(ctypes.Structure):
    """Exact Win32 `MEMORYSTATUSEX` layout for `kernel32.GlobalMemoryStatusEx`."""

    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


def _get_win_readfile() -> Optional[Any]:
    global _WIN_READFILE_PROBED, _WIN_READFILE_FN
    if _WIN_READFILE_PROBED:
        return _WIN_READFILE_FN
    with _WIN_READFILE_LOCK:
        if _WIN_READFILE_PROBED:
            return _WIN_READFILE_FN
        _WIN_READFILE_PROBED = True
        if os.name != "nt":
            return None
        try:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            fn = k32.ReadFile
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(_WinOverlapped),
            ]
            fn.restype = ctypes.c_int
            _WIN_READFILE_FN = fn
        except (OSError, AttributeError):
            _WIN_READFILE_FN = None
        return _WIN_READFILE_FN


def _win_memory_status() -> Optional[tuple[int, int]]:
    """Return `(total_phys_bytes, avail_phys_bytes)` on Windows via `GlobalMemoryStatusEx`, else None."""
    if os.name != "nt":
        return None
    try:
        st = _WinMemoryStatusEx()
        st.dwLength = ctypes.sizeof(_WinMemoryStatusEx)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_WinMemoryStatusEx)]
        k32.GlobalMemoryStatusEx.restype = ctypes.c_int
        if k32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return int(st.ullTotalPhys), int(st.ullAvailPhys)
    except (OSError, AttributeError):
        pass
    return None


def _win_readfile_into_once(fd: int, slice_mv: memoryview, file_offset: int) -> int:
    """Read up to `len(slice_mv)` bytes at 64-bit `file_offset` into `slice_mv` without mmap."""
    n_req = len(slice_mv)
    if n_req == 0:
        return 0
    if file_offset < 0:
        raise ValueError(f"Negative file offset in positional read: {file_offset}")

    readfile_fn = _get_win_readfile()
    lock = _FD_LOCKS[int(fd) & 63]
    with lock:
        if readfile_fn is not None:
            import msvcrt

            handle = msvcrt.get_osfhandle(fd)
            c_buf = (ctypes.c_char * n_req).from_buffer(slice_mv)
            ov = _WinOverlapped()
            ov.Offset = int(file_offset) & 0xFFFFFFFF
            ov.OffsetHigh = (int(file_offset) >> 32) & 0xFFFFFFFF
            bytes_read = ctypes.c_uint32(0)
            ok = readfile_fn(
                ctypes.c_void_p(handle),
                ctypes.c_void_p(ctypes.addressof(c_buf)),
                ctypes.c_uint32(n_req),
                ctypes.byref(bytes_read),
                ctypes.byref(ov),
            )
            if not ok:
                err = ctypes.get_last_error()
                if err == _WIN_ERROR_HANDLE_EOF:
                    return 0
                raise OSError(err, ctypes.FormatError(err))
            return int(bytes_read.value)

        # Fallback when `os.pread` is absent and Win32 `ReadFile` is unavailable (e.g. unit-test emulation).
        os.lseek(fd, int(file_offset), os.SEEK_SET)
        chunk = os.read(fd, n_req)
        got = len(chunk)
        if got > 0:
            slice_mv[:got] = chunk
        return got


def pread_fd_chunk(fd: int, nbytes: int, file_offset: int) -> bytes:
    """Stateless 64-bit positional read returning up to `nbytes` bytes from `fd` at `file_offset`."""
    if nbytes <= 0:
        return b""
    if hasattr(os, "pread"):
        return os.pread(fd, nbytes, file_offset)
    n_req = min(int(nbytes), _WIN_MAX_CHUNK_BYTES)
    buf = bytearray(n_req)
    got = _win_readfile_into_once(fd, memoryview(buf), file_offset)
    return bytes(buf[:got])


def pread_fd_range_exact(
    fd: int,
    mv: memoryview,
    file_offset: int,
    start: int,
    end: int,
    *,
    chunk_bytes: int = 16 << 20,
    stop_event: Optional[threading.Event] = None,
) -> None:
    """Fill `mv[start:end]` from `[file_offset + start, file_offset + end)` on `fd` with zero mmap."""
    has_os_pread = hasattr(os, "pread")
    step_limit = max(1, int(chunk_bytes))
    if not has_os_pread:
        step_limit = min(step_limit, _WIN_MAX_CHUNK_BYTES)
    done = start
    while done < end:
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError(f"Aborted pinned shard read on fd={fd}")
        n_req = min(step_limit, end - done)
        if has_os_pread:
            chunk = os.pread(fd, n_req, file_offset + done)
            if not chunk:
                raise EOFError(f"Unexpected short read on pinned fd={fd}: read {done} of {end} bytes")
            mv[done : done + len(chunk)] = chunk
            done += len(chunk)
        else:
            got = _win_readfile_into_once(fd, mv[done : done + n_req], file_offset + done)
            if got <= 0:
                raise EOFError(f"Unexpected short read on pinned fd={fd}: read {done} of {end} bytes")
            done += got


def parse_json_no_duplicates(raw_text: str) -> Any:
    """Parse JSON while strictly rejecting duplicate keys."""

    def _reject_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate key in safetensors header: {k!r}")
            out[k] = v
        return out

    return json.loads(raw_text, object_pairs_hook=_reject_dups)


def _build_st_dtype_map() -> dict[str, torch.dtype]:
    m: dict[str, torch.dtype] = {
        "F64": torch.float64,
        "F32": torch.float32,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "I64": torch.int64,
        "I32": torch.int32,
        "I16": torch.int16,
        "I8": torch.int8,
        "U8": torch.uint8,
        "BOOL": torch.bool,
    }
    for st_name, attr in (
        ("U32", "uint32"),
        ("U16", "uint16"),
        ("U64", "uint64"),
        ("F8_E4M3", "float8_e4m3fn"),
        ("F8_E5M2", "float8_e5m2"),
    ):
        dt = getattr(torch, attr, None)
        if dt is not None:
            m[st_name] = dt
    return m


ST_DTYPE_TO_TORCH: dict[str, torch.dtype] = _build_st_dtype_map()


def _require_strict_int(val: Any, label: str, *, min_val: Optional[int] = None, max_val: Optional[int] = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Invalid integer for {label}: {val!r}")
    if min_val is not None and val < min_val:
        raise ValueError(f"Value for {label} ({val}) < min {min_val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"Value for {label} ({val}) > max {max_val}")
    return val


def read_safetensors_metadata(path: str | Path) -> dict[str, str]:
    """Read ONLY the safetensors `__metadata__` dict using standard binary file I/O (zero mmap)."""
    p = Path(path)
    file_size = int(p.stat().st_size)
    if file_size < 8:
        raise ValueError(f"Truncated safetensors file {p}: size={file_size}")
    with open(p, "rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header length in {p}")
        header_len = struct.unpack("<Q", raw_len)[0]
        if header_len <= 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES or 8 + header_len > file_size:
            raise ValueError(f"Invalid safetensors header length {header_len} in {p} (size={file_size})")
        hdr_bytes = fh.read(header_len)
        if len(hdr_bytes) != header_len:
            raise ValueError(f"Truncated safetensors header in {p}")
    raw_hdr = parse_json_no_duplicates(hdr_bytes.decode("utf-8"))
    if not isinstance(raw_hdr, dict):
        raise ValueError(f"Corrupt safetensors header in {p} (expected JSON object)")
    raw_meta = raw_hdr.get("__metadata__")
    if raw_meta is None:
        return {}
    if isinstance(raw_meta, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in raw_meta.items()):
        return dict(raw_meta)
    raise ValueError(f"Corrupt safetensors __metadata__ in {p} (expected str -> str mapping)")


class _ZeroMmapSlice:
    """Drop-in `safetensors` slice metadata object exposing `.get_dtype()` and `.get_shape()`."""

    __slots__ = ("_dtype_name", "_shape")

    def __init__(self, dtype_name: str, shape: tuple[int, ...]) -> None:
        self._dtype_name = dtype_name
        self._shape = shape

    def get_dtype(self) -> str:
        return self._dtype_name

    def get_shape(self) -> list[int]:
        return list(self._shape)


class ZeroMmapSafeTensorsReader:
    """Zero-mmap safetensors reader built on plain binary `seek` + `readinto` (never uses `UntypedStorage.from_file`).

    Drop-in replacement for `safe_open(path, framework="pt", device="cpu")` supporting `.metadata()`,
    `.keys()`, `.get_meta()`, `.get_slice()`, and `.get_tensor()` without mapping multi-100 GB files
    into Windows virtual memory.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        stop_event: Optional[threading.Event] = None,
    ) -> None:
        self.path = Path(path)
        self.stop_event = stop_event
        self._io_lock = threading.Lock()
        self._fh = open(self.path, "rb")
        try:
            st = os.fstat(self._fh.fileno())
            self.file_size = int(st.st_size)
            if self.file_size < 8:
                raise ValueError(f"Truncated safetensors file {self.path}: size={self.file_size}")
            raw_len = self._fh.read(8)
            if len(raw_len) != 8:
                raise ValueError(f"Truncated safetensors header length in {self.path}")
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len <= 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES or 8 + header_len > self.file_size:
                raise ValueError(
                    f"Invalid safetensors header length {header_len} for {self.path} (size={self.file_size})"
                )
            hdr_bytes = self._fh.read(header_len)
            if len(hdr_bytes) != header_len:
                raise ValueError(f"Truncated safetensors header in {self.path}")
            raw_hdr = parse_json_no_duplicates(hdr_bytes.decode("utf-8"))
            if not isinstance(raw_hdr, dict):
                raise ValueError(f"Corrupt safetensors header in {self.path} (expected JSON object)")
            self.data_base = 8 + header_len
            raw_meta = raw_hdr.get("__metadata__")
            if raw_meta is None:
                self._metadata: dict[str, str] = {}
            elif isinstance(raw_meta, dict) and all(
                isinstance(mk, str) and isinstance(mv, str) for mk, mv in raw_meta.items()
            ):
                self._metadata = dict(raw_meta)
            else:
                raise ValueError(f"Corrupt safetensors __metadata__ in {self.path}")

            self._entries: dict[str, tuple[torch.dtype, tuple[int, ...], int, int]] = {}
            self._dtype_names: dict[str, str] = {}
            data_limit = self.file_size - self.data_base
            spans: list[tuple[int, int, str]] = []
            for k, meta in raw_hdr.items():
                if k == "__metadata__":
                    continue
                if not isinstance(meta, dict):
                    raise ValueError(f"Corrupt safetensors entry metadata for {k!r} in {self.path}")
                dt_name = meta.get("dtype")
                if dt_name not in ST_DTYPE_TO_TORCH:
                    raise ValueError(f"Unsupported safetensors dtype {dt_name!r} for {k!r} in {self.path}")
                dt = ST_DTYPE_TO_TORCH[dt_name]
                raw_shape = meta.get("shape")
                if not isinstance(raw_shape, list):
                    raise ValueError(f"Invalid safetensors shape for {k!r} in {self.path}: {raw_shape!r}")
                shape = tuple(_require_strict_int(d, f"{k}.shape[{i}]", min_val=0) for i, d in enumerate(raw_shape))
                offsets = meta.get("data_offsets")
                if not isinstance(offsets, list) or len(offsets) != 2:
                    raise ValueError(f"Invalid safetensors data_offsets for {k!r} in {self.path}: {offsets!r}")
                start = _require_strict_int(offsets[0], f"{k}.data_offsets[0]", min_val=0)
                end = _require_strict_int(offsets[1], f"{k}.data_offsets[1]", min_val=start, max_val=data_limit)
                expected_nbytes = int(math.prod(shape)) * int(dt.itemsize)
                if (end - start) != expected_nbytes:
                    raise ValueError(
                        f"Safetensors byte span mismatch for {k!r} in {self.path}: "
                        f"span={end - start} != expected {expected_nbytes}"
                    )
                self._entries[k] = (dt, shape, start, end)
                self._dtype_names[k] = str(dt_name)
                if end > start:
                    spans.append((start, end, k))
            spans.sort(key=lambda item: (item[0], item[1]))
            for i in range(1, len(spans)):
                if spans[i][0] < spans[i - 1][1]:
                    raise ValueError(
                        f"Overlapping safetensors data spans in {self.path} between {spans[i - 1][2]!r} "
                        f"[{spans[i - 1][0]}, {spans[i - 1][1]}) and {spans[i][2]!r} [{spans[i][0]}, {spans[i][1]})"
                    )
        except BaseException:
            self._fh.close()
            raise

    def metadata(self) -> dict[str, str]:
        return dict(self._metadata)

    def keys(self) -> list[str]:
        return list(self._entries.keys())

    def get_meta(self, key: str) -> tuple[str, tuple[int, ...], int, int]:
        _, shape, start, end = self._entries[key]
        return self._dtype_names[key], shape, start, end

    def get_slice(self, key: str) -> _ZeroMmapSlice:
        _, shape, _, _ = self._entries[key]
        return _ZeroMmapSlice(self._dtype_names[key], shape)

    def get_tensor(self, key: str) -> torch.Tensor:
        dt, shape, start, end = self._entries[key]
        nbytes = end - start
        if nbytes == 0:
            return torch.empty(shape, dtype=dt)
        buf = bytearray(nbytes)
        mv = memoryview(buf)
        done = 0
        chunk_sz = _WIN_MAX_CHUNK_BYTES
        with self._io_lock:
            self._fh.seek(self.data_base + start)
            while done < nbytes:
                if self.stop_event is not None and self.stop_event.is_set():
                    raise InterruptedError(f"Aborted zero-mmap read of {self.path}")
                n_req = min(chunk_sz, nbytes - done)
                got = self._fh.readinto(mv[done : done + n_req])
                if not got:
                    raise EOFError(
                        f"Unexpected short read on {self.path} for {key!r}: read {done} of {nbytes} bytes"
                    )
                done += int(got)
        return torch.frombuffer(buf, dtype=dt).reshape(shape)

    def close(self) -> None:
        self._fh.close()

    def __enter__(self) -> "ZeroMmapSafeTensorsReader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
