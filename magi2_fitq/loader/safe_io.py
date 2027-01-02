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
_WIN_ERROR_IO_PENDING: int = 997
_WIN_GENERIC_READ: int = 0x80000000
_WIN_FILE_SHARE_ALL: int = 0x00000001 | 0x00000002 | 0x00000004
_WIN_FILE_FLAG_NO_BUFFERING: int = 0x20000000
_WIN_FILE_FLAG_OVERLAPPED: int = 0x40000000
_WIN_MEM_COMMIT_RESERVE: int = 0x1000 | 0x2000
_WIN_MEM_RELEASE: int = 0x8000
_WIN_PAGE_READWRITE: int = 0x04
_WIN_INVALID_HANDLE_VALUE: int = (1 << (ctypes.sizeof(ctypes.c_void_p) * 8)) - 1
_WIN_DIRECT_ALIGN: int = 4096
_WIN_MAX_CHUNK_BYTES: int = 16 << 20  # 16 MiB per ReadFile call (< DWORD max)
_FD_LOCKS: tuple[threading.Lock, ...] = tuple(threading.Lock() for _ in range(64))

_WIN_READFILE_LOCK = threading.Lock()
_WIN_READFILE_PROBED: bool = False
_WIN_READFILE_FN: Optional[Any] = None
_WIN_K32_LOCK = threading.Lock()
_WIN_K32_PROBED: bool = False
_WIN_K32_API: Optional[dict[str, Any]] = None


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


def _get_win_k32_api() -> Optional[dict[str, Any]]:
    """Lazily bind Win32 `kernel32` functions needed for unbuffered OVERLAPPED I/O & VirtualAlloc slabs."""
    global _WIN_K32_PROBED, _WIN_K32_API
    if _WIN_K32_PROBED:
        return _WIN_K32_API
    with _WIN_K32_LOCK:
        if _WIN_K32_PROBED:
            return _WIN_K32_API
        _WIN_K32_PROBED = True
        if os.name != "nt":
            return None
        try:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)

            readfile = k32.ReadFile
            readfile.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(_WinOverlapped),
            ]
            readfile.restype = ctypes.c_int

            reopen = k32.ReOpenFile
            reopen.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
            reopen.restype = ctypes.c_void_p

            get_ov = k32.GetOverlappedResult
            get_ov.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_WinOverlapped),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_int,
            ]
            get_ov.restype = ctypes.c_int

            create_event = k32.CreateEventW
            create_event.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_wchar_p]
            create_event.restype = ctypes.c_void_p

            reset_event = k32.ResetEvent
            reset_event.argtypes = [ctypes.c_void_p]
            reset_event.restype = ctypes.c_int

            close_handle = k32.CloseHandle
            close_handle.argtypes = [ctypes.c_void_p]
            close_handle.restype = ctypes.c_int

            valloc = k32.VirtualAlloc
            valloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32]
            valloc.restype = ctypes.c_void_p

            vfree = k32.VirtualFree
            vfree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
            vfree.restype = ctypes.c_int

            _WIN_K32_API = {
                "ReadFile": readfile,
                "ReOpenFile": reopen,
                "GetOverlappedResult": get_ov,
                "CreateEventW": create_event,
                "ResetEvent": reset_event,
                "CloseHandle": close_handle,
                "VirtualAlloc": valloc,
                "VirtualFree": vfree,
            }
        except (OSError, AttributeError):
            _WIN_K32_API = None
        return _WIN_K32_API


def _win_virtual_free(addr: int, vfree_fn: Optional[Any] = None) -> None:
    if not addr:
        return
    fn = vfree_fn
    if fn is None:
        api = _get_win_k32_api()
        fn = api["VirtualFree"] if api is not None else None
    if fn is not None:
        try:
            fn(ctypes.c_void_p(addr), ctypes.c_size_t(0), ctypes.c_uint32(_WIN_MEM_RELEASE))
        except Exception:
            pass


def _win_close_handle(handle: int, close_fn: Optional[Any] = None) -> None:
    if not handle or handle == _WIN_INVALID_HANDLE_VALUE:
        return
    fn = close_fn
    if fn is None:
        api = _get_win_k32_api()
        fn = api["CloseHandle"] if api is not None else None
    if fn is not None:
        try:
            fn(ctypes.c_void_p(handle))
        except Exception:
            pass


class _WinVirtualMemOwner:
    """Lifetime anchor for a `VirtualAlloc` region; guarantees `VirtualFree` fires ONLY after all views die."""

    __slots__ = ("addr", "capacity", "_finalizer", "__weakref__")

    def __init__(self, addr: int, capacity: int, vfree_fn: Optional[Any] = None) -> None:
        import weakref

        self.addr = int(addr)
        self.capacity = int(capacity)
        self._finalizer = weakref.finalize(self, _win_virtual_free, self.addr, vfree_fn)


class WinAlignedSlab:
    """64 KiB-aligned `VirtualAlloc` slab with parallel pre-faulting and zero-copy lifetime-safe tensor views.

    - Satisfies Windows `FILE_FLAG_NO_BUFFERING` sector alignment (64 KiB >= 4096 B).
    - `make_buffer_view()` yields a `ctypes` array view pinned to `_owner`; `torch.frombuffer(view)`
      keeps `_owner` alive until every derived tensor slice is freed (use-after-free impossible).
    - `is_reusable()` checks a `weakref` to the last checked-out view so the pool NEVER overwrites
      a slab while any tensor slice still references it.
    """

    __slots__ = ("addr", "capacity", "_owner", "_last_view_ref")

    def __init__(self, size: int, *, prefault: bool = False, pool_executor: Optional[Any] = None) -> None:
        api = _get_win_k32_api()
        if api is None:
            raise OSError("Win32 VirtualAlloc API is unavailable on this platform")
        cap = max(_WIN_DIRECT_ALIGN, ((int(size) + _WIN_DIRECT_ALIGN - 1) // _WIN_DIRECT_ALIGN) * _WIN_DIRECT_ALIGN)
        raw_ptr = api["VirtualAlloc"](
            None,
            ctypes.c_size_t(cap),
            ctypes.c_uint32(_WIN_MEM_COMMIT_RESERVE),
            ctypes.c_uint32(_WIN_PAGE_READWRITE),
        )
        addr = int(raw_ptr or 0)
        if not addr:
            err = ctypes.get_last_error() if hasattr(ctypes, "get_last_error") else 0
            raise OSError(err, f"VirtualAlloc({cap} bytes) failed (err={err})")
        self.addr = addr
        self.capacity = cap
        self._owner = _WinVirtualMemOwner(addr, cap, api["VirtualFree"])
        self._last_view_ref: Optional[Any] = None
        if prefault and cap >= (64 << 20):
            # Touch physical pages once in parallel via C `memset` so subsequent reused steps pay 0 page faults.
            part = max(64 << 20, ((cap + 7) // 8 + _WIN_DIRECT_ALIGN - 1) & ~(_WIN_DIRECT_ALIGN - 1))
            if pool_executor is not None:
                futs = [
                    pool_executor.submit(ctypes.memset, addr + off, 0, min(part, cap - off))
                    for off in range(0, cap, part)
                ]
                for f in futs:
                    f.result()
            else:
                ctypes.memset(addr, 0, cap)

    def make_buffer_view(self) -> Any:
        import weakref

        arr = (ctypes.c_uint8 * self.capacity).from_address(self.addr)
        owner = self._owner
        weakref.finalize(arr, lambda _o=owner: None)
        self._last_view_ref = weakref.ref(arr)
        return arr

    def is_reusable(self) -> bool:
        return self._last_view_ref is None or self._last_view_ref() is None

    def close(self) -> None:
        # Drop our own reference; if no tensor views exist, `_owner` dies immediately and runs VirtualFree.
        self._last_view_ref = None
        self._owner = None  # type: ignore[assignment]


def win_overlapped_read_range_exact(
    handle: int,
    base_addr: int,
    file_offset: int,
    start: int,
    end: int,
    *,
    chunk_bytes: int = 4 << 20,
    stop_event: Optional[threading.Event] = None,
) -> None:
    """Lock-free concurrent Win32 `ReadFile` on a `FILE_FLAG_OVERLAPPED` handle directly into `base_addr`."""
    api = _get_win_k32_api()
    if api is None:
        raise OSError("Win32 OVERLAPPED ReadFile API is unavailable")
    readfile = api["ReadFile"]
    get_ov = api["GetOverlappedResult"]
    create_event = api["CreateEventW"]
    reset_event = api["ResetEvent"]
    close_handle = api["CloseHandle"]

    h_event = int(create_event(None, 1, 0, None) or 0)
    if not h_event:
        err = ctypes.get_last_error() if hasattr(ctypes, "get_last_error") else 0
        raise OSError(err, f"CreateEventW failed (err={err})")
    step_limit = max(_WIN_DIRECT_ALIGN, min(int(chunk_bytes), _WIN_MAX_CHUNK_BYTES))
    step_limit = ((step_limit + _WIN_DIRECT_ALIGN - 1) // _WIN_DIRECT_ALIGN) * _WIN_DIRECT_ALIGN
    try:
        done = start
        while done < end:
            if stop_event is not None and stop_event.is_set():
                raise InterruptedError(f"Aborted Win32 overlapped read on handle={handle}")
            n_req = min(step_limit, end - done)
            pos = file_offset + done
            reset_event(ctypes.c_void_p(h_event))
            ov = _WinOverlapped()
            ov.Offset = int(pos) & 0xFFFFFFFF
            ov.OffsetHigh = (int(pos) >> 32) & 0xFFFFFFFF
            ov.hEvent = ctypes.c_void_p(h_event)
            bytes_read = ctypes.c_uint32(0)
            ok = readfile(
                ctypes.c_void_p(handle),
                ctypes.c_void_p(base_addr + done),
                ctypes.c_uint32(n_req),
                ctypes.byref(bytes_read),
                ctypes.byref(ov),
            )
            if not ok:
                err = ctypes.get_last_error()
                if err == _WIN_ERROR_IO_PENDING:
                    if not get_ov(ctypes.c_void_p(handle), ctypes.byref(ov), ctypes.byref(bytes_read), 1):
                        err2 = ctypes.get_last_error()
                        if err2 == _WIN_ERROR_HANDLE_EOF:
                            got = 0
                        else:
                            raise OSError(err2, _format_win_err(err2))
                    else:
                        got = int(bytes_read.value)
                elif err == _WIN_ERROR_HANDLE_EOF:
                    got = 0
                else:
                    raise OSError(err, _format_win_err(err))
            else:
                got = int(bytes_read.value)
                if got == 0:
                    # Some drivers populate transferred byte count only through GetOverlappedResult.
                    if get_ov(ctypes.c_void_p(handle), ctypes.byref(ov), ctypes.byref(bytes_read), 1):
                        got = int(bytes_read.value)
            if got <= 0:
                raise EOFError(f"Unexpected short Win32 overlapped read: read {done} of {end} bytes")
            done += got
    finally:
        close_handle(ctypes.c_void_p(h_event))


def try_open_win_unbuffered_handle(fd: int, file_size: int) -> Optional[int]:
    """Open an independent `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` handle pinned to `fd` via `ReOpenFile`.

    Probes a single 4096B aligned read into a `VirtualAlloc` page so drives with >4K physical sectors
    or network/virtual filesystems fall back cleanly to standard buffered `ReadFile`.
    """
    api = _get_win_k32_api()
    if api is None:
        return None
    handle = 0
    try:
        import msvcrt

        orig_h = msvcrt.get_osfhandle(fd)
        raw_h = api["ReOpenFile"](
            ctypes.c_void_p(orig_h),
            ctypes.c_uint32(_WIN_GENERIC_READ),
            ctypes.c_uint32(_WIN_FILE_SHARE_ALL),
            ctypes.c_uint32(_WIN_FILE_FLAG_NO_BUFFERING | _WIN_FILE_FLAG_OVERLAPPED),
        )
        handle = int(raw_h or 0)
        if not handle or handle == _WIN_INVALID_HANDLE_VALUE:
            return None
        if int(file_size) >= _WIN_DIRECT_ALIGN:
            probe_slab = WinAlignedSlab(_WIN_DIRECT_ALIGN, prefault=False)
            try:
                win_overlapped_read_range_exact(
                    handle,
                    probe_slab.addr,
                    0,
                    0,
                    _WIN_DIRECT_ALIGN,
                    chunk_bytes=_WIN_DIRECT_ALIGN,
                )
            finally:
                probe_slab.close()
        return handle
    except (OSError, EOFError):
        if handle and handle != _WIN_INVALID_HANDLE_VALUE:
            _win_close_handle(handle, api["CloseHandle"])
        return None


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


def _format_win_err(err: int) -> str:
    fmt = getattr(ctypes, "FormatError", None)
    return fmt(err) if fmt is not None else f"winerr={err}"


def _win_readfile_into_once(fd: int, slice_mv: memoryview, file_offset: int) -> int:
    """Read up to `len(slice_mv)` bytes at 64-bit `file_offset` into `slice_mv` without mmap."""
    if slice_mv.format != "B":
        slice_mv = slice_mv.cast("B")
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
                raise OSError(err, _format_win_err(err))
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
