# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Unit & emulation tests for Windows zero-mmap positional I/O and safetensors loading."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
import gc
import json
import mmap
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import unittest
from unittest import mock

import safetensors
from safetensors.torch import load_file, save_file
import torch

from magi2_fitq.config import load_config_from_dir
import magi2_fitq.loader.model_loader as ml_mod
from magi2_fitq.loader.model_loader import (
    load_magi2_fitq2_checkpoint,
    validate_checkpoint_structure,
)
import magi2_fitq.loader.nvme_streamer as ns_mod
from magi2_fitq.loader.nvme_streamer import _PinnedSafeTensorsReader
import magi2_fitq.loader.safe_io as safe_io
from magi2_fitq.loader.safe_io import (
    ZeroMmapSafeTensorsReader,
    _WinMemoryStatusEx,
    _WinOverlapped,
    pread_fd_chunk,
    pread_fd_range_exact,
    read_safetensors_metadata,
)
import magi2_fitq.runtime_policy as rp_mod
from magi2_fitq.loader.format import merge_sharded_to_single_safetensors
from tests.test_activation_offload_and_core_streaming import (
    _mini_variant_config,
    _write_synthetic_fitq2_checkpoint,
)


class _NoPreadOSProxy:
    """Proxy for `os` module with `pread` removed to emulate Windows POSIX-free `os`."""

    def __init__(self, real_os):
        self._real = real_os

    def __getattr__(self, name: str):
        if name == "pread":
            raise AttributeError("os.pread is unavailable on Windows")
        return getattr(self._real, name)


class TestWindowsZeroMmapIO(unittest.TestCase):
    def test_win_overlapped_struct_and_64bit_offset_dispatch(self) -> None:
        """Verify Win32 ReadFile OVERLAPPED receives exact 64-bit Offset/OffsetHigh (>152 GiB) & handles EOF."""
        self.assertGreaterEqual(ctypes.sizeof(_WinOverlapped), 20)
        self.assertEqual(ctypes.sizeof(_WinMemoryStatusEx), 64)

        recorded: list[tuple[int, int, int, int]] = []
        payload = bytes(range(64))

        def _fake_readfile(h_file, buf_ptr, n_req, bytes_read_ptr, ov_ptr):
            ov = ov_ptr._obj
            full_off = (int(ov.OffsetHigh) << 32) | int(ov.Offset)
            recorded.append((int(h_file.value), full_off, int(ov.Offset), int(ov.OffsetHigh)))
            if full_off == 0xFFFF_FFFF_FFFF:
                return 0
            n_copy = min(int(n_req.value), len(payload))
            ctypes.memmove(buf_ptr.value, payload, n_copy)
            bytes_read_ptr._obj.value = n_copy
            return 1

        fake_msvcrt = mock.MagicMock()
        fake_msvcrt.get_osfhandle.return_value = 0x1234

        huge_offset = (152 << 30) + 0x12345678  # > 152 GiB!
        out_buf = bytearray(64)
        with (
            mock.patch.object(safe_io, "_get_win_readfile", return_value=_fake_readfile),
            mock.patch.dict(sys.modules, {"msvcrt": fake_msvcrt}),
        ):
            got = safe_io._win_readfile_into_once(7, memoryview(out_buf), huge_offset)
            self.assertEqual(got, 64)
            self.assertEqual(bytes(out_buf), payload)
            self.assertEqual(recorded[0][0], 0x1234)
            self.assertEqual(recorded[0][1], huge_offset)
            self.assertEqual(recorded[0][2], huge_offset & 0xFFFFFFFF)
            self.assertEqual(recorded[0][3], (huge_offset >> 32) & 0xFFFFFFFF)

            # ERROR_HANDLE_EOF (38) must return 0 cleanly instead of raising OSError
            with mock.patch.object(ctypes, "get_last_error", return_value=safe_io._WIN_ERROR_HANDLE_EOF, create=True):
                got_eof = safe_io._win_readfile_into_once(7, memoryview(out_buf), 0xFFFF_FFFF_FFFF)
                self.assertEqual(got_eof, 0)

    def test_zero_mmap_reader_parity_all_dtypes_and_corruption_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "multi_dtype.safetensors"
            tensors = {
                "bf16": torch.randn(17, 19, dtype=torch.bfloat16),
                "f16": torch.randn(11, 13, dtype=torch.float16),
                "f32": torch.randn(7, 9, dtype=torch.float32),
                "i32": torch.randint(-1000, 1000, (32,), dtype=torch.int32),
                "i64": torch.arange(16, dtype=torch.int64),
                "u8": torch.randint(0, 255, (128,), dtype=torch.uint8),
                "bool": torch.tensor([True, False, True, True], dtype=torch.bool),
                "empty": torch.empty((0, 8), dtype=torch.float32),
            }
            meta = {"format": "magi2-fitq2-v1", "note": "zero-mmap-test"}
            save_file(tensors, str(p), metadata=meta)

            self.assertEqual(read_safetensors_metadata(p), meta)
            ref = load_file(str(p), device="cpu")
            with ZeroMmapSafeTensorsReader(p) as r:
                self.assertEqual(r.metadata(), meta)
                self.assertEqual(set(r.keys()), set(tensors.keys()))
                for k, exp in ref.items():
                    sl = r.get_slice(k)
                    self.assertEqual(tuple(sl.get_shape()), tuple(exp.shape))
                    got = r.get_tensor(k)
                    self.assertEqual(got.dtype, exp.dtype)
                    self.assertEqual(tuple(got.shape), tuple(exp.shape))
                    self.assertTrue(torch.equal(got, exp), f"Mismatch on key {k}")

            # Truncated file MUST raise ValueError cleanly (never access violation / crash!)
            raw = p.read_bytes()
            trunc = Path(tmp) / "truncated.safetensors"
            trunc.write_bytes(raw[:-16])
            with self.assertRaises(ValueError):
                with ZeroMmapSafeTensorsReader(trunc):
                    pass

            # Duplicate JSON key in header MUST raise ValueError
            dup_p = Path(tmp) / "dup.safetensors"
            bad_hdr = b'{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}'
            dup_p.write_bytes(struct.pack("<Q", len(bad_hdr)) + bad_hdr + b"\x00")
            with self.assertRaises(ValueError):
                with ZeroMmapSafeTensorsReader(dup_p):
                    pass

    def test_concurrent_no_pread_emulation_is_thread_safe(self) -> None:
        """Emulate Windows (no os.pread) under 8-thread concurrent positional reads on ONE shared fd."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "concurrent.bin"
            data = bytes((i * 131 + 17) & 0xFF for i in range(256 * 1024))
            p.write_bytes(data)

            no_pread_os = _NoPreadOSProxy(os)
            fd = os.open(str(p), safe_io.O_RDONLY_BIN)
            try:
                with mock.patch.object(safe_io, "os", no_pread_os):
                    def _worker(idx: int) -> None:
                        for rep in range(20):
                            off = ((idx * 997 + rep * 4099) % (len(data) - 4096))
                            n = 1024 + ((idx + rep) % 2048)
                            got_chunk = pread_fd_chunk(fd, n, off)
                            self.assertEqual(got_chunk, data[off : off + n])
                            buf = bytearray(n)
                            pread_fd_range_exact(fd, memoryview(buf), off, 0, n, chunk_bytes=512)
                            self.assertEqual(bytes(buf), data[off : off + n])

                    with ThreadPoolExecutor(max_workers=8) as pool:
                        futs = [pool.submit(_worker, i) for i in range(8)]
                        for f in futs:
                            f.result()

                    # Reading past EOF raises clean EOFError
                    short_buf = bytearray(128)
                    with self.assertRaises(EOFError):
                        pread_fd_range_exact(fd, memoryview(short_buf), len(data) - 16, 0, 128)
            finally:
                os.close(fd)

    def test_end_to_end_unified_and_sharded_load_never_calls_safe_open(self) -> None:
        """Load unified single-file & sharded checkpoints under BOTH Windows-pinned and non-pread paths with safe_open poisoned."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _mini_variant_config("flagship")
            sharded_dir = _write_synthetic_fitq2_checkpoint(root / "sharded", cfg, seed=314)
            unified_path = root / "unified_flagship.safetensors"
            m_info = merge_sharded_to_single_safetensors(
                sharded_dir, unified_path, overwrite=True, verify_hashes=True, write_sha256_sidecar=True
            )

            def _forbid_safe_open(*args, **kwargs):
                raise AssertionError(f"safetensors.safe_open must NOT be called (args={args}, kwargs={kwargs})")

            no_pread_os = _NoPreadOSProxy(os)
            with mock.patch.object(safetensors, "safe_open", side_effect=_forbid_safe_open):
                # 1) Config & validation never call safe_open
                loaded_cfg = load_config_from_dir(unified_path)
                self.assertEqual(loaded_cfg.num_layers, cfg.num_layers)
                validate_checkpoint_structure(sharded_dir)

                # 2) Windows-emulated pinned positional path (os.pread absent, _SUPPORTS_PREAD=True, _SUPPORTS_DIRFD_OPEN=False)
                with (
                    mock.patch.object(safe_io, "os", no_pread_os),
                    mock.patch.object(ns_mod, "_get_libc_pread", return_value=None),
                    mock.patch.object(ml_mod, "_SUPPORTS_DIRFD_OPEN", False),
                    mock.patch.object(ns_mod, "_SUPPORTS_DIRFD_OPEN", False),
                ):
                    h_win_uni = load_magi2_fitq2_checkpoint(
                        unified_path,
                        load_mode="nvme_streaming",
                        core_streaming="nvme_streaming",
                        verify_hashes=True,
                        device="cpu",
                        dtype=torch.float32,
                    )
                    try:
                        self.assertIsNotNone(h_win_uni.streamer)
                        self.assertIsNotNone(h_win_uni.core_streamer)
                        for l_idx in cfg.moe.moe_layers:
                            with h_win_uni.streamer.acquire_layer(l_idx) as bank:
                                self.assertEqual(len(bank.heads), cfg.moe.num_heads)
                    finally:
                        h_win_uni.close()

                # 3) Non-pread fallback path (_SUPPORTS_PREAD=False) ALSO never calls safe_open!
                with (
                    mock.patch.object(ml_mod, "_SUPPORTS_PREAD", False),
                    mock.patch.object(ml_mod, "_SUPPORTS_DIRFD_OPEN", False),
                    mock.patch.object(ns_mod, "_SUPPORTS_PREAD", False),
                    mock.patch.object(ns_mod, "_SUPPORTS_DIRFD_OPEN", False),
                ):
                    h_fb_uni = load_magi2_fitq2_checkpoint(
                        unified_path,
                        load_mode="nvme_streaming",
                        core_streaming="resident",
                        verify_hashes=False,
                        device="cpu",
                        dtype=torch.float32,
                    )
                    try:
                        assert h_fb_uni.streamer is not None
                        for l_idx in cfg.moe.moe_layers:
                            with h_fb_uni.streamer.acquire_layer(l_idx) as bank:
                                self.assertEqual(len(bank.heads), cfg.moe.num_heads)
                    finally:
                        h_fb_uni.close()

                    h_fb_sh = load_magi2_fitq2_checkpoint(
                        sharded_dir,
                        load_mode="resident",
                        verify_hashes=True,
                        device="cpu",
                        dtype=torch.float32,
                    )
                    h_fb_sh.close()

                # 4) Verify _PinnedSafeTensorsReader direct reads match reference under Windows emulation
                fd = os.open(str(unified_path), safe_io.O_RDONLY_BIN)
                try:
                    with mock.patch.object(safe_io, "os", no_pread_os):
                        reader = _PinnedSafeTensorsReader(fd)
                        self.assertGreater(len(reader.keys()), 0)
                        k0 = reader.keys()[0]
                        t_pin = reader.get_tensor(k0)
                        with ZeroMmapSafeTensorsReader(unified_path) as zm:
                            self.assertTrue(torch.equal(t_pin, zm.get_tensor(k0)))
                finally:
                    os.close(fd)

            self.assertEqual(len(m_info["sha256"]), 64)

    def test_windows_ram_detection_plumbing(self) -> None:
        fake_total = 64 * (1 << 30)
        fake_avail = 42 * (1 << 30)
        with (
            mock.patch.object(rp_mod.os, "name", "nt"),
            mock.patch.object(safe_io, "_win_memory_status", return_value=(fake_total, fake_avail)),
        ):
            self.assertEqual(rp_mod.total_host_ram_bytes(), fake_total)
            self.assertEqual(rp_mod.available_host_ram_bytes(), fake_avail)
            self.assertEqual(ns_mod._available_host_ram_bytes(), fake_avail)

    def test_win32_unbuffered_overlapped_parallel_and_virtualalloc_slab_pool(self) -> None:
        """Full Windows 3-part fast-path test: FILE_FLAG_NO_BUFFERING alignment, ERROR_IO_PENDING, VirtualAlloc reuse & leak=0."""
        real_pread = os.pread
        lock = threading.Lock()
        state: dict[str, object] = {
            "valloc_count": 0,
            "vfree_count": 0,
            "live_slabs": {},      # addr -> mmap.mmap
            "reopen_handles": {},  # handle -> fd
            "live_events": set(),
            "next_h": 1000,
            "read_calls": 0,
            "pending_results": {}, # event_h -> bytes_read
            "inject_midrun_err": False,
            "last_err": threading.local(),
        }

        def _set_err(code: int) -> None:
            state["last_err"].val = code

        def _get_err() -> int:
            return getattr(state["last_err"], "val", 0)

        def _valloc(_addr, size_c, _alloc_t, _prot):
            sz = int(size_c.value)
            mm = mmap.mmap(-1, sz, access=mmap.ACCESS_WRITE)
            addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
            assert (addr % 4096) == 0
            with lock:
                state["valloc_count"] += 1
                state["live_slabs"][addr] = mm
            return addr

        def _vfree(addr_c, _sz, _free_t):
            addr = int(addr_c.value)
            with lock:
                mm = state["live_slabs"].pop(addr, None)
                if mm is not None:
                    state["vfree_count"] += 1
                    mm.close()
            return 1

        def _reopen(orig_h_c, access_c, share_c, flags_c):
            assert int(flags_c.value) == (safe_io._WIN_FILE_FLAG_NO_BUFFERING | safe_io._WIN_FILE_FLAG_OVERLAPPED)
            with lock:
                h = state["next_h"]
                state["next_h"] += 1
                state["reopen_handles"][h] = int(orig_h_c.value)  # fd encoded as handle
            return h

        def _create_event(_sec, _manual, _init, _name):
            with lock:
                h = state["next_h"]
                state["next_h"] += 1
                state["live_events"].add(h)
            return h

        def _reset_event(ev_c):
            with lock:
                assert int(ev_c.value) in state["live_events"]
            return 1

        def _close_handle(h_c):
            h = int(h_c.value)
            with lock:
                state["live_events"].discard(h)
                state["reopen_handles"].pop(h, None)
            return 1

        def _readfile(h_c, buf_c, n_c, bytes_read_ptr, ov_ptr):
            h = int(h_c.value)
            buf_addr = int(buf_c.value)
            n_req = int(n_c.value)
            ov = ov_ptr._obj
            off = (int(ov.OffsetHigh) << 32) | int(ov.Offset)
            ev_h = int(ov.hEvent or 0)
            with lock:
                fd = state["reopen_handles"][h]
                state["read_calls"] += 1
                call_num = state["read_calls"]
                fail_now = bool(state["inject_midrun_err"])
            if fail_now:
                _set_err(5)  # ERROR_ACCESS_DENIED simulated mid-run quirk
                return 0
            # Strictly enforce Win32 FILE_FLAG_NO_BUFFERING 4096B sector alignment rules!
            if (buf_addr % 4096) != 0 or (off % 4096) != 0 or (n_req % 4096) != 0:
                _set_err(87)  # ERROR_INVALID_PARAMETER
                return 0
            chunk = real_pread(fd, n_req, off)
            if not chunk:
                _set_err(safe_io._WIN_ERROR_HANDLE_EOF)
                return 0
            ctypes.memmove(buf_addr, chunk, len(chunk))
            # Alternate between synchronous completion and async ERROR_IO_PENDING (997)!
            if (call_num % 2) == 0:
                with lock:
                    state["pending_results"][ev_h] = len(chunk)
                _set_err(safe_io._WIN_ERROR_IO_PENDING)
                return 0
            bytes_read_ptr._obj.value = len(chunk)
            return 1

        def _get_ov(h_c, ov_ptr, bytes_read_ptr, b_wait):
            assert int(b_wait) == 1
            ev_h = int(ov_ptr._obj.hEvent or 0)
            with lock:
                got = state["pending_results"].pop(ev_h, 0)
            bytes_read_ptr._obj.value = got
            return 1

        fake_api = {
            "ReadFile": _readfile,
            "ReOpenFile": _reopen,
            "GetOverlappedResult": _get_ov,
            "CreateEventW": _create_event,
            "ResetEvent": _reset_event,
            "CloseHandle": _close_handle,
            "VirtualAlloc": _valloc,
            "VirtualFree": _vfree,
        }
        fake_msvcrt = mock.MagicMock()
        fake_msvcrt.get_osfhandle.side_effect = lambda fd_i: int(fd_i)

        with tempfile.TemporaryDirectory() as tmp:
            # Create a non-4K-aligned safetensors file (> 64 KiB) with multiple tensors to test:
            #   1) parallel multi-stripe unbuffered OVERLAPPED ReadFile + ERROR_IO_PENDING
            #   2) unaligned EOF tail split (< 4096B)
            #   3) VirtualAlloc 2-slot reusable slab pool (zero reallocation on reuse)
            #   4) lifetime safety when a tensor slice outlives lease.release()
            #   5) graceful mid-run OSError fallback to buffered pread
            p = Path(tmp) / "win_unbuffered_test.safetensors"
            tensors_src = {
                "a_big": torch.randn(256, 128, dtype=torch.bfloat16),   # 64 KiB
                "b_big": torch.randint(-100, 100, (128, 128), dtype=torch.int32),  # 64 KiB
                "c_tail": torch.arange(37, dtype=torch.uint8),          # forces non-4K EOF tail!
            }
            save_file(tensors_src, str(p))
            self.assertNotEqual(p.stat().st_size % 4096, 0)

            no_pread_os = _NoPreadOSProxy(os)
            fd = os.open(str(p), safe_io.O_RDONLY_BIN)
            try:
                with (
                    mock.patch.object(safe_io, "os", no_pread_os),
                    mock.patch.object(safe_io, "_get_win_k32_api", return_value=fake_api),
                    mock.patch.object(ns_mod, "_get_win_k32_api", return_value=fake_api),
                    mock.patch.object(ns_mod, "_get_libc_pread", return_value=None),
                    mock.patch.object(ns_mod, "_REUSABLE_SLAB_MIN_BYTES", 4096),
                    mock.patch.object(ns_mod, "_SLAB_ROUND_BYTES", 65536),
                    mock.patch.object(ns_mod, "_DIRECT_STRIPE_BYTES", 16384),
                    mock.patch.object(ctypes, "get_last_error", side_effect=_get_err, create=True),
                    mock.patch.dict(sys.modules, {"msvcrt": fake_msvcrt}),
                ):
                    reader = _PinnedSafeTensorsReader(fd)
                    self.assertTrue(reader.has_direct_io)
                    pool = ns_mod._ReusableAlignedSlabPool(max_slots=2)

                    # Repeated reads MUST reuse the exact same VirtualAlloc slab (0 extra allocations)!
                    valloc_after_first = None
                    for step in range(4):
                        leases: list[ns_mod._SlabLease] = []
                        import hashlib
                        h_coal = hashlib.sha256()
                        out, used_direct = reader.read_tensors_coalesced(
                            sorted(tensors_src.keys()),
                            hash_updater=h_coal,
                            slab_pool=pool,
                            leases_out=leases,
                        )
                        self.assertTrue(used_direct)
                        self.assertEqual(len(leases), 1)
                        for k, exp in tensors_src.items():
                            self.assertTrue(torch.equal(out[k], exp), f"Step {step} mismatch on {k}")
                        # Verify SHA-256 over coalesced VirtualAlloc view matches raw span hash!
                        h_ref = hashlib.sha256()
                        for k in sorted(tensors_src.keys()):
                            h_ref.update(k.encode("utf-8") + b"\x00" + reader.read_raw_span(k))
                        self.assertEqual(h_coal.hexdigest(), h_ref.hexdigest())
                        del out
                        for ls in leases:
                            ls.release()
                        if valloc_after_first is None:
                            valloc_after_first = state["valloc_count"]
                        else:
                            self.assertEqual(state["valloc_count"], valloc_after_first, "Pool must reuse VirtualAlloc slab!")

                    # Leaked tensor view guard: if a tensor outlives lease.release(), pool must NOT reuse/overwrite
                    # the slab and VirtualFree MUST wait until the leaked tensor dies!
                    leases_leak: list[ns_mod._SlabLease] = []
                    out_leak, _ = reader.read_tensors_coalesced(
                        sorted(tensors_src.keys()), slab_pool=pool, leases_out=leases_leak
                    )
                    leaked_tensor = out_leak["a_big"]
                    del out_leak
                    for ls in leases_leak:
                        ls.release()
                    self.assertEqual(len(pool._free), 0, "Pool must NOT check in slab while leaked_tensor holds view!")
                    self.assertGreater(len(state["live_slabs"]), 0, "VirtualFree must NOT fire while leaked_tensor lives!")
                    self.assertTrue(torch.equal(leaked_tensor, tensors_src["a_big"]))
                    del leaked_tensor
                    gc.collect()
                    self.assertEqual(len(state["live_slabs"]), 0, "VirtualFree must fire once leaked_tensor dies!")

                    # Mid-run unbuffered failure MUST gracefully close unbuffered handle & fall back to buffered read!
                    state["inject_midrun_err"] = True
                    out_fb, used_direct_fb = reader.read_tensors_coalesced(sorted(tensors_src.keys()))
                    self.assertFalse(used_direct_fb)
                    self.assertFalse(reader.has_direct_io)
                    for k, exp in tensors_src.items():
                        self.assertTrue(torch.equal(out_fb[k], exp))
                    del out_fb
                    pool.close()
                    reader.close_direct_fd()
                    gc.collect()
            finally:
                os.close(fd)

        # ZERO handle leaks, ZERO event leaks, ZERO VirtualAlloc leaks!
        self.assertEqual(len(state["live_events"]), 0)
        self.assertEqual(len(state["reopen_handles"]), 0)
        self.assertEqual(len(state["live_slabs"]), 0)
        self.assertEqual(state["valloc_count"], state["vfree_count"])
        self.assertGreater(state["read_calls"], 4)


if __name__ == "__main__":
    unittest.main()
