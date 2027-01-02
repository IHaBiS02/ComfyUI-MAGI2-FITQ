# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Unit & emulation tests for Windows zero-mmap positional I/O and safetensors loading."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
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


if __name__ == "__main__":
    unittest.main()
