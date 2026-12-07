"""Thin ctypes layer over XRT for user-managed RTL kernels: the only module that touches
the vendor runtime.

Why ctypes and not ``pyxrt``: on this site's XRT (2.16 for 2023.2) ``pyxrt`` is built for
the system Python 3.6 only and packs unsigned kernel arguments through a signed 32-bit int
(values with bit 31 set arrive corrupted). The pure-ctypes bindings shipped beside it
(``$XILINX_XRT/python/xrt_binding.py``) work on any Python 3 once these binding bugs are
patched, which :func:`_bindings` does once:

1. ``xrtPLKernelOpen`` declares ``restype = POINTER(c_void_p)``: the handle is truncated;
2. ``xrtBORead`` sets argtypes on ``xrtBOWrite`` (typo): BO handles truncated to 32 bits;
3. ``xclRegWrite`` sets argtypes on ``xclRegRead`` (same typo): device handle truncated;
4. ``xrtDeviceToXclDevice`` declares a pointer restype: handle truncated;
5. ``xrtBOAddress`` is not wrapped at all.

Also: the xclbin's UUID is read at its canonical byte offset (the bindings' ``axlf``
struct declares ``m_mode`` with the wrong width); register access needs an exclusive CU
context (``shared=False``); ``xrtDeviceOpen`` segfaults on an out-of-range index, so the
index is checked first. ``XILINX_XRT`` must be set (source the XRT setup script).
"""

from __future__ import annotations

import ctypes
import os
import sys
import uuid as _uuid
from pathlib import Path
from typing import Any

_BINDINGS: Any = None
_XCLBIN_MAGIC = b"xclbin2\x00"
_UUID_OFFSET = 304 + 112  # axlf header offset + uuid offset inside it (xclbin.h)


class XrtShimError(RuntimeError):
    """Anything that goes wrong in the XRT layer."""


def _bindings() -> Any:
    global _BINDINGS
    if _BINDINGS is not None:
        return _BINDINGS
    root = os.environ.get("XILINX_XRT")
    if not root:
        raise XrtShimError("XILINX_XRT is not set: source the XRT setup.sh first")
    py_dir = Path(root) / "python"
    if not py_dir.is_dir():
        raise XrtShimError(f"no XRT Python bindings at {py_dir}")
    if str(py_dir) not in sys.path:
        sys.path.insert(0, str(py_dir))
    try:
        import xrt_binding as xb  # type: ignore[import-not-found]
    except Exception as exc:  # pragma: no cover - broken vendor install
        raise XrtShimError(f"cannot import xrt_binding: {exc}") from exc
    c = ctypes
    fn = xb.libcoreutil.xrtPLKernelOpen
    fn.restype, fn.argtypes = c.c_void_p, [c.c_void_p, c.c_char_p, c.c_char_p]
    fn = xb.libcoreutil.xrtBORead
    fn.restype, fn.argtypes = c.c_int, [c.c_void_p, c.c_void_p, c.c_size_t, c.c_size_t]
    fn = xb.libcore.xclRegWrite
    fn.restype, fn.argtypes = c.c_int, [c.c_void_p, c.c_uint, c.c_uint, c.c_uint]
    fn = xb.libcoreutil.xrtDeviceToXclDevice
    fn.restype, fn.argtypes = c.c_void_p, [c.c_void_p]
    fn = xb.libcoreutil.xrtBOAddress
    fn.restype, fn.argtypes = c.c_uint64, [c.c_void_p]
    _BINDINGS = xb
    return xb


def _wrap(call: Any, *args: Any) -> Any:
    try:
        return call(*args)
    except OSError as exc:
        raise XrtShimError(f"{getattr(call, '__name__', call)} failed: {exc}") from exc


def xclbin_uuid(blob: bytes) -> bytes:
    if blob[:8] != _XCLBIN_MAGIC or len(blob) < _UUID_OFFSET + 16:
        raise XrtShimError("not an xclbin file")
    return blob[_UUID_OFFSET:_UUID_OFFSET + 16]


class BufferObject:
    """A device buffer; ``write``/``read`` touch the host copy, ``sync_*`` move it."""

    def __init__(self, handle: Any, size: int) -> None:
        self.handle, self.size = handle, size

    def write(self, data: bytes, offset: int = 0) -> None:
        if offset + len(data) > self.size:
            raise ValueError("write past the end of the buffer")
        buf = (ctypes.c_char * len(data)).from_buffer_copy(data)
        _wrap(_bindings().xrtBOWrite, self.handle, buf, len(data), offset)

    def read(self, size: int, offset: int = 0) -> bytes:
        if offset + size > self.size:
            raise ValueError("read past the end of the buffer")
        out = (ctypes.c_char * size)()
        _wrap(_bindings().xrtBORead, self.handle, out, size, offset)
        return bytes(out)

    def sync_to_device(self) -> None:
        xb = _bindings()
        _wrap(xb.xrtBOSync, self.handle, xb.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE,
              self.size, 0)

    def sync_from_device(self) -> None:
        xb = _bindings()
        _wrap(xb.xrtBOSync, self.handle, xb.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE,
              self.size, 0)

    @property
    def address(self) -> int:
        return int(_bindings().libcoreutil.xrtBOAddress(self.handle))

    def free(self) -> None:
        if self.handle is not None:
            _wrap(_bindings().xrtBOFree, self.handle)
            self.handle = None


class Device:
    """One card: load an xclbin, allocate buffers, access a user-managed CU's registers."""

    def __init__(self, index: int = 0) -> None:
        xb = _bindings()
        n = int(xb.xclProbe())
        if not 0 <= index < n:
            raise XrtShimError(f"card index {index} out of range ({n} visible)")
        self.handle = _wrap(xb.xrtDeviceOpen, index)
        if not self.handle:
            raise XrtShimError(f"xrtDeviceOpen({index}) returned NULL")
        self.uuid: bytes | None = None
        self.ip: int | None = None

    def load_xclbin(self, path: str | Path) -> bytes:
        blob = Path(path).read_bytes()
        buf = (ctypes.c_char * len(blob)).from_buffer_copy(blob)
        _wrap(_bindings().xrtDeviceLoadXclbin, self.handle, buf)
        self.uuid = xclbin_uuid(blob)
        return self.uuid

    def _xcl(self) -> int:
        h = _bindings().libcoreutil.xrtDeviceToXclDevice(self.handle)
        if not h:
            raise XrtShimError("xrtDeviceToXclDevice returned NULL")
        return int(h)

    def arg_bank(self, kernel: str, argno: int = 0) -> int:
        """The memory bank (group id) the kernel's argument is connected to: buffers must be
        allocated there, or the allocation returns NULL."""
        xb = _bindings()
        k = _wrap(xb.libcoreutil.xrtPLKernelOpen, self.handle, self.uuid, kernel.encode())
        if not k:
            raise XrtShimError(f"xrtPLKernelOpen({kernel!r}) returned NULL")
        try:
            return int(_wrap(xb.xrtKernelArgGroupId, k, argno))
        finally:
            _wrap(xb.xrtKernelClose, k)

    def alloc(self, size: int, bank: int) -> BufferObject:
        h = _wrap(_bindings().xrtBOAlloc, self.handle, size, 0, bank)
        if not h:
            raise XrtShimError(f"xrtBOAlloc({size}, bank {bank}) returned NULL")
        return BufferObject(h, size)

    def open_cu(self, cu_name: str) -> None:
        """Exclusive context on ``<kernel>:<instance>`` for register access."""
        xb = _bindings()
        self.ip = int(_wrap(xb.xclIPName2Index, self._xcl(), cu_name.encode()))
        _wrap(xb.xclOpenContext, self._xcl(), _uuid.UUID(bytes=self.uuid), self.ip, False)

    def reg_read(self, offset: int) -> int:
        out = ctypes.c_uint(0)
        _wrap(_bindings().xclRegRead, self._xcl(), self.ip, offset, ctypes.byref(out))
        return int(out.value)

    def reg_write(self, offset: int, value: int) -> None:
        rc = _bindings().libcore.xclRegWrite(self._xcl(), self.ip, offset,
                                             ctypes.c_uint(value & 0xFFFFFFFF).value)
        if rc < 0:
            raise XrtShimError(f"xclRegWrite({offset:#x}) failed: {rc}")

    def close(self) -> None:
        xb = _bindings()
        if self.ip is not None and self.uuid is not None:
            _wrap(xb.xclCloseContext, self._xcl(), _uuid.UUID(bytes=self.uuid), self.ip)
            self.ip = None
        if self.handle:
            _wrap(xb.xrtDeviceClose, self.handle)
            self.handle = None
