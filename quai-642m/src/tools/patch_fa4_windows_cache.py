# QuAI naming migration, 2026-10-30. See docs/ACKNOWLEDGEMENTS.md.
"""Apply reversible OS-only fixes to the isolated FA4/QuACK environment.

Uses real shared/exclusive Win32 locks, never a no-op lock or changed GPU math.
Backups, hashes and unified diffs are saved outside site-packages.
"""
import argparse
import difflib
import hashlib
import json
from pathlib import Path

SHIM = '''"""Small flock subset backed by Win32 LockFileEx on the original handle."""
import ctypes
from ctypes import wintypes
import msvcrt
import os

LOCK_SH, LOCK_EX, LOCK_NB, LOCK_UN = 1, 2, 4, 8

class OVERLAPPED(ctypes.Structure):
    _fields_ = [("Internal", ctypes.c_size_t), ("InternalHigh", ctypes.c_size_t),
                ("Offset", wintypes.DWORD), ("OffsetHigh", wintypes.DWORD),
                ("hEvent", wintypes.HANDLE)]

_kernel = ctypes.WinDLL("kernel32", use_last_error=True)
_lock = _kernel.LockFileEx
_lock.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD,
                 wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(OVERLAPPED)]
_lock.restype = wintypes.BOOL
_unlock = _kernel.UnlockFileEx
_unlock.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD,
                   wintypes.DWORD, ctypes.POINTER(OVERLAPPED)]
_unlock.restype = wintypes.BOOL

def flock(fd, operation):
    fd = fd if isinstance(fd, int) else fd.fileno()
    handle = wintypes.HANDLE(msvcrt.get_osfhandle(fd))
    overlapped = OVERLAPPED()
    if operation == LOCK_UN:
        success = _unlock(handle, 0, 1, 0, ctypes.byref(overlapped))
    else:
        if operation & ~(LOCK_SH | LOCK_EX | LOCK_NB) or bool(operation & LOCK_SH) == bool(operation & LOCK_EX):
            raise ValueError("Unsupported flock operation")
        flags = (1 if operation & LOCK_NB else 0) | (2 if operation & LOCK_EX else 0)
        success = _lock(handle, flags, 0, 1, 0, ctypes.byref(overlapped))
    if not success:
        raise ctypes.WinError(ctypes.get_last_error())
'''


def patch(site, evidence):
    evidence.mkdir(parents=True, exist_ok=False)
    changes = {}
    for name in ["quack/cache/jit.py", "quack/cache/async_compile.py", "flash_attn/cute/cache_utils.py"]:
        path = site / name
        before = path.read_bytes()
        text = before.decode("utf-8")
        if text.count("import fcntl\n") != 1:
            raise ValueError(f"Unexpected dependency source: {path}")
        after = text.replace("import fcntl\n", "try:\n    import fcntl\nexcept ModuleNotFoundError:\n    import quai_windows_flock as fcntl\n", 1)
        after = after.replace("mode=ctypes.RTLD_GLOBAL", "mode=getattr(ctypes, 'RTLD_GLOBAL', 0)")
        backup = evidence / name
        backup.parent.mkdir(parents=True, exist_ok=True)
        backup.write_bytes(before)
        path.write_bytes(after.encode("utf-8"))
        (evidence / (name.replace("/", "__") + ".patch")).write_text(
            "".join(difflib.unified_diff(text.splitlines(True), after.splitlines(True), fromfile=name, tofile=name)), encoding="utf-8")
        changes[name] = {"before_sha256": hashlib.sha256(before).hexdigest(),
                         "after_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    shim = site / "quai_windows_flock.py"
    if shim.exists():
        raise ValueError("Refusing to overwrite an existing lock shim")
    shim.write_text(SHIM, encoding="utf-8")
    changes[shim.name] = {"sha256": hashlib.sha256(shim.read_bytes()).hexdigest()}
    (evidence / "repair.json").write_text(json.dumps({"kind": "isolated_native_windows_cache_locks",
        "site_packages": str(site), "changes": changes, "gpu_kernels_changed": False,
        "original_training_environment_changed": False}, indent=2), encoding="utf-8")


def patch_lazy_imports(site, evidence):
    evidence.mkdir(parents=True, exist_ok=False)
    path = site / "quack/__init__.py"
    before = path.read_bytes()
    text = before.decode("utf-8")
    old = """from quack.rmsnorm import rmsnorm  # noqa: E402
from quack.softmax import softmax  # noqa: E402
from quack.cross_entropy import cross_entropy  # noqa: E402
from quack.rounding import RoundingMode  # noqa: E402"""
    new = '''# Keep unrelated Triton-dependent operators lazy on native Windows.
# Direct imports still load the original implementations without substitutions.
import importlib
_lazy_exports = {"rmsnorm": "quack.rmsnorm", "softmax": "quack.softmax",
                 "cross_entropy": "quack.cross_entropy", "RoundingMode": "quack.rounding"}

def __getattr__(name):
    if name in _lazy_exports:
        value = getattr(importlib.import_module(_lazy_exports[name]), name)
        globals()[name] = value
        return value
    raise AttributeError(name)'''
    if text.count(old) != 1:
        raise ValueError("Unexpected QuACK import surface")
    after = text.replace(old, new)
    (evidence / "quack-init.py.original").write_bytes(before)
    path.write_bytes(after.encode("utf-8"))
    (evidence / "quack-init.patch").write_text("".join(difflib.unified_diff(
        text.splitlines(True), after.splitlines(True), fromfile="quack/__init__.py", tofile="quack/__init__.py")), encoding="utf-8")
    (evidence / "repair.json").write_text(json.dumps({"kind": "lazy_unrelated_operator_imports",
        "before_sha256": hashlib.sha256(before).hexdigest(),
        "after_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "gpu_kernels_changed": False, "original_training_environment_changed": False}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--lazy-imports", action="store_true")
    args = parser.parse_args()
    (patch_lazy_imports if args.lazy_imports else patch)(args.site, args.evidence)
