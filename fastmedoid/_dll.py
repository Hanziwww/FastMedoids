# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Register Windows CUDA DLL search directories before loading `_fastmedoid_rs`."""

from __future__ import annotations

import os
import sys

CUDA_DLL_DIRS: list[object] = []


def _register_windows_cuda_dll_dirs() -> None:
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return
    candidates: list[str] = []
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        candidates.append(os.path.join(cuda_path, "bin"))
    candidates.append(
        os.path.join(sys.prefix, "Lib", "site-packages", "torch", "lib")
    )
    for path in candidates:
        if os.path.isdir(path):
            try:
                CUDA_DLL_DIRS.append(os.add_dll_directory(path))
            except OSError:
                pass


_register_windows_cuda_dll_dirs()
