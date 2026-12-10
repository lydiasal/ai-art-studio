"""Device selection and seeding. MPS is float32-only, so nothing here uses float64."""
from __future__ import annotations

import os
import platform
import random

import numpy as np
import torch


def pick_device(prefer: str | None = None) -> torch.device:
    """Return the best available device. `prefer` (env ART_DEVICE) can force one."""
    name = prefer or os.environ.get("ART_DEVICE")
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def describe(device: torch.device | None = None) -> str:
    """One human line for the sidebar, e.g. 'mps — Apple M3 Pro (36 GiB unified)'."""
    device = device or pick_device()
    if device.type == "cuda":
        idx = device.index or 0
        props = torch.cuda.get_device_properties(idx)
        return f"cuda — {props.name} ({props.total_memory / 2**30:.1f} GiB)"
    if device.type == "mps":
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
        chip = platform.processor() or "Apple Silicon"
        try:
            import subprocess

            chip = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True, text=True, timeout=2, check=False,
            ).stdout.strip() or chip
        except Exception:  # noqa: BLE001
            pass
        return f"mps — {chip} ({total:.0f} GiB unified memory)"
    return f"cpu — {platform.processor() or platform.machine()}"


def seed_everything(seed: int = 1337) -> None:
    """Seed Python, NumPy and torch. MPS kernels are not fully deterministic;
    we seed anyway and report that NST is reproducible to within small pixel noise."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
