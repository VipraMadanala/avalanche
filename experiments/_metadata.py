"""Collect run conditions without changing machine settings."""
from datetime import datetime
import json
from pathlib import Path
import os
import platform
from importlib.metadata import version
import subprocess

import numpy as np


def _command(*args):
    # Decode local console output without allowing a locale to break the run.
    return subprocess.check_output(args, errors="replace", text=True, timeout=5, stderr=subprocess.DEVNULL).strip()


def _optional(fn, *args):
    try:
        return fn(*args)
    except (OSError, AttributeError, ImportError, ValueError, subprocess.SubprocessError):
        return None


def _windows(info):
    import ctypes
    import uuid
    import winreg

    def registry(path, name):
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
            return winreg.QueryValueEx(key, name)[0].strip()

    cpu = _optional(registry, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
                    "ProcessorNameString")
    info["cpu"] = cpu or info["cpu"]
    bios = r"HARDWARE\DESCRIPTION\System\BIOS"
    for field, key in (("model", "SystemProductName"), ("family", "SystemFamily"),
                       ("manufacturer", "SystemManufacturer")):
        info[field] = _optional(registry, bios, key)
    memory = (ctypes.c_ulonglong * 8)()
    memory[0] = ctypes.sizeof(memory)
    if _optional(lambda: ctypes.windll.kernel32.GlobalMemoryStatusEx(memory)):
        info["ram_bytes"] = memory[1]
    buf = ctypes.create_string_buffer(16)
    if _optional(lambda: ctypes.windll.kernel32.GetSystemPowerStatus(buf)):
        ac, flags, percent = buf.raw[:3]
        info.update(ac_status=ac if ac in (0,1) else None,
                    charging=bool(flags & 8) if flags != 255 else None,
                    battery_percent=percent if percent <= 100 else None)
    if _optional(lambda: ctypes.windll.powrprof.PowerGetEffectiveOverlayScheme(buf)) == 0:
        overlay = str(uuid.UUID(bytes_le=buf.raw))
        modes = {"ded574b5-45a0-4f42-8737-46345c09c238": "Best performance",
                 "961cc777-2547-4f9d-8174-7d86181b8a7a": "Best power efficiency",
                 str(uuid.UUID(int=0)): "Balanced"}
        info.update(overlay=overlay, power_mode=modes.get(overlay))
    info["scheme"] = _optional(_command, "powercfg", "/getactivescheme")


def _machine():
    info = dict(cpu=_optional(platform.processor) or None, ram_bytes=None, ac_status=None,
                charging=None, battery_percent=None, power_mode=None, background_load=None)
    if platform.system() == "Windows":
        _optional(_windows, info)
    elif hasattr(os, "sysconf"):
        info["ram_bytes"] = _optional(lambda: os.sysconf("SC_PAGE_SIZE") *
                                      os.sysconf("SC_PHYS_PAGES"))
    return info


def metadata(seed, threads, config):
    # Exclude build-machine paths and local checkout names from public measurements.
    deps = _optional(lambda: np.show_config(mode="dicts").get("Build Dependencies", {}))
    blas = (deps or {}).get("blas") or {}
    checkout = Path(".git").exists()
    status = _optional(_command, "git", "status", "--porcelain") if checkout else None
    return dict(commit=_optional(_command, "git", "rev-parse", "HEAD") if checkout else None,
                dirty=bool(status) if status is not None else None,
                timestamp=datetime.now().astimezone().isoformat(),
                os=_optional(platform.platform), logical_cpus=os.cpu_count(),
                matplotlib=_optional(version, "matplotlib"),
                python=platform.python_version(), numpy=np.__version__,
                blas={key: blas.get(key) for key in ("name","version")},
                thread_env={key: os.getenv(key) for key in
                            ("AVALANCHE_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")},
                threads=threads, seed=seed, config=config, **_machine())


def save_json(path: Path, value):
    # Publish only completed JSON so an interrupted run leaves valid files.
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)
