"""Hardware / software environment detection.

`detected` = what the machine has. What a run actually *used* is recorded per execution
(adapter.runtime_info(): device, threads, precision) -- the two are never conflated.
Anything that cannot be determined is null with a reason in `_unavailable`.
"""
import datetime as dt
import importlib
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import psutil

from .. import __version__
from .schema import Rec

ROOT = Path(__file__).resolve().parents[2]


def _run(cmd, timeout=15):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def _ps(script, timeout=20):
    if platform.system() != "Windows":
        return None
    return _run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script], timeout)


def _vendor(name):
    n = (name or "").lower()
    for key, v in (("nvidia", "NVIDIA"), ("geforce", "NVIDIA"), ("rtx", "NVIDIA"), ("amd", "AMD"), ("radeon", "AMD"),
                   ("intel", "Intel"), ("apple", "Apple"), ("qualcomm", "Qualcomm")):
        if key in n:
            return v
    return None


def git_info():
    rec = Rec()
    if not (ROOT / ".git").exists() and _run(["git", "-C", str(ROOT), "rev-parse", "--is-inside-work-tree"]) is None:
        return rec.na("commit", "project directory is not a git repository")
    h = _run(["git", "-C", str(ROOT), "rev-parse", "HEAD"])
    if h is None:
        return rec.na("commit", "git not available or no commits")
    rec.put("commit", h)
    dirty = _run(["git", "-C", str(ROOT), "status", "--porcelain"])
    rec.put("dirty", bool(dirty))
    return rec


def _cpu():
    rec = Rec()
    try:
        import cpuinfo
        info = cpuinfo.get_cpu_info()
    except Exception:
        info = {}
    model = info.get("brand_raw") or platform.processor() or None
    (rec.put("model", model) if model else rec.na("model", "not reported by OS"))
    vendor = info.get("vendor_id_raw")
    (rec.put("manufacturer", vendor) if vendor else rec.na("manufacturer", "not reported by cpuinfo"))
    rec.put("architecture", info.get("arch_string_raw") or platform.machine())
    phys, logi = psutil.cpu_count(logical=False), psutil.cpu_count(logical=True)
    (rec.put("physical_cores", phys) if phys else rec.na("physical_cores", "psutil could not determine"))
    rec.put("logical_processors", logi)
    f = psutil.cpu_freq()
    if f and f.max:
        rec.put("max_frequency_mhz", round(f.max, 1), unit="MHz")
        rec.put("base_frequency_mhz_at_detection", round(f.current, 1), unit="MHz")
    else:
        rec.na("max_frequency_mhz", "psutil.cpu_freq() unavailable")
    return rec


def _gpu():
    rec = Rec()
    gpus = []
    smi = shutil.which("nvidia-smi")
    if smi:
        out = _run([smi, "--query-gpu=name,memory.total,driver_version,compute_cap", "--format=csv,noheader,nounits"])
        for line in (out or "").splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) >= 4:
                gpus.append({"manufacturer": "NVIDIA", "model": p[0], "memory_mb": float(p[1]), "driver": p[2],
                             "architecture": f"compute capability {p[3]}", "source": "nvidia-smi"})
    if not gpus:
        out = _ps("Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM,DriverVersion | ConvertTo-Json -Compress")
        if out:
            try:
                rows = json.loads(out)
                for r in rows if isinstance(rows, list) else [rows]:
                    ram = r.get("AdapterRAM")
                    gpus.append({"manufacturer": _vendor(r.get("Name")), "model": r.get("Name"),
                                 "memory_mb": round(ram / 2**20) if ram else None, "driver": r.get("DriverVersion"),
                                 "architecture": None, "source": "Win32_VideoController",
                                 "note": "AdapterRAM is a 32-bit WMI field and under-reports GPUs with >4 GiB; may be shared system memory"})
            except Exception:
                pass
    rec["devices"] = gpus
    if not gpus:
        rec.na("devices_reason", "no GPU could be enumerated (no nvidia-smi, WMI query failed or non-Windows)")
    rec["architecture_note"] = "GPU architecture is only reported where the driver exposes it (NVIDIA compute capability)"
    return rec


def _storage(path):
    rec = Rec()
    path = Path(path).resolve()
    drive = path.drive.rstrip(":") if path.drive else None
    if platform.system() == "Windows" and drive:
        out = _ps(f"Get-Partition -DriveLetter {drive} | Get-Disk | Get-PhysicalDisk | "
                  "Select-Object FriendlyName,MediaType,BusType | ConvertTo-Json -Compress")
        if out:
            try:
                d = json.loads(out)
                d = d[0] if isinstance(d, list) else d
                rec.put("benchmark_drive", f"{drive}:")
                (rec.put("media_type", d.get("MediaType")) if d.get("MediaType") not in (None, "", "Unspecified")
                 else rec.na("media_type", "OS reports Unspecified media type"))
                rec["bus_type"] = d.get("BusType")
                rec["device"] = d.get("FriendlyName")
                return rec
            except Exception:
                pass
    elif platform.system() == "Linux":
        for rot in Path("/sys/block").glob("*/queue/rotational"):
            try:
                rec.put("media_type", "HDD" if rot.read_text().strip() == "1" else "SSD/NVMe")
                return rec
            except Exception:
                pass
    return rec.na("media_type", "storage type could not be detected for the output drive")


def _version(mod):
    try:
        m = importlib.import_module(mod)
        return getattr(m, "__version__", "unknown")
    except Exception:
        return None


def _software():
    rec = Rec()
    rec.put("python", sys.version.split()[0])
    rec.put("python_implementation", platform.python_implementation())
    import torch
    rec.put("pytorch", torch.__version__)
    if torch.version.cuda:
        rec.put("cuda", torch.version.cuda)
    else:
        rec.na("cuda", "PyTorch build has no CUDA support (CPU-only wheel)" if not torch.cuda.is_available()
               else "CUDA version not reported")
    ort = _version("onnxruntime")
    (rec.put("onnxruntime", ort) if ort else rec.na("onnxruntime", "not installed (no ONNX-based adapter registered)"))
    rec.put("numpy", _version("numpy"))
    libs = {}
    for m in ("scipy", "soundfile", "demucs", "psutil", "matplotlib", "torchaudio", "librosa"):
        libs[m] = _version(m)
    try:
        import soundfile as sf
        libs["libsndfile"] = sf.__libsndfile_version__
    except Exception:
        libs["libsndfile"] = None
    rec["audio_and_support_libraries"] = libs
    rec["model_frameworks"] = {"demucs": libs.get("demucs")}
    rec.put("inference_backend", "PyTorch eager (no torch.compile / ONNX / TensorRT)")
    rec.put("torch_num_threads_default", torch.get_num_threads())
    rec.put("cuda_available_to_torch", bool(torch.cuda.is_available()))
    return rec


def detect_environment(output_dir="."):
    vm = psutil.virtual_memory()
    hw = Rec()
    hw["cpu"] = _cpu()
    hw["gpu"] = _gpu()
    hw["ram"] = Rec().put("total_mb", round(vm.total / 2**20), unit="MB").put(
        "available_at_detection_mb", round(vm.available / 2**20), unit="MB")
    hw["storage"] = _storage(output_dir)
    env = Rec()
    env["hardware_detected"] = hw
    env["operating_system"] = Rec().put("name", platform.system()).put("release", platform.release()).put(
        "version", platform.version()).put("platform", platform.platform())
    env["software"] = _software()
    env["application"] = Rec().put("version", __version__)
    env["application"]["git"] = git_info()
    env["collected_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    env["note"] = ("'hardware_detected' lists what exists. The device and thread count each run actually used "
                   "are stored per execution (execution.runtime).")
    return env
