"""Low-overhead resource sampler.

A daemon thread samples at `interval_s`. The runner also takes a *boundary* sample at the start and end of
every stage, so even stages shorter than the interval have exact process CPU-time and RSS values.

What is (not) measurable here is reported by `capabilities()`; unsupported sensors are never emitted as 0.
"""
import shutil
import subprocess
import threading
import time
import datetime as dt

import psutil

FIELDS = ["t_s", "stage", "boundary", "sys_cpu_pct", "proc_cpu_pct", "proc_cpu_time_s", "cpu_freq_mhz",
          "ram_used_mb", "ram_available_mb", "proc_rss_mb", "gpu_util_pct", "gpu_mem_mb", "gpu_temp_c", "gpu_power_w"]


class ResourceMonitor:
    def __init__(self, interval_s=0.25, gpu_poll=True):
        self.interval_s = float(interval_s)
        self.proc = psutil.Process()
        self.samples = []
        self._stage = "idle"
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._t0 = None
        self._last_wall = None
        self._last_cpu = None
        self.epoch_start_utc = None
        self.thread_cpu_s = None
        self._smi = shutil.which("nvidia-smi") if gpu_poll else None
        self.n_logical = psutil.cpu_count(logical=True) or 1
        self.per_core = []  # list of (t_s, [pct per core])

    # ---- capability report -------------------------------------------------------------------
    def capabilities(self):
        cap = {
            "cpu_utilization": {"supported": True},
            "per_core_utilization": {"supported": True},
            "cpu_time": {"supported": True},
            "cpu_frequency": {"supported": bool(psutil.cpu_freq())},
            "ram": {"supported": True},
            "gpu": {"supported": bool(self._smi), "reason": None if self._smi else "nvidia-smi not found (no NVIDIA GPU/driver)"},
        }
        temps = getattr(psutil, "sensors_temperatures", None)
        ok = bool(temps and temps())
        cap["cpu_temperature"] = {"supported": ok, "reason": None if ok else "no OS-exposed CPU temperature sensor (psutil.sensors_temperatures unsupported on this OS/hardware)"}
        cap["system_temperature"] = dict(cap["cpu_temperature"])
        cap["power_consumption"] = {"supported": False, "reason": "no portable power counter (RAPL / vendor SDK not accessed)"}
        cap["thermal_throttling"] = {"supported": False, "reason": "no throttle flag exposed; only CPU frequency samples (cpu_freq_mhz) are recorded as an indirect indicator"}
        return cap

    # ---- sampling ---------------------------------------------------------------------------
    def _gpu_sample(self):
        if not self._smi:
            return {}
        try:
            r = subprocess.run([self._smi, "--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw",
                                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2)
            p = [x.strip() for x in r.stdout.splitlines()[0].split(",")]

            def f(v):
                try:
                    return float(v)
                except ValueError:
                    return None  # "[N/A]"
            return {"gpu_util_pct": f(p[0]), "gpu_mem_mb": f(p[1]), "gpu_temp_c": f(p[2]), "gpu_power_w": f(p[3])}
        except Exception:
            return {}

    def _sample(self, boundary=False):
        now = time.perf_counter()
        ct = self.proc.cpu_times()
        cpu_t = ct.user + ct.system
        s = {k: None for k in FIELDS}
        s.update(t_s=now - self._t0, stage=self._stage, boundary=boundary, proc_cpu_time_s=cpu_t)
        vm = psutil.virtual_memory()
        s.update(ram_used_mb=(vm.total - vm.available) / 2**20, ram_available_mb=vm.available / 2**20,
                 proc_rss_mb=self.proc.memory_info().rss / 2**20)
        if not boundary:
            cores = psutil.cpu_percent(percpu=True)
            s["sys_cpu_pct"] = sum(cores) / len(cores)
            if self._last_wall is not None and now > self._last_wall:
                s["proc_cpu_pct"] = 100.0 * (cpu_t - self._last_cpu) / (now - self._last_wall)  # % of ONE core; can exceed 100
            self._last_wall, self._last_cpu = now, cpu_t
            f = psutil.cpu_freq()
            s["cpu_freq_mhz"] = f.current if f else None
            s.update(self._gpu_sample())
            self.per_core.append((s["t_s"], cores))
        with self._lock:
            self.samples.append(s)

    def _loop(self):
        t_cpu0 = time.thread_time()
        while not self._stop.wait(self.interval_s):
            self._sample()
        self.thread_cpu_s = time.thread_time() - t_cpu0

    def start(self):
        self._t0 = time.perf_counter()
        self.epoch_start_utc = dt.datetime.now(dt.timezone.utc).isoformat()
        psutil.cpu_percent(percpu=True)  # prime
        ct = self.proc.cpu_times()
        self._last_wall, self._last_cpu = self._t0, ct.user + ct.system
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="resource-monitor")
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def set_stage(self, name, boundary=True):
        """Label subsequent samples and take an exact boundary sample."""
        self._stage = name
        self._sample(boundary=True)   # first sample of the new stage

    def mark(self):
        self._sample(boundary=True)

    # ---- queries ----------------------------------------------------------------------------
    def overhead(self):
        wall = (self.samples[-1]["t_s"] - self.samples[0]["t_s"]) if len(self.samples) > 1 else None
        ts = [s["t_s"] for s in self.samples if not s["boundary"]]
        gaps = [b - a for a, b in zip(ts, ts[1:])]
        return {"configured_interval_s": self.interval_s,
                "mean_actual_interval_s": (sum(gaps) / len(gaps)) if gaps else None,
                "sampling_thread_cpu_s": self.thread_cpu_s,
                "sampling_thread_cpu_fraction_of_one_core": (self.thread_cpu_s / wall) if (self.thread_cpu_s is not None and wall) else None,
                "n_samples": len(self.samples)}


def window_stats(samples, stage, n_logical):
    """Resource statistics for the samples labelled `stage`. Returns a Rec-style dict with provenance."""
    from .schema import Rec
    rec = Rec()
    stages = {stage} if isinstance(stage, str) else set(stage)
    win = [s for s in samples if s["stage"] in stages]
    stage = "+".join(sorted(stages))
    if len(win) < 2:
        for k in ("duration_s", "proc_cpu_avg_pct", "proc_cpu_peak_pct", "sys_cpu_avg_pct", "sys_cpu_peak_pct",
                  "ram_avg_mb", "ram_peak_mb", "ram_initial_mb", "ram_increase_mb", "sys_ram_used_avg_mb",
                  "sys_ram_used_peak_mb", "cpu_time_s"):
            rec.na(k, f"no samples recorded for stage '{stage}'")
        return rec
    t0, t1 = win[0]["t_s"], win[-1]["t_s"]
    rec.put("duration_s", t1 - t0, unit="s")
    cpu = win[-1]["proc_cpu_time_s"] - win[0]["proc_cpu_time_s"]
    wall = max(t1 - t0, 1e-9)
    rec.put("cpu_time_s", cpu, unit="s")
    rec.put("proc_cpu_avg_pct", 100 * cpu / wall, unit="% of one core", kind="calculated")
    rec.put("proc_cpu_avg_pct_of_system", 100 * cpu / wall / n_logical, unit="% of all logical CPUs", kind="calculated")
    per = [s for s in win if not s["boundary"]]
    pc = [s["proc_cpu_pct"] for s in per if s["proc_cpu_pct"] is not None]
    sc = [s["sys_cpu_pct"] for s in per if s["sys_cpu_pct"] is not None]
    if pc:
        rec.put("proc_cpu_peak_pct", max(pc), unit="% of one core")
    else:
        rec.na("proc_cpu_peak_pct", f"stage shorter than sampling interval ({wall:.3f}s); no periodic sample inside it")
    if sc:
        rec.put("sys_cpu_avg_pct", sum(sc) / len(sc), unit="% of all logical CPUs")
        rec.put("sys_cpu_peak_pct", max(sc), unit="% of all logical CPUs")
    else:
        rec.na("sys_cpu_avg_pct", "stage shorter than sampling interval; system-wide CPU needs periodic samples")
        rec.na("sys_cpu_peak_pct", "stage shorter than sampling interval; system-wide CPU needs periodic samples")
    rss = [s["proc_rss_mb"] for s in win]
    rec.put("ram_initial_mb", rss[0], unit="MB (process RSS)")
    rec.put("ram_avg_mb", sum(rss) / len(rss), unit="MB (process RSS)")
    rec.put("ram_peak_mb", max(rss), unit="MB (process RSS)")
    rec.put("ram_increase_mb", max(rss) - rss[0], unit="MB", kind="calculated")
    used = [s["ram_used_mb"] for s in win]
    rec.put("sys_ram_used_avg_mb", sum(used) / len(used), unit="MB (system)")
    rec.put("sys_ram_used_peak_mb", max(used), unit="MB (system)")
    fr = [s["cpu_freq_mhz"] for s in per if s["cpu_freq_mhz"] is not None]
    if fr:
        rec.put("cpu_freq_avg_mhz", sum(fr) / len(fr), unit="MHz")
        rec.put("cpu_freq_min_mhz", min(fr), unit="MHz")
    else:
        rec.na("cpu_freq_avg_mhz", "no periodic samples / frequency unavailable")
    for key, name in (("gpu_util_pct", "gpu_util"), ("gpu_mem_mb", "gpu_mem"), ("gpu_temp_c", "gpu_temp"), ("gpu_power_w", "gpu_power")):
        v = [s[key] for s in per if s[key] is not None]
        if v:
            rec.put(f"{name}_avg", sum(v) / len(v))
            rec.put(f"{name}_peak", max(v))
        else:
            rec.na(f"{name}_avg", "GPU telemetry not available (no NVIDIA GPU / nvidia-smi, or field not exposed)")
            rec.na(f"{name}_peak", "GPU telemetry not available (no NVIDIA GPU / nvidia-smi, or field not exposed)")
    return rec
