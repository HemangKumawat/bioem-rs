"""Hardware provenance, 4 Hz raw resource/thermal telemetry, and publishable SVG renderer.

Designed for reproducible scientific computing benchmarks (DUNEuro Rust+AMGX GPU,
OpenMEEG BEM, Zeffiro, SimNIBS, multi-head sweeps). Records unsmoothed raw sensor
streams with solver phase markers, explicit GPU VRAM & host swap spillover detection,
and publication-ready 4-track vector SVG diagrams (dark + print-light themes).

Never fabricates missing sensors: absent hardware counters are emitted as None / "".

Usage:
    # As a context manager inside any Python benchmark:
    with TelemetryRecorder(out_dir, run_name="malte_9c_gpu") as rec:
        rec.mark("mesh_load")
        ...
        rec.mark("eeg_gpu_solve")
        ...

    # As a standalone CLI wrapper around ANY command (Rust binary, Python, Octave, etc.):
    python3 -m bioem.hw_telemetry --out ./telemetry --name wwu6c -- ./duneuro-amgx ...
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import platform
import shlex
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CSV_COLUMNS = [
    "t_s",
    "phase",
    "gpu_vram_used_mib",
    "gpu_vram_free_mib",
    "proc_gpu_vram_mib",
    "gpu_util_pct",
    "gpu_mem_ctrl_pct",
    "gpu_temp_c",
    "gpu_power_w",
    "cpu_rapl_power_w",
    "gpu_sm_mhz",
    "gpu_mem_mhz",
    "gpu_fan_pct",
    "ram_used_mib",
    "ram_avail_mib",
    "swap_used_mib",
    "proc_rss_mib",
    "proc_swap_mib",
    "pswpin_delta",
    "pswpout_delta",
    "cpu_util_pct",
    "cpu_pkg_temp_c",
    "ddr5_temp_c",
    "nvme_temp_c",
]

GPU_QUERY_FIELDS = [
    "memory.used",
    "memory.free",
    "utilization.gpu",
    "utilization.memory",
    "temperature.gpu",
    "power.draw",
    "clocks.current.sm",
    "clocks.current.memory",
    "fan.speed",
]


def _run_text(cmd: list[str], timeout: float = 5.0) -> str | None:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        if res.returncode == 0:
            return res.stdout.strip()
        return None
    except (OSError, subprocess.SubprocessError):
        return None


def _parse_float(tok: str | None) -> float | None:
    if tok is None:
        return None
    s = tok.strip()
    if not s or s.upper() in {"N/A", "[N/A]", "NONE", "NAN", "[NOT SUPPORTED]"}:
        return None
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def parse_nvidia_smi_line(line: str) -> dict[str, float | None]:
    """Parse one CSV line from `nvidia-smi --query-gpu=... --format=csv,noheader,nounits`."""
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < len(GPU_QUERY_FIELDS):
        return {}
    return {
        "gpu_vram_used_mib": _parse_float(parts[0]),
        "gpu_vram_free_mib": _parse_float(parts[1]),
        "gpu_util_pct": _parse_float(parts[2]),
        "gpu_mem_ctrl_pct": _parse_float(parts[3]),
        "gpu_temp_c": _parse_float(parts[4]),
        "gpu_power_w": _parse_float(parts[5]),
        "gpu_sm_mhz": _parse_float(parts[6]),
        "gpu_mem_mhz": _parse_float(parts[7]),
        "gpu_fan_pct": _parse_float(parts[8]),
    }


def read_proc_meminfo(path: Path = Path("/proc/meminfo")) -> dict[str, float]:
    """Return total/used/avail RAM and swap in MiB from Linux /proc/meminfo."""
    vals_kb: dict[str, float] = {}
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if ":" not in line:
                continue
            k, rest = line.split(":", 1)
            toks = rest.strip().split()
            if toks:
                v = _parse_float(toks[0])
                if v is not None:
                    vals_kb[k.strip()] = v
    except OSError:
        return {}
    mem_total = vals_kb.get("MemTotal", 0.0) / 1024.0
    mem_avail = vals_kb.get("MemAvailable", vals_kb.get("MemFree", 0.0)) / 1024.0
    swap_total = vals_kb.get("SwapTotal", 0.0) / 1024.0
    swap_free = vals_kb.get("SwapFree", 0.0) / 1024.0
    return {
        "ram_total_mib": round(mem_total, 2),
        "ram_used_mib": round(max(0.0, mem_total - mem_avail), 2),
        "ram_avail_mib": round(mem_avail, 2),
        "swap_total_mib": round(swap_total, 2),
        "swap_used_mib": round(max(0.0, swap_total - swap_free), 2),
    }


def read_proc_vmstat_swap(path: Path = Path("/proc/vmstat")) -> tuple[int | None, int | None]:
    """Read cumulative (pswpin, pswpout) page counts from /proc/vmstat."""
    pin = pout = None
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("pswpin "):
                pin = int(line.split()[1])
            elif line.startswith("pswpout "):
                pout = int(line.split()[1])
    except (OSError, ValueError):
        return (None, None)
    return (pin, pout)


def query_gpu_compute_apps() -> list[dict[str, Any]]:
    """Query active NVIDIA compute processes (pid, process_name, used_vram_mib)."""
    out = _run_text(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        timeout=3.0,
    )
    if not out:
        return []
    apps: list[dict[str, Any]] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        pid = int(parts[0]) if parts[0].isdigit() else None
        mib = _parse_float(parts[-1])
        name = ",".join(parts[1:-1]).strip()
        if pid is not None:
            apps.append({"pid": pid, "name": name, "vram_mib": mib})
    return apps


def read_intel_rapl_uj(
    path: Path = Path("/sys/class/powercap/intel-rapl:0/energy_uj"),
) -> int | None:
    """Read Intel RAPL package energy counter in microjoules if readable (never bypasses perms)."""
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _collect_proc_tree_pids(root_pid: int | None) -> set[int]:
    """Return `root_pid` and all its descendant PIDs from /proc."""
    if root_pid is None:
        return set()
    proc_root = Path("/proc")
    if not (proc_root / str(root_pid)).exists():
        return set()

    children: dict[int, list[int]] = {}
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            stat = (entry / "stat").read_text(encoding="utf-8")
            rp = stat.rfind(")")
            if rp < 0:
                continue
            fields = stat[rp + 2 :].split()
            if len(fields) >= 2:
                ppid = int(fields[1])
                children.setdefault(ppid, []).append(pid)
        except (OSError, ValueError):
            continue

    pids = [root_pid]
    seen = {root_pid}
    idx = 0
    while idx < len(pids):
        cur = pids[idx]
        idx += 1
        for ch in children.get(cur, ()):
            if ch not in seen:
                seen.add(ch)
                pids.append(ch)
    return seen


def read_proc_tree_mem_mib(root_pid: int | None) -> tuple[float | None, float | None, set[int]]:
    """Sum VmRSS and VmSwap (MiB) across `root_pid` and its descendants, returning PID set."""
    pids = _collect_proc_tree_pids(root_pid)
    if not pids:
        return (None, None, set())
    proc_root = Path("/proc")
    rss_kb = 0.0
    swap_kb = 0.0
    any_ok = False
    for pid in pids:
        try:
            for line in (proc_root / str(pid) / "status").read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    v = _parse_float(line.split()[1])
                    if v is not None:
                        rss_kb += v
                        any_ok = True
                elif line.startswith("VmSwap:"):
                    v = _parse_float(line.split()[1])
                    if v is not None:
                        swap_kb += v
                        any_ok = True
        except OSError:
            continue
    if not any_ok:
        return (None, None, pids)
    return (round(rss_kb / 1024.0, 2), round(swap_kb / 1024.0, 2), pids)


def read_cpu_jiffies(path: Path = Path("/proc/stat")) -> tuple[int, int] | None:
    """Return (total_jiffies, idle_jiffies) from aggregate `cpu ` line in /proc/stat."""
    try:
        first = path.read_text(encoding="utf-8").splitlines()[0]
        if not first.startswith("cpu "):
            return None
        nums = [int(x) for x in first.split()[1:]]
        idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
        return (sum(nums), idle)
    except (OSError, ValueError, IndexError):
        return None


def discover_hwmon_sensors(hwmon_root: Path = Path("/sys/class/hwmon")) -> dict[str, list[Path]]:
    """Map semantic thermal channels ('cpu_pkg', 'ddr5', 'nvme') to sysfs temp*_input files."""
    found: dict[str, list[Path]] = {"cpu_pkg": [], "ddr5": [], "nvme": []}
    if not hwmon_root.exists():
        return found
    for hdir in sorted(hwmon_root.glob("hwmon*")):
        try:
            name = (hdir / "name").read_text(encoding="utf-8").strip().lower()
        except OSError:
            continue
        if name in {"coretemp", "k10temp", "zenpower"}:
            pkg_files: list[Path] = []
            fallback: list[Path] = []
            for tf in sorted(hdir.glob("temp*_input")):
                lbl_f = hdir / tf.name.replace("_input", "_label")
                lbl = ""
                if lbl_f.exists():
                    try:
                        lbl = lbl_f.read_text(encoding="utf-8").strip().lower()
                    except OSError:
                        lbl = ""
                if "package" in lbl or "tctl" in lbl or "tdie" in lbl:
                    pkg_files.append(tf)
                else:
                    fallback.append(tf)
            found["cpu_pkg"].extend(pkg_files or fallback[:1])
        elif name in {"spd5118", "jc42"}:
            found["ddr5"].extend(sorted(hdir.glob("temp*_input")))
        elif name == "nvme":
            comp: list[Path] = []
            for tf in sorted(hdir.glob("temp*_input")):
                lbl_f = hdir / tf.name.replace("_input", "_label")
                lbl = ""
                if lbl_f.exists():
                    try:
                        lbl = lbl_f.read_text(encoding="utf-8").strip().lower()
                    except OSError:
                        lbl = ""
                if "composite" in lbl or tf.name == "temp1_input":
                    comp.append(tf)
            found["nvme"].extend(comp)
    return found


def _read_max_temp_c(files: list[Path]) -> float | None:
    vals: list[float] = []
    for f in files:
        try:
            raw = float(f.read_text(encoding="utf-8").strip())
            c = raw / 1000.0 if abs(raw) > 250.0 else raw
            if -40.0 <= c <= 150.0:
                vals.append(c)
        except (OSError, ValueError):
            continue
    return round(max(vals), 2) if vals else None


def collect_hardware_spec(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Collect verified static machine & software provenance for reproducible reporting."""
    mem = read_proc_meminfo()
    cpu_info: dict[str, Any] = {
        "logical_cpus": os.cpu_count(),
        "architecture": platform.machine(),
    }
    lscpu_out = _run_text(["lscpu"])
    if lscpu_out:
        for line in lscpu_out.splitlines():
            if ":" not in line:
                continue
            k, v = [p.strip() for p in line.split(":", 1)]
            if k == "Model name":
                cpu_info["model"] = v
            elif k == "Core(s) per socket":
                cpu_info["cores_per_socket"] = int(v) if v.isdigit() else v
            elif k == "Socket(s)":
                cpu_info["sockets"] = int(v) if v.isdigit() else v
            elif k == "CPU max MHz":
                cpu_info["max_mhz"] = _parse_float(v)
            elif k == "L3 cache":
                cpu_info["l3_cache"] = v

    gpu_info: dict[str, Any] | None = None
    nv_static = _run_text(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max,power.limit,vbios_version",
            "--format=csv,noheader,nounits",
        ]
    )
    if nv_static:
        first = [p.strip() for p in nv_static.splitlines()[0].split(",")]
        if len(first) >= 6:
            gpu_info = {
                "name": first[0],
                "vram_total_mib": _parse_float(first[1]),
                "driver_version": first[2],
                "pcie_gen_max": int(first[3]) if first[3].isdigit() else first[3],
                "pcie_width_max": int(first[4]) if first[4].isdigit() else first[4],
                "power_limit_w": _parse_float(first[5]),
                "vbios_version": first[6] if len(first) > 6 else None,
            }
        nvcc_ver = _run_text(["nvcc", "--version"])
        if nvcc_ver and gpu_info is not None:
            for line in nvcc_ver.splitlines():
                if "release " in line:
                    gpu_info["cuda_toolchain"] = line.strip()
                    break

    storage: list[dict[str, str]] = []
    lsblk_out = _run_text(["lsblk", "-d", "-n", "-o", "NAME,MODEL,SIZE,TRAN"])
    if lsblk_out:
        for line in lsblk_out.splitlines():
            parts = line.split()
            if not parts or parts[0].startswith("loop"):
                continue
            storage.append({"raw": line.strip()})

    git_sha = _run_text(["git", "rev-parse", "--short", "HEAD"])
    rustc_ver = _run_text(["rustc", "--version"])
    gcc_out = _run_text(["gcc", "--version"])
    gcc_ver = gcc_out.splitlines()[0].strip() if gcc_out else None
    ldd_out = _run_text(["ldd", "--version"])
    glibc_ver = ldd_out.splitlines()[0].strip() if ldd_out else None

    os_release: dict[str, str] = {}
    os_rel_path = Path("/etc/os-release")
    if os_rel_path.exists():
        try:
            for line in os_rel_path.read_text(encoding="utf-8").splitlines():
                if "=" not in line or line.lstrip().startswith("#"):
                    continue
                k, v = line.split("=", 1)
                os_release[k.strip()] = v.strip().strip('"')
        except OSError:
            pass

    packages: dict[str, str] = {}
    pkg_names = ["omarchy", "linux-omarchy", "nvidia-open-dkms", "nvidia-dkms", "nvidia-utils", "cuda"]
    for pkg in pkg_names:
        out = _run_text(["pacman", "-Q", pkg])
        if out:
            parts = out.split()
            if len(parts) >= 2:
                packages[parts[0]] = parts[1]

    spec: dict[str, Any] = {
        "captured_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "hostname": socket.gethostname(),
        "os": {
            "system": platform.system(),
            "distro": os_release.get("PRETTY_NAME") or os_release.get("NAME"),
            "version_id": os_release.get("VERSION_ID"),
            "build_id": os_release.get("BUILD_ID"),
            "omarchy_pkg": packages.get("omarchy"),
            "kernel_pkg": packages.get("linux-omarchy"),
            "release": platform.release(),
            "version": platform.version(),
        },
        "cpu": cpu_info,
        "memory": {
            "ram_total_mib": mem.get("ram_total_mib"),
            "swap_total_mib": mem.get("swap_total_mib"),
            "baseline_ram_used_mib": mem.get("ram_used_mib"),
            "baseline_swap_used_mib": mem.get("swap_used_mib"),
        },
        "gpu": gpu_info,
        "gpu_compute_apps_at_start": query_gpu_compute_apps(),
        "cpu_rapl_readable": read_intel_rapl_uj() is not None,
        "drivers_and_packages": packages,
        "storage": storage,
        "software": {
            "python": platform.python_version(),
            "rustc": rustc_ver,
            "gcc": gcc_ver,
            "glibc": glibc_ver,
            "git_sha": git_sha,
        },
    }
    if extra:
        spec["extra"] = extra
    return spec


@dataclass
class TelemetryRecorder:
    """Background 4 Hz hardware telemetry recorder with phase markers and SVG export."""

    out_dir: Path
    run_name: str = "run"
    interval_s: float = 0.25
    target_pid: int | None = None
    extra_spec: dict[str, Any] = field(default_factory=dict)

    _phase: str = field(default="init", init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    _stop_evt: threading.Event = field(default_factory=threading.Event, init=False)
    _thread: threading.Thread | None = field(default=None, init=False)
    _gpu_proc: subprocess.Popen[str] | None = field(default=None, init=False)
    _gpu_reader: threading.Thread | None = field(default=None, init=False)
    _apps_thread: threading.Thread | None = field(default=None, init=False)
    _gpu_latest: dict[str, float | None] = field(default_factory=dict, init=False)
    _apps_latest: list[dict[str, Any]] = field(default_factory=list, init=False)
    _rows: list[dict[str, Any]] = field(default_factory=list, init=False)
    _hwmon: dict[str, list[Path]] = field(default_factory=dict, init=False)
    _t0: float = field(default=0.0, init=False)
    _spec: dict[str, Any] = field(default_factory=dict, init=False)

    def mark(self, phase: str) -> None:
        """Tag subsequent telemetry samples with a clean solver phase label."""
        with self._lock:
            self._phase = phase.strip() or "run"

    def _start_gpu_stream(self) -> None:
        ms = max(100, int(round(self.interval_s * 1000)))
        cmd = [
            "nvidia-smi",
            f"--query-gpu={','.join(GPU_QUERY_FIELDS)}",
            "--format=csv,noheader,nounits",
            "-lms",
            str(ms),
        ]
        try:
            self._gpu_proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
        except OSError:
            self._gpu_proc = None
            return

        def _pump() -> None:
            assert self._gpu_proc is not None and self._gpu_proc.stdout is not None
            for line in self._gpu_proc.stdout:
                parsed = parse_nvidia_smi_line(line)
                if parsed:
                    with self._lock:
                        self._gpu_latest = parsed
                if self._stop_evt.is_set():
                    break

        self._gpu_reader = threading.Thread(target=_pump, name="telemetry-gpu", daemon=True)
        self._gpu_reader.start()

        def _poll_apps() -> None:
            while not self._stop_evt.is_set():
                apps = query_gpu_compute_apps()
                with self._lock:
                    self._apps_latest = apps
                self._stop_evt.wait(1.0)

        self._apps_thread = threading.Thread(target=_poll_apps, name="telemetry-gpu-apps", daemon=True)
        self._apps_thread.start()

    def _sample_loop(self) -> None:
        prev_cpu = read_cpu_jiffies()
        prev_pin, prev_pout = read_proc_vmstat_swap()
        prev_rapl = read_intel_rapl_uj()
        prev_rapl_t = time.monotonic()
        while not self._stop_evt.is_set():
            now_mono = time.monotonic()
            now = now_mono - self._t0
            mem = read_proc_meminfo()
            pin, pout = read_proc_vmstat_swap()
            d_pin = (pin - prev_pin) if (pin is not None and prev_pin is not None) else None
            d_pout = (pout - prev_pout) if (pout is not None and prev_pout is not None) else None
            if pin is not None:
                prev_pin = pin
            if pout is not None:
                prev_pout = pout

            cur_cpu = read_cpu_jiffies()
            cpu_pct: float | None = None
            if cur_cpu is not None and prev_cpu is not None:
                dtot = cur_cpu[0] - prev_cpu[0]
                didle = cur_cpu[1] - prev_cpu[1]
                if dtot > 0:
                    cpu_pct = round(100.0 * max(0.0, min(1.0, 1.0 - didle / dtot)), 2)
            if cur_cpu is not None:
                prev_cpu = cur_cpu

            cur_rapl = read_intel_rapl_uj()
            cpu_rapl_w: float | None = None
            if cur_rapl is not None and prev_rapl is not None:
                dt_r = now_mono - prev_rapl_t
                if dt_r > 0.01 and cur_rapl >= prev_rapl:
                    cpu_rapl_w = round((cur_rapl - prev_rapl) / (dt_r * 1e6), 2)
            if cur_rapl is not None:
                prev_rapl = cur_rapl
                prev_rapl_t = now_mono

            proc_rss, proc_swap, pids = read_proc_tree_mem_mib(self.target_pid)
            with self._lock:
                phase = self._phase
                gpu = dict(self._gpu_latest)
                apps = list(self._apps_latest)
            last_proc_vram: float | None = None
            if self._gpu_proc is not None and pids:
                owned = [a["vram_mib"] for a in apps if a["pid"] in pids and a["vram_mib"] is not None]
                last_proc_vram = round(sum(owned), 2) if owned else 0.0

            row: dict[str, Any] = {
                "t_s": round(now, 3),
                "phase": phase,
                "gpu_vram_used_mib": gpu.get("gpu_vram_used_mib"),
                "gpu_vram_free_mib": gpu.get("gpu_vram_free_mib"),
                "proc_gpu_vram_mib": last_proc_vram,
                "gpu_util_pct": gpu.get("gpu_util_pct"),
                "gpu_mem_ctrl_pct": gpu.get("gpu_mem_ctrl_pct"),
                "gpu_temp_c": gpu.get("gpu_temp_c"),
                "gpu_power_w": gpu.get("gpu_power_w"),
                "cpu_rapl_power_w": cpu_rapl_w,
                "gpu_sm_mhz": gpu.get("gpu_sm_mhz"),
                "gpu_mem_mhz": gpu.get("gpu_mem_mhz"),
                "gpu_fan_pct": gpu.get("gpu_fan_pct"),
                "ram_used_mib": mem.get("ram_used_mib"),
                "ram_avail_mib": mem.get("ram_avail_mib"),
                "swap_used_mib": mem.get("swap_used_mib"),
                "proc_rss_mib": proc_rss,
                "proc_swap_mib": proc_swap,
                "pswpin_delta": d_pin,
                "pswpout_delta": d_pout,
                "cpu_util_pct": cpu_pct,
                "cpu_pkg_temp_c": _read_max_temp_c(self._hwmon.get("cpu_pkg", [])),
                "ddr5_temp_c": _read_max_temp_c(self._hwmon.get("ddr5", [])),
                "nvme_temp_c": _read_max_temp_c(self._hwmon.get("nvme", [])),
            }
            self._rows.append(row)
            self._stop_evt.wait(self.interval_s)

    def start(self) -> TelemetryRecorder:
        self.out_dir = Path(self.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        if self.target_pid is None:
            self.target_pid = os.getpid()
        self._hwmon = discover_hwmon_sensors()
        self._spec = collect_hardware_spec(
            extra={"run_name": self.run_name, **self.extra_spec}
        )
        self._t0 = time.monotonic()
        self._stop_evt.clear()
        self._start_gpu_stream()
        # Brief settle so first sample captures live GPU reading if available
        if self._gpu_proc is not None:
            time.sleep(min(0.15, self.interval_s))
        self._thread = threading.Thread(target=self._sample_loop, name="telemetry-poll", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> dict[str, Any]:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._gpu_proc is not None:
            self._gpu_proc.terminate()
            try:
                self._gpu_proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._gpu_proc.kill()
        if self._gpu_reader is not None:
            self._gpu_reader.join(timeout=1.0)

        spec_path = self.out_dir / "hardware_spec.json"
        csv_path = self.out_dir / "telemetry_raw.csv"
        sum_path = self.out_dir / "telemetry_summary.json"
        svg_dark = self.out_dir / "telemetry_raw_dark.svg"
        svg_pub = self.out_dir / "telemetry_raw_pub.svg"

        spec_path.write_text(json.dumps(self._spec, indent=2) + "\n", encoding="utf-8")
        write_telemetry_csv(csv_path, self._rows)
        summary = summarize_telemetry(self._rows, self._spec)
        sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if self._rows:
            svg_dark.write_text(
                render_telemetry_svg(self._rows, self._spec, summary, theme="dark"),
                encoding="utf-8",
            )
            svg_pub.write_text(
                render_telemetry_svg(self._rows, self._spec, summary, theme="light"),
                encoding="utf-8",
            )
        return summary

    def __enter__(self) -> TelemetryRecorder:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


def write_telemetry_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for r in rows:
            out = {k: ("" if r.get(k) is None else r.get(k)) for k in CSV_COLUMNS}
            writer.writerow(out)


def _stats(vals: list[float]) -> dict[str, float] | None:
    if not vals:
        return None
    s = sorted(vals)
    n = len(s)
    med = s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])
    return {
        "min": round(s[0], 3),
        "median": round(med, 3),
        "max": round(s[-1], 3),
        "n": n,
    }


def _integrate_trapezoid(pts: list[tuple[float, float]]) -> float | None:
    if len(pts) < 2:
        return None
    ej = 0.0
    for (t0, p0), (t1, p1) in zip(pts, pts[1:]):
        ej += 0.5 * (p0 + p1) * max(0.0, t1 - t0)
    return round(ej, 2)


def summarize_telemetry(rows: list[dict[str, Any]], spec: dict[str, Any]) -> dict[str, Any]:
    """Compute peak/median stats, dedicated baseline-subtracted energy, spillover, and phases."""
    def col(name: str, subset: list[dict[str, Any]] | None = None) -> list[float]:
        src = rows if subset is None else subset
        return [float(r[name]) for r in src if r.get(name) is not None]

    duration_s = round(float(rows[-1]["t_s"]) - float(rows[0]["t_s"]), 3) if len(rows) >= 2 else 0.0

    # Separate quiet baseline/cooldown windows from active compute phases
    idle_rows = [r for r in rows if str(r.get("phase", "")) == "idle_baseline"]
    compute_rows = [r for r in rows if str(r.get("phase", "")) not in {"idle_baseline", "cooldown"}]
    active_rows = compute_rows or rows

    gpu_pts_all = [(float(r["t_s"]), float(r["gpu_power_w"])) for r in rows if r.get("gpu_power_w") is not None]
    gpu_energy_j = _integrate_trapezoid(gpu_pts_all)

    # Dedicated (baseline-subtracted) GPU compute power & energy
    idle_gpu_vals = col("gpu_power_w", idle_rows)
    idle_gpu_w = _stats(idle_gpu_vals)["median"] if idle_gpu_vals else (
        float(rows[0]["gpu_power_w"]) if (rows and rows[0].get("gpu_power_w") is not None) else None
    )
    ded_gpu_energy_j: float | None = None
    ded_gpu_peak_w: float | None = None
    if idle_gpu_w is not None:
        ded_pts = [
            (float(r["t_s"]), max(0.0, float(r["gpu_power_w"]) - idle_gpu_w))
            for r in active_rows
            if r.get("gpu_power_w") is not None
        ]
        ded_gpu_energy_j = _integrate_trapezoid(ded_pts)
        if ded_pts:
            ded_gpu_peak_w = round(max(p for _, p in ded_pts), 2)

    # Optional Intel RAPL CPU package power & dedicated energy
    cpu_pts_all = [(float(r["t_s"]), float(r["cpu_rapl_power_w"])) for r in rows if r.get("cpu_rapl_power_w") is not None]
    cpu_energy_j = _integrate_trapezoid(cpu_pts_all)
    idle_cpu_vals = col("cpu_rapl_power_w", idle_rows)
    idle_cpu_w = _stats(idle_cpu_vals)["median"] if idle_cpu_vals else None
    ded_cpu_energy_j: float | None = None
    if idle_cpu_w is not None:
        ded_cpu_pts = [
            (float(r["t_s"]), max(0.0, float(r["cpu_rapl_power_w"]) - idle_cpu_w))
            for r in active_rows
            if r.get("cpu_rapl_power_w") is not None
        ]
        ded_cpu_energy_j = _integrate_trapezoid(ded_cpu_pts)

    vram_vals = col("gpu_vram_used_mib")
    proc_vram_vals = col("proc_gpu_vram_mib")
    vram_total = (spec.get("gpu") or {}).get("vram_total_mib")
    vram_baseline = vram_vals[0] if vram_vals else None
    vram_peak = max(vram_vals) if vram_vals else None
    vram_delta = round(vram_peak - vram_baseline, 2) if (vram_peak is not None and vram_baseline is not None) else None
    vram_headroom_pct = (
        round(100.0 * (1.0 - vram_peak / vram_total), 2)
        if (vram_peak is not None and vram_total)
        else None
    )

    swap_vals = col("swap_used_mib")
    swap_baseline = swap_vals[0] if swap_vals else None
    swap_peak = max(swap_vals) if swap_vals else None
    swap_delta_mib = round(swap_peak - swap_baseline, 2) if (swap_peak is not None and swap_baseline is not None) else None
    proc_swap_peak = max(col("proc_swap_mib"), default=None)
    pages_in = int(sum(col("pswpin_delta"))) if col("pswpin_delta") else 0
    pages_out = int(sum(col("pswpout_delta"))) if col("pswpout_delta") else 0

    # Phase breakdown (contiguous spans)
    phases: list[dict[str, Any]] = []
    if rows:
        cur = str(rows[0].get("phase", "run"))
        t_start = float(rows[0]["t_s"])
        for r in rows[1:]:
            p = str(r.get("phase", "run"))
            if p != cur:
                t_end = float(r["t_s"])
                phases.append({"phase": cur, "t_start_s": round(t_start, 3), "t_end_s": round(t_end, 3), "dur_s": round(t_end - t_start, 3)})
                cur = p
                t_start = t_end
        t_end = float(rows[-1]["t_s"])
        phases.append({"phase": cur, "t_start_s": round(t_start, 3), "t_end_s": round(t_end, 3), "dur_s": round(t_end - t_start, 3)})

    return {
        "run_name": (spec.get("extra") or {}).get("run_name", "run"),
        "hostname": spec.get("hostname"),
        "n_samples": len(rows),
        "duration_s": duration_s,
        "gpu_vram_used_mib": _stats(vram_vals),
        "proc_gpu_vram_mib": _stats(proc_vram_vals),
        "gpu_vram_delta_mib": vram_delta,
        "gpu_vram_headroom_pct": vram_headroom_pct,
        "gpu_temp_c": _stats(col("gpu_temp_c")),
        "gpu_power_w": _stats(col("gpu_power_w")),
        "cpu_rapl_power_w": _stats(col("cpu_rapl_power_w")),
        "gpu_util_pct": _stats(col("gpu_util_pct")),
        "gpu_sm_mhz": _stats(col("gpu_sm_mhz")),
        "gpu_energy_kj": round(gpu_energy_j / 1000.0, 4) if gpu_energy_j is not None else None,
        "gpu_energy_wh": round(gpu_energy_j / 3600.0, 4) if gpu_energy_j is not None else None,
        "dedicated_compute_power": {
            "has_explicit_idle_window": bool(idle_rows),
            "idle_gpu_power_w": round(idle_gpu_w, 2) if idle_gpu_w is not None else None,
            "peak_excess_gpu_w": ded_gpu_peak_w,
            "dedicated_gpu_energy_kj": round(ded_gpu_energy_j / 1000.0, 4) if ded_gpu_energy_j is not None else None,
            "dedicated_gpu_energy_wh": round(ded_gpu_energy_j / 3600.0, 4) if ded_gpu_energy_j is not None else None,
            "idle_cpu_rapl_w": round(idle_cpu_w, 2) if idle_cpu_w is not None else None,
            "total_cpu_rapl_energy_kj": round(cpu_energy_j / 1000.0, 4) if cpu_energy_j is not None else None,
            "dedicated_cpu_rapl_energy_kj": round(ded_cpu_energy_j / 1000.0, 4) if ded_cpu_energy_j is not None else None,
        },
        "ram_used_mib": _stats(col("ram_used_mib")),
        "proc_rss_mib": _stats(col("proc_rss_mib")),
        "cpu_util_pct": _stats(col("cpu_util_pct")),
        "cpu_pkg_temp_c": _stats(col("cpu_pkg_temp_c")),
        "ddr5_temp_c": _stats(col("ddr5_temp_c")),
        "nvme_temp_c": _stats(col("nvme_temp_c")),
        "spillover": {
            "vram_spillover_likely": bool(vram_headroom_pct is not None and vram_headroom_pct < 5.0),
            "host_swap_delta_mib": swap_delta_mib,
            "proc_swap_peak_mib": proc_swap_peak,
            "swap_pages_in": pages_in,
            "swap_pages_out": pages_out,
            "host_spillover_detected": bool(
                (proc_swap_peak is not None and proc_swap_peak > 4.0)
                or pages_out > 256
                or (swap_delta_mib is not None and swap_delta_mib > 32.0)
            ),
        },
        "phases": phases,
    }


def _esc(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def render_telemetry_svg(
    rows: list[dict[str, Any]],
    spec: dict[str, Any],
    summary: dict[str, Any],
    theme: str = "dark",
) -> str:
    """Render a raw unsmoothed 4-track publication SVG diagram (dark or light print theme)."""
    is_light = theme == "light"
    bg = "#FFFFFF" if is_light else "#0B1118"
    panel = "#F8FAFC" if is_light else "#101822"
    border = "#CBD5E1" if is_light else "#1E2D3E"
    grid = "#E2E8F0" if is_light else "#1A2635"
    ink = "#0F172A" if is_light else "#EAF0F6"
    muted = "#475569" if is_light else "#93A7BC"
    c_vram = "#0F766E" if is_light else "#2DD4BF"
    c_ram = "#0369A1" if is_light else "#38BDF8"
    c_swap = "#BE123C" if is_light else "#FB7185"
    c_gtemp = "#E11D48" if is_light else "#FB7185"
    c_ctemp = "#D97706" if is_light else "#F59E0B"
    c_dtemp = "#7C3AED" if is_light else "#A78BFA"
    c_ntemp = "#0D9488" if is_light else "#2DD4BF"
    c_pwr = "#B45309" if is_light else "#FBBF24"

    W, H = 1120, 820
    pad_l, pad_r = 76, 36
    pw = W - pad_l - pad_r
    t_vals = [float(r["t_s"]) for r in rows]
    t_min = t_vals[0] if t_vals else 0.0
    t_max = max(t_min + 0.5, t_vals[-1] if t_vals else 1.0)

    def x_of(t: float) -> float:
        return pad_l + ((t - t_min) / (t_max - t_min)) * pw

    def polyline(key: str, y0: float, ph: float, y_min: float, y_max: float, scale: float = 1.0) -> str:
        pts: list[str] = []
        span = max(1e-6, y_max - y_min)
        for r in rows:
            v = r.get(key)
            if v is None:
                continue
            sv = float(v) * scale
            x = x_of(float(r["t_s"]))
            y = y0 + ph - ((min(y_max, max(y_min, sv)) - y_min) / span) * ph
            pts.append(f"{x:.1f},{y:.1f}")
        return " ".join(pts)

    gpu = spec.get("gpu") or {}
    cpu = spec.get("cpu") or {}
    mem_spec = spec.get("memory") or {}
    vram_cap_gb = (gpu.get("vram_total_mib") or 16303.0) / 1024.0
    ram_cap_gb = (mem_spec.get("ram_total_mib") or 32768.0) / 1024.0

    # Dynamic upper bounds with clean headroom
    max_mem_gb = max(
        [vram_cap_gb * 0.25]
        + [float(r["gpu_vram_used_mib"]) / 1024.0 for r in rows if r.get("gpu_vram_used_mib") is not None]
        + [float(r["ram_used_mib"]) / 1024.0 for r in rows if r.get("ram_used_mib") is not None]
        + [float(r["swap_used_mib"]) / 1024.0 for r in rows if r.get("swap_used_mib") is not None]
    )
    y_mem_max = max(18.0, math.ceil((max_mem_gb * 1.15) / 4.0) * 4.0)
    y_pwr_max = max(120.0, float(gpu.get("power_limit_w") or 300.0))

    tracks = [
        {"title": "1. Memory & Spillover (GiB raw)", "y0": 82, "h": 148, "ymin": 0.0, "ymax": y_mem_max, "unit": "GiB"},
        {"title": "2. Raw Die & Board Temperatures (°C)", "y0": 258, "h": 148, "ymin": 20.0, "ymax": 100.0, "unit": "°C"},
        {"title": "3. Compute Utilization (%)", "y0": 434, "h": 132, "ymin": 0.0, "ymax": 100.0, "unit": "%"},
        {"title": "4. GPU Power Draw (W) & Energy", "y0": 594, "h": 132, "ymin": 0.0, "ymax": y_pwr_max, "unit": "W"},
    ]

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="{bg}"/>',
        f'<text x="{pad_l}" y="30" fill="{ink}" font-family="ui-sans-serif,system-ui,sans-serif" font-size="18" font-weight="700">'
        f'Raw Hardware Telemetry &amp; Thermal Profile &#8212; {_esc(str(summary.get("run_name", "run")))}</text>',
    ]

    sp = summary.get("spillover") or {}
    vram_s = summary.get("gpu_vram_used_mib") or {}
    sub = (
        f'{spec.get("hostname", "host")} | {cpu.get("model", "CPU")} | {gpu.get("name", "No GPU")} '
        f'| Peak VRAM {vram_s.get("max", 0):.0f} MiB | Swap out {sp.get("swap_pages_out", 0)} pages '
        f'| Energy {summary.get("gpu_energy_kj") if summary.get("gpu_energy_kj") is not None else "n/a"} kJ'
    )
    parts.append(
        f'<text x="{pad_l}" y="52" fill="{muted}" font-family="ui-monospace,monospace" font-size="11.5">{_esc(sub)}</text>'
    )

    phases = summary.get("phases") or []

    for tr in tracks:
        y0, th, ymin, ymax = tr["y0"], tr["h"], tr["ymin"], tr["ymax"]
        parts.append(f'<rect x="{pad_l}" y="{y0}" width="{pw}" height="{th}" rx="6" fill="{panel}" stroke="{border}"/>')
        parts.append(
            f'<text x="{pad_l + 8}" y="{y0 - 7}" fill="{ink}" font-family="ui-sans-serif,system-ui,sans-serif" font-size="12.5" font-weight="600">'
            f'{_esc(tr["title"])}</text>'
        )
        # Shaded solver phases (suppress overlapping short-phase labels cleanly)
        last_lbl_end = -1e9
        for pi, ph in enumerate(phases):
            px0, px1 = x_of(ph["t_start_s"]), x_of(ph["t_end_s"])
            if pi % 2 == 1:
                fill_ph = "rgba(15,23,42,0.035)" if is_light else "rgba(148,163,184,0.045)"
                parts.append(f'<rect x="{px0:.1f}" y="{y0}" width="{max(0.5, px1 - px0):.1f}" height="{th}" fill="{fill_ph}"/>')
            if pi > 0:
                parts.append(f'<line x1="{px0:.1f}" y1="{y0}" x2="{px0:.1f}" y2="{y0 + th}" stroke="{border}" stroke-dasharray="3 3"/>')
            est_w = len(ph["phase"]) * 6.2 + 10
            if tr is tracks[0] and (px1 - px0) > est_w and (px0 + 5) > last_lbl_end + 6:
                parts.append(
                    f'<text x="{px0 + 5:.1f}" y="{y0 + 13}" fill="{muted}" font-family="ui-monospace,monospace" font-size="10">'
                    f'{_esc(ph["phase"])}</text>'
                )
                last_lbl_end = px0 + 5 + est_w
        # Y grid ticks
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            val = ymin + (ymax - ymin) * frac
            gy = y0 + th - frac * th
            parts.append(f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{pad_l + pw}" y2="{gy:.1f}" stroke="{grid}" stroke-width="1"/>')
            parts.append(
                f'<text x="{pad_l - 8}" y="{gy + 3.5:.1f}" text-anchor="end" fill="{muted}" font-family="ui-monospace,monospace" font-size="10">'
                f'{val:.0f}</text>'
            )

    # Track 1 curves: VRAM ceiling, RAM ceiling, VRAM, RAM, Swap, Proc RSS
    t1 = tracks[0]
    for cap_v, cap_col, cap_lbl in [
        (vram_cap_gb, c_vram, f"VRAM cap {vram_cap_gb:.1f} GiB"),
        (ram_cap_gb, c_ram, f"RAM cap {ram_cap_gb:.0f} GiB"),
    ]:
        if cap_v <= t1["ymax"]:
            cy = t1["y0"] + t1["h"] - (cap_v / t1["ymax"]) * t1["h"]
            parts.append(f'<line x1="{pad_l}" y1="{cy:.1f}" x2="{pad_l + pw}" y2="{cy:.1f}" stroke="{cap_col}" stroke-dasharray="5 4" opacity="0.55"/>')
            parts.append(f'<text x="{pad_l + pw - 6}" y="{cy - 4:.1f}" text-anchor="end" fill="{cap_col}" font-family="ui-monospace,monospace" font-size="9.5">{_esc(cap_lbl)}</text>')

    for key, col, lbl, sw in [
        ("gpu_vram_used_mib", c_vram, "GPU VRAM", 2.2),
        ("ram_used_mib", c_ram, "Host RAM", 1.8),
        ("proc_rss_mib", c_dtemp, "Solver RSS", 1.6),
        ("swap_used_mib", c_swap, "Host Swap", 1.8),
    ]:
        pts = polyline(key, t1["y0"], t1["h"], t1["ymin"], t1["ymax"], scale=1.0 / 1024.0)
        if pts:
            parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="{sw}" points="{pts}"/>')
    parts.append(
        f'<text x="{pad_l + pw}" y="{t1["y0"] - 7}" text-anchor="end" font-family="ui-monospace,monospace" font-size="10.5">'
        f'<tspan fill="{c_vram}">&#9632; GPU VRAM</tspan>  '
        f'<tspan fill="{c_ram}">&#9632; Host RAM</tspan>  '
        f'<tspan fill="{c_dtemp}">&#9632; Solver RSS</tspan>  '
        f'<tspan fill="{c_swap}">&#9632; Swap</tspan></text>'
    )

    # Track 2 curves: GPU, CPU pkg, DDR5, NVMe temps
    t2 = tracks[1]
    for key, col, sw in [
        ("gpu_temp_c", c_gtemp, 2.1),
        ("cpu_pkg_temp_c", c_ctemp, 1.9),
        ("ddr5_temp_c", c_dtemp, 1.6),
        ("nvme_temp_c", c_ntemp, 1.6),
    ]:
        pts = polyline(key, t2["y0"], t2["h"], t2["ymin"], t2["ymax"])
        if pts:
            parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="{sw}" points="{pts}"/>')
    parts.append(
        f'<text x="{pad_l + pw}" y="{t2["y0"] - 7}" text-anchor="end" font-family="ui-monospace,monospace" font-size="10.5">'
        f'<tspan fill="{c_gtemp}">&#9632; GPU Die</tspan>  '
        f'<tspan fill="{c_ctemp}">&#9632; CPU Pkg</tspan>  '
        f'<tspan fill="{c_dtemp}">&#9632; DDR5 DIMM</tspan>  '
        f'<tspan fill="{c_ntemp}">&#9632; NVMe</tspan></text>'
    )

    # Track 3 curves: GPU util & CPU util
    t3 = tracks[2]
    for key, col, sw in [("gpu_util_pct", c_vram, 2.0), ("cpu_util_pct", c_ram, 1.7), ("gpu_mem_ctrl_pct", c_ctemp, 1.3)]:
        pts = polyline(key, t3["y0"], t3["h"], t3["ymin"], t3["ymax"])
        if pts:
            parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="{sw}" points="{pts}"/>')
    parts.append(
        f'<text x="{pad_l + pw}" y="{t3["y0"] - 7}" text-anchor="end" font-family="ui-monospace,monospace" font-size="10.5">'
        f'<tspan fill="{c_vram}">&#9632; GPU SM%</tspan>  '
        f'<tspan fill="{c_ram}">&#9632; CPU%</tspan>  '
        f'<tspan fill="{c_ctemp}">&#9632; GPU MemCtrl%</tspan></text>'
    )

    # Track 4 curve: GPU power draw (W) + dashed idle baseline + optional CPU RAPL (W)
    t4 = tracks[3]
    dcp = summary.get("dedicated_compute_power") or {}
    idle_gw = dcp.get("idle_gpu_power_w")
    if idle_gw is not None and idle_gw <= t4["ymax"]:
        iy = t4["y0"] + t4["h"] - (idle_gw / t4["ymax"]) * t4["h"]
        parts.append(f'<line x1="{pad_l}" y1="{iy:.1f}" x2="{pad_l + pw}" y2="{iy:.1f}" stroke="{muted}" stroke-dasharray="4 4" opacity="0.7"/>')
        parts.append(f'<text x="{pad_l + pw - 6}" y="{iy - 4:.1f}" text-anchor="end" fill="{muted}" font-family="ui-monospace,monospace" font-size="9.5">Idle baseline {idle_gw:.1f} W</text>')
    pts = polyline("gpu_power_w", t4["y0"], t4["h"], t4["ymin"], t4["ymax"])
    if pts:
        parts.append(f'<polyline fill="none" stroke="{c_pwr}" stroke-width="2.1" points="{pts}"/>')
    cpu_pts = polyline("cpu_rapl_power_w", t4["y0"], t4["h"], t4["ymin"], t4["ymax"])
    if cpu_pts:
        parts.append(f'<polyline fill="none" stroke="{c_ram}" stroke-width="1.8" points="{cpu_pts}"/>')
    ded_kj = dcp.get("dedicated_gpu_energy_kj")
    ded_lbl = f' (Dedicated ΔE: {ded_kj:.3f} kJ)' if ded_kj is not None else ''
    parts.append(
        f'<text x="{pad_l + pw}" y="{t4["y0"] - 7}" text-anchor="end" font-family="ui-monospace,monospace" font-size="10.5">'
        f'<tspan fill="{c_pwr}">&#9632; GPU Power (W){_esc(ded_lbl)}</tspan>'
        + (f'  <tspan fill="{c_ram}">&#9632; CPU RAPL (W)</tspan>' if cpu_pts else '')
        + '</text>'
    )

    # Shared X axis ticks under Track 4
    n_xticks = 6
    for i in range(n_xticks + 1):
        t_val = t_min + (t_max - t_min) * (i / n_xticks)
        tx = x_of(t_val)
        parts.append(
            f'<text x="{tx:.1f}" y="{t4["y0"] + t4["h"] + 18}" text-anchor="middle" fill="{muted}" font-family="ui-monospace,monospace" font-size="10.5">'
            f'{t_val:.1f}s</text>'
        )

    # Hardware & OS provenance footer
    os_info = spec.get("os") or {}
    pkgs = spec.get("drivers_and_packages") or {}
    omarchy_lbl = (
        f'Omarchy {os_info.get("omarchy_pkg") or os_info.get("build_id")}'
        if (os_info.get("omarchy_pkg") or os_info.get("build_id"))
        else (os_info.get("distro") or "Linux")
    )
    cuda_lbl = pkgs.get("cuda") or "n/a"
    foot = (
        f'{omarchy_lbl} ({os_info.get("release", "?")}) | '
        f'RAM {(mem_spec.get("ram_total_mib") or 0)/1024.0:.1f} GiB + Swap {(mem_spec.get("swap_total_mib") or 0)/1024.0:.1f} GiB | '
        f'NVIDIA {gpu.get("driver_version", "n/a")} / CUDA {cuda_lbl} | PCIe Gen{gpu.get("pcie_gen_max", "?")}x{gpu.get("pcie_width_max", "?")} | '
        f'Samples: {summary.get("n_samples", 0)} (raw)'
    )
    parts.append(
        f'<text x="{pad_l}" y="{H - 22}" fill="{muted}" font-family="ui-monospace,monospace" font-size="10.5">{_esc(foot)}</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def _cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Capture hardware specs & raw 4 Hz telemetry around any command.")
    parser.add_argument("--out", required=True, help="Output directory for hardware_spec.json, telemetry_raw.csv, and SVGs.")
    parser.add_argument("--name", default="benchmark", help="Run name displayed in summary and SVG headers.")
    parser.add_argument("--interval", type=float, default=0.25, help="Sampling interval in seconds (default 0.25s = 4 Hz).")
    parser.add_argument("--baseline-s", type=float, default=0.0, help="Seconds of quiet idle_baseline before command launch.")
    parser.add_argument("--cooldown-s", type=float, default=0.0, help="Seconds of post-run thermal cooldown after command exit.")
    parser.add_argument("--spec-only", action="store_true", help="Only write hardware_spec.json and exit (zero compute).")
    parser.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to execute (prefix with `--`).")
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.spec_only:
        spec = collect_hardware_spec(extra={"run_name": args.name})
        (out_dir / "hardware_spec.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(spec, indent=2))
        return 0

    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        parser.error("Provide a command after `--`, or pass `--spec-only`.")

    rec = TelemetryRecorder(
        out_dir=out_dir,
        run_name=args.name,
        interval_s=args.interval,
        target_pid=None,
        extra_spec={"command": shlex.join(cmd)},
    )
    rec.start()
    if args.baseline_s > 0:
        rec.mark("idle_baseline")
        time.sleep(args.baseline_s)

    proc = subprocess.Popen(cmd)
    rec.target_pid = proc.pid
    rec.mark("exec")
    rc = proc.wait()

    if args.cooldown_s > 0:
        rec.mark("cooldown")
        time.sleep(args.cooldown_s)

    summary = rec.stop()
    print(json.dumps({"exit_code": rc, "summary": summary}, indent=2))
    return rc


if __name__ == "__main__":
    raise SystemExit(_cli())
