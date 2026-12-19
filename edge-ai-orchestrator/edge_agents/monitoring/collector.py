"""
Resource Collector for Edge Agents.
Uses psutil to collect actual system CPU and memory usage when available.
Implements clearly-labeled configurable simulations for:
- Device resource limits (low/medium/high tiers)
- Battery levels (clearly labeled simulated)
- Thermal conditions (clearly labeled simulated)
- Network degradation
- Artificial workload
- Device failure
"""

import os
import time
import subprocess
import glob
from typing import Dict, Any, Optional
import requests
from orchestrator.task_manager.models import EdgeNodeTelemetry

# Attempt psutil import
try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

class ResourceCollector:
    def __init__(
        self,
        node_id: str,
        tier: str = "medium",
        ram_total_mb: float = 4096.0,
        battery_powered: bool = False,
        initial_battery_pct: float = 100.0,
        base_temp_c: float = 45.0,
        base_latency_ms: float = 25.0
    ):
        self.node_id = node_id
        self.tier = tier
        # Prefer the actual cgroup limit. Environment tier labels are not telemetry.
        self.ram_total_mb = self._read_cgroup_memory_limit() or ram_total_mb
        self.battery_powered = battery_powered
        self.battery_pct = initial_battery_pct
        self.temperature_c = base_temp_c
        self.base_latency_ms = base_latency_ms
        
        # Artificial load and fault flags
        self.artificial_cpu_load: float = 0.0
        self.artificial_ram_load_mb: float = 0.0
        self.network_delay_jitter_ms: float = 0.0
        self.is_offline: bool = False
        
        # Last sample for trend
        self._last_cpu: float = 20.0
        self._last_ram: float = 30.0
        self._http_session = requests.Session()
        self._last_gpu_poll_at: float = 0.0
        self._cached_gpu = (False, 0.0)
        # Seed initial delta baselines so the first collect() uses cgroup CPU
        self._read_cgroup_usage()
        if HAS_PSUTIL:
            try:
                psutil.cpu_percent(interval=None)
            except Exception:
                pass

    def collect(self, current_queue_len: int = 0, active_tasks: int = 0) -> EdgeNodeTelemetry:
        """
        Samples container cgroups where available. Host-wide fallback is labelled and
        never represented as container memory.
        """
        real_cpu = 0.0
        real_ram_pct = 0.0
        measurement_source = "none"
        ram_used_mb = 0.0

        cgroup_cpu, cgroup_ram = self._read_cgroup_usage()
        if cgroup_cpu is not None or cgroup_ram is not None:
            if cgroup_cpu is not None:
                real_cpu = cgroup_cpu
            elif HAS_PSUTIL:
                real_cpu = psutil.cpu_percent(interval=None)
            if cgroup_ram is not None:
                ram_used_mb = cgroup_ram
                real_ram_pct = min(100.0, ram_used_mb / max(1.0, self.ram_total_mb) * 100.0)
            measurement_source = "container_cgroup" if cgroup_cpu is not None else "container_cgroup_memory_host_cpu"
        elif HAS_PSUTIL:
            try:
                real_cpu = psutil.cpu_percent(interval=None)
                # No cgroup memory data means per-container memory is unknown.
                real_ram_pct = 0.0
                ram_used_mb = 0.0
                measurement_source = "psutil_host_cpu_container_memory_unavailable"
            except Exception:
                real_cpu = 0.0
                real_ram_pct = 0.0
                ram_used_mb = 0.0
                measurement_source = "unavailable"

        computed_cpu = min(100.0, real_cpu + self.artificial_cpu_load)
        computed_ram_used = min(
            self.ram_total_mb,
            ram_used_mb + self.artificial_ram_load_mb
        )
        computed_ram_pct = min(
            100.0,
            computed_ram_used / max(1.0, self.ram_total_mb) * 100.0
        )

        temperature, temperature_simulated = self._read_temperature()
        if temperature is None:
            temperature = self.temperature_c
            temperature_simulated = True
        self.temperature_c = temperature

        battery_pct = self.battery_pct if self.battery_powered else 100.0
        battery_simulated = self.battery_powered

        gpu_available, gpu_percent = self._read_gpu()
        measured_latency = self._measure_network_latency()
        latency_source = "http_health_round_trip"
        if measured_latency is None:
            # Keep the risk engine's numeric input usable, but label this configured
            # placeholder so dashboards/experiments cannot call it a measurement.
            measured_latency = self.base_latency_ms
            latency_source = "configured_fallback_not_measured"
        latency = max(0.0, measured_latency + self.network_delay_jitter_ms)
        if self.network_delay_jitter_ms:
            latency_source += "+application_injected_delay"

        cpu_trend = round(computed_cpu - self._last_cpu, 2)
        ram_trend = round(computed_ram_pct - self._last_ram, 2)
        self._last_cpu = computed_cpu
        self._last_ram = computed_ram_pct

        return EdgeNodeTelemetry(
            node_id=self.node_id,
            name=os.getenv("NODE_NAME", self.node_id),
            tier=self.tier,
            timestamp=time.time(),
            cpu_percent=round(computed_cpu, 1),
            cpu_trend=cpu_trend,
            ram_used_mb=round(computed_ram_used, 1),
            ram_total_mb=self.ram_total_mb,
            ram_percent=computed_ram_pct,
            ram_trend=ram_trend,
            gpu_available=gpu_available,
            gpu_percent=round(gpu_percent, 1),
            temperature_c=self.temperature_c,
            is_temperature_simulated=temperature_simulated,
            battery_percent=battery_pct,
            is_battery_simulated=battery_simulated,
            network_latency_ms=latency,
            network_measurement_source=latency_source,
            queue_length=current_queue_len,
            active_tasks=active_tasks,
            is_available=not self.is_offline,
            telemetry_source=measurement_source,
            disk_io_bytes=self._read_cgroup_disk_io(),
        )

    @staticmethod
    def _read_cgroup_disk_io() -> Optional[int]:
        try:
            with open("/sys/fs/cgroup/io.stat", encoding="utf-8") as handle:
                values = [int(value) for line in handle for key, _, value in
                          (part.partition("=") for part in line.split()[1:])
                          if key in {"rbytes", "wbytes"}]
        except (OSError, ValueError):
            return None
        return sum(values) if values else None

    def _read_cgroup_usage(self):
        try:
            cpu_usage = None
            cpu_max = None
            memory_usage = None

            v2 = "/sys/fs/cgroup"
            cpu_stat = os.path.join(v2, "cpu.stat")
            cpu_max_path = os.path.join(v2, "cpu.max")
            memory_current = os.path.join(v2, "memory.current")
            if os.path.exists(cpu_stat) and os.path.exists(cpu_max_path):
                with open(cpu_stat, "r", encoding="utf-8") as f:
                    stats = dict(line.split()[:2] for line in f if len(line.split()) >= 2)
                usage_usec = int(stats.get("usage_usec", "0"))
                with open(cpu_max_path, "r", encoding="utf-8") as f:
                    cpu_max_parts = f.read().strip().split()
                quota = None if cpu_max_parts[0] == "max" else float(cpu_max_parts[0]) / float(cpu_max_parts[1])
                if hasattr(self, "_last_cgroup_cpu_usage") and hasattr(self, "_last_cgroup_cpu_time"):
                    usage_delta = usage_usec - self._last_cgroup_cpu_usage
                    wall_delta = time.perf_counter() - self._last_cgroup_cpu_time
                    capacity = quota if quota is not None else (psutil.cpu_count() if HAS_PSUTIL else 1.0)
                    cpu_usage = min(100.0, usage_delta / max(1.0, wall_delta * 1000000.0) / max(0.1, capacity or 1.0) * 100.0)
                self._last_cgroup_cpu_usage = usage_usec
                self._last_cgroup_cpu_time = time.perf_counter()
            if os.path.exists(memory_current):
                with open(memory_current, "r", encoding="utf-8") as f:
                    memory_usage = int(f.read().strip()) / (1024 * 1024)

            if cpu_usage is not None or memory_usage is not None:
                return (round(cpu_usage, 1) if cpu_usage is not None else None,
                        round(memory_usage, 1) if memory_usage is not None else None)
        except Exception:
            pass

        try:
            usage_file = "/sys/fs/cgroup/cpuacct/cpuacct.usage"
            memory_file = "/sys/fs/cgroup/memory/memory.usage_in_bytes"
            if os.path.exists(usage_file) and os.path.exists(memory_file):
                with open(usage_file, "r", encoding="utf-8") as f:
                    usage_ns = int(f.read().strip())
                with open(memory_file, "r", encoding="utf-8") as f:
                    memory_usage = int(f.read().strip()) / (1024 * 1024)
                cpu_usage = 0.0
                if hasattr(self, "_last_cgroup_cpu_usage") and hasattr(self, "_last_cgroup_cpu_time"):
                    usage_delta = usage_ns - self._last_cgroup_cpu_usage
                    wall_delta = time.perf_counter() - self._last_cgroup_cpu_time
                    cpu_usage = min(100.0, usage_delta / max(1.0, wall_delta * 1000000000.0) * 100.0)
                self._last_cgroup_cpu_usage = usage_ns
                self._last_cgroup_cpu_time = time.perf_counter()
                return round(cpu_usage, 1), round(memory_usage, 1)
        except Exception:
            pass
        return None, None

    @staticmethod
    def _read_cgroup_memory_limit():
        for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    raw = handle.read().strip()
                if raw == "max":
                    continue
                value = int(raw)
                if value > 0 and value < (1 << 60):
                    return value / (1024 * 1024)
            except (OSError, ValueError):
                continue
        return None

    def _read_temperature(self):
        for pattern in ("//sys/class/thermal/thermal_zone*/temp", "/sys/class/hwmon/hwmon*/temp*_input"):
            for path in glob.glob(pattern.replace("//", "/")):
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        value = float(f.read().strip())
                    if value > 1000:
                        value /= 1000.0
                    return round(value, 1), False
                except Exception:
                    continue
        return None, True

    def _read_gpu(self):
        if os.getenv("HAS_GPU", "false").lower() != "true" and not os.path.exists("/dev/nvidia0"):
            return False, 0.0
        now = time.monotonic()
        if now - self._last_gpu_poll_at < 1.0:
            return self._cached_gpu
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=2.0
            )
            if result.returncode == 0:
                values = [float(v.strip()) for v in result.stdout.splitlines() if v.strip()]
                if values:
                    self._cached_gpu = (True, sum(values) / len(values))
                    self._last_gpu_poll_at = now
                    return self._cached_gpu
        except Exception:
            pass
        self._cached_gpu = (False, 0.0)
        self._last_gpu_poll_at = now
        return self._cached_gpu

    def _measure_network_latency(self):
        orchestrator_url = os.getenv("ORCHESTRATOR_URL")
        if not orchestrator_url:
            return self.base_latency_ms
        try:
            start = time.perf_counter()
            resp = self._http_session.get(
                orchestrator_url.rstrip("/") + "/health",
                timeout=2.0,
            )
            resp.raise_for_status()
            return (time.perf_counter() - start) * 1000.0
        except Exception:
            return None

    def set_artificial_load(self, cpu_load: float = 0.0, ram_load_mb: float = 0.0):
        self.artificial_cpu_load = cpu_load
        self.artificial_ram_load_mb = ram_load_mb

    def set_network_delay(self, delay_ms: float = 0.0):
        self.network_delay_jitter_ms = delay_ms

    def set_offline(self, offline: bool):
        self.is_offline = offline
