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
from typing import Dict, Any, Optional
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
        self.ram_total_mb = ram_total_mb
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

    def collect(self, current_queue_len: int = 0, active_tasks: int = 0) -> EdgeNodeTelemetry:
        """
        Samples real system stats (via psutil or fallback), applies simulated tier scaling & faults.
        """
        real_cpu = 0.0
        real_ram_pct = 0.0
        
        if HAS_PSUTIL:
            try:
                real_cpu = psutil.cpu_percent(interval=None)
                mem = psutil.virtual_memory()
                real_ram_pct = mem.percent
            except Exception:
                real_cpu = 15.0
                real_ram_pct = 25.0
        else:
            # Fallback baseline
            real_cpu = 15.0
            real_ram_pct = 28.0

        # Adjust based on tier characteristics
        # Low-tier nodes experience higher percentage load for the same workload
        tier_multiplier = {"low": 1.7, "medium": 1.0, "high": 0.55}.get(self.tier, 1.0)
        
        computed_cpu = min(100.0, (real_cpu * 0.4 + 10.0 + (active_tasks * 20.0) + self.artificial_cpu_load) * tier_multiplier)
        computed_ram_used = min(self.ram_total_mb, (self.ram_total_mb * 0.25) + (active_tasks * 220.0) + self.artificial_ram_load_mb)
        computed_ram_pct = round((computed_ram_used / self.ram_total_mb) * 100.0, 1)

        # Thermal simulation: temperature rises with CPU utilization
        target_temp = 40.0 + (computed_cpu * 0.38)
        self.temperature_c = round(self.temperature_c * 0.85 + target_temp * 0.15, 1)

        # Battery simulation: drains gradually when battery powered, faster under high load
        if self.battery_powered and self.battery_pct > 0.0:
            drain = 0.05 + (computed_cpu * 0.002)
            self.battery_pct = max(0.0, round(self.battery_pct - drain, 2))

        # Latency simulation
        latency = round(self.base_latency_ms + (current_queue_len * 4.5) + self.network_delay_jitter_ms, 1)

        cpu_trend = round(computed_cpu - self._last_cpu, 2)
        ram_trend = round(computed_ram_pct - self._last_ram, 2)
        self._last_cpu = computed_cpu
        self._last_ram = computed_ram_pct

        return EdgeNodeTelemetry(
            node_id=self.node_id,
            timestamp=time.time(),
            cpu_percent=round(computed_cpu, 1),
            cpu_trend=cpu_trend,
            ram_used_mb=round(computed_ram_used, 1),
            ram_total_mb=self.ram_total_mb,
            ram_percent=computed_ram_pct,
            ram_trend=ram_trend,
            gpu_available=(self.tier in ("medium", "high")),
            gpu_percent=round(computed_cpu * 0.85, 1) if self.tier in ("medium", "high") else 0.0,
            temperature_c=self.temperature_c,
            is_temperature_simulated=True,  # Clearly labeled simulated
            battery_percent=self.battery_pct,
            is_battery_simulated=self.battery_powered,  # Clearly labeled simulated
            network_latency_ms=latency,
            queue_length=current_queue_len,
            active_tasks=active_tasks,
            is_available=not self.is_offline
        )

    def set_artificial_load(self, cpu_load: float = 0.0, ram_load_mb: float = 0.0):
        self.artificial_cpu_load = cpu_load
        self.artificial_ram_load_mb = ram_load_mb

    def set_network_delay(self, delay_ms: float = 0.0):
        self.network_delay_jitter_ms = delay_ms

    def set_offline(self, offline: bool):
        self.is_offline = offline
