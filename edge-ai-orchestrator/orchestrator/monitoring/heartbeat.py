"""
Heartbeat & Telemetry Monitor.
Tracks connected edge devices, detects heartbeat timeouts, maintains trend buffers,
and supports dynamic fault injection.
"""

import threading
import time
from typing import Dict, List, Optional, Callable, Any
from orchestrator.task_manager.models import EdgeNodeTelemetry

class NodeMonitor:
    def __init__(self, heartbeat_timeout_seconds: float = 6.0):
        self._lock = threading.Lock()
        self.heartbeat_timeout_seconds = heartbeat_timeout_seconds
        
        # Telemetries keyed by node_id
        self.nodes_telemetry: Dict[str, EdgeNodeTelemetry] = {}
        # Trend history buffer (last 10 readings per node)
        self._history: Dict[str, List[EdgeNodeTelemetry]] = {}
        # Fault injection state
        self._injected_faults: Dict[str, Dict[str, Any]] = {}
        self.timeout_detected_at: Dict[str, float] = {}
        # Cloud worker telemetry
        self.cloud_worker: EdgeNodeTelemetry = EdgeNodeTelemetry(
            node_id="cloud-worker-1",
            cpu_percent=15.0,
            ram_used_mb=2048.0,
            ram_total_mb=32768.0,
            ram_percent=6.25,
            gpu_available=True,
            gpu_percent=8.0,
            temperature_c=32.0,
            is_temperature_simulated=True,
            battery_percent=100.0,
            is_battery_simulated=False,
            network_latency_ms=110.0,
            queue_length=0,
            active_tasks=0,
            is_available=True
        )

    def register_node(self, telemetry: EdgeNodeTelemetry):
        with self._lock:
            nid = telemetry.node_id
            self.timeout_detected_at.pop(nid, None)
            telemetry.last_heartbeat = time.time()
            if nid in self._injected_faults:
                fault = self._injected_faults[nid]
                if fault.get("cpu_override") is not None:
                    telemetry.cpu_percent = fault["cpu_override"]
                if fault.get("ram_override") is not None:
                    telemetry.ram_percent = fault["ram_override"]
                    telemetry.ram_used_mb = (telemetry.ram_total_mb * telemetry.ram_percent) / 100.0
                if fault.get("latency_override") is not None:
                    telemetry.network_latency_ms = fault["latency_override"]
                if fault.get("offline", False):
                    telemetry.is_available = False
                telemetry.injected_fault = fault.get("type")
            self.nodes_telemetry[nid] = telemetry
            if nid not in self._history:
                self._history[nid] = [telemetry]

    def record_heartbeat(self, telemetry: EdgeNodeTelemetry):
        with self._lock:
            nid = telemetry.node_id
            self.timeout_detected_at.pop(nid, None)
            telemetry.last_heartbeat = time.time()
            
            # Apply any active injected fault
            if nid in self._injected_faults:
                fault = self._injected_faults[nid]
                if fault.get("cpu_override") is not None:
                    telemetry.cpu_percent = fault["cpu_override"]
                if fault.get("ram_override") is not None:
                    telemetry.ram_percent = fault["ram_override"]
                    telemetry.ram_used_mb = (telemetry.ram_total_mb * telemetry.ram_percent) / 100.0
                if fault.get("latency_override") is not None:
                    telemetry.network_latency_ms = fault["latency_override"]
                if fault.get("offline", False):
                    telemetry.is_available = False
                telemetry.injected_fault = fault.get("type")

            # Calculate trends if history exists
            hist = self._history.setdefault(nid, [])
            if hist:
                last = hist[-1]
                telemetry.cpu_trend = round(telemetry.cpu_percent - last.cpu_percent, 2)
                telemetry.ram_trend = round(telemetry.ram_percent - last.ram_percent, 2)
            
            hist.append(telemetry)
            if len(hist) > 10:
                hist.pop(0)

            self.nodes_telemetry[nid] = telemetry

    def check_heartbeat_timeouts(self) -> List[str]:
        """
        Detects any node that has not sent a heartbeat within the threshold.
        Returns list of newly timed-out node IDs.
        """
        now = time.time()
        timed_out = []
        with self._lock:
            for nid, telem in self.nodes_telemetry.items():
                # Telemetry collection and heartbeat delivery may require two
                # network round trips. Account for measured path delay before
                # declaring a slow, connected agent failed.
                network_grace = 3.0 * max(0.0, telem.network_latency_ms) / 1000.0 + 0.5
                timeout = max(self.heartbeat_timeout_seconds, network_grace)
                if telem.is_available and (now - telem.last_heartbeat) > timeout:
                    telem.is_available = False
                    telem.consecutive_failures += 1
                    self.timeout_detected_at[nid] = now
                    timed_out.append(nid)
        return timed_out

    def inject_fault(self, node_id: str, fault_type: str, params: Optional[Dict[str, Any]] = None):
        """
        Configures an artificial fault injection on a node.
        Supported fault_type: 'cpu_overload', 'ram_overload', 'network_failure', 'stop_node', 'thermal_throttle', 'clear'.
        """
        with self._lock:
            if fault_type == "clear":
                self._injected_faults.pop(node_id, None)
                if node_id in self.nodes_telemetry:
                    self.nodes_telemetry[node_id].injected_fault = None
                    self.nodes_telemetry[node_id].is_available = True
                return

            params = params or {}
            fault_cfg: Dict[str, Any] = {"type": fault_type}

            if fault_type == "cpu_overload":
                fault_cfg["cpu_override"] = params.get("cpu_percent", 94.0)
            elif fault_type == "ram_overload":
                fault_cfg["ram_override"] = params.get("ram_percent", 92.0)
            elif fault_type == "network_failure":
                fault_cfg["latency_override"] = params.get("latency_ms", 450.0)
            elif fault_type == "stop_node":
                fault_cfg["offline"] = True
            elif fault_type == "thermal_throttle":
                if node_id in self.nodes_telemetry:
                    self.nodes_telemetry[node_id].temperature_c = params.get("temperature_c", 84.0)

            self._injected_faults[node_id] = fault_cfg
            
            # Immediately mutate current telemetry view
            if node_id in self.nodes_telemetry:
                telem = self.nodes_telemetry[node_id]
                if fault_cfg.get("cpu_override") is not None:
                    telem.cpu_percent = fault_cfg["cpu_override"]
                    telem.cpu_trend = 15.0
                if fault_cfg.get("ram_override") is not None:
                    telem.ram_percent = fault_cfg["ram_override"]
                    telem.ram_used_mb = (telem.ram_total_mb * telem.ram_percent) / 100.0
                    telem.ram_trend = 12.0
                if fault_cfg.get("latency_override") is not None:
                    telem.network_latency_ms = fault_cfg["latency_override"]
                if fault_cfg.get("offline", False):
                    telem.is_available = False
                telem.injected_fault = fault_type

    def restart_node(self, node_id: str):
        with self._lock:
            self._injected_faults.pop(node_id, None)
            if node_id in self.nodes_telemetry:
                telem = self.nodes_telemetry[node_id]
                telem.is_available = True
                telem.injected_fault = None
                telem.consecutive_failures = 0
                telem.last_heartbeat = time.time()
                # reset baseline simulated values
                telem.cpu_percent = 25.0
                telem.ram_percent = 35.0
                telem.ram_used_mb = (telem.ram_total_mb * 0.35)
                telem.cpu_trend = 0.0
                telem.ram_trend = 0.0
                telem.network_latency_ms = 25.0

    def get_all_telemetries(self) -> Dict[str, EdgeNodeTelemetry]:
        with self._lock:
            return {k: v for k, v in self.nodes_telemetry.items()}

    def reset_runtime_state(self):
        with self._lock:
            self._injected_faults.clear()
            self.timeout_detected_at.clear()
            self._history.clear()
            now = time.time()
            for nid, telem in self.nodes_telemetry.items():
                telem.injected_fault = None
                telem.consecutive_failures = 0
                telem.queue_length = 0
                telem.active_tasks = 0
                telem.cpu_trend = 0.0
                telem.ram_trend = 0.0
                telem.is_available = True
                telem.last_heartbeat = now
                self._history[nid] = [telem]
