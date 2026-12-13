"""
SQLite Persistence Layer for Edge AI Orchestrator.
Persists tasks, scheduling/recovery decisions, and node telemetry snapshots
using Python's built-in sqlite3 module.
"""

import sqlite3
import json
import os
import threading
from typing import List, Dict, Any, Optional
from orchestrator.task_manager.models import (
    InferenceTask,
    OrchestratorDecision,
    EdgeNodeTelemetry
)

class OrchestratorDatabase:
    def __init__(self, db_path: Optional[str] = None):
        self._lock = threading.Lock()
        if db_path is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            db_path = os.path.join(base_dir, "orchestrator_state.db")
        self.db_path = db_path
        self._init_schema()

    def _get_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0, check_same_thread=False)
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self):
        with self._lock:
            conn = self._get_conn()
            try:
                cur = conn.cursor()
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS tasks (
                        task_id TEXT PRIMARY KEY,
                        status TEXT,
                        model_id TEXT,
                        assigned_node_id TEXT,
                        deadline_ms REAL,
                        min_accuracy_pct REAL,
                        execution_time_ms REAL,
                        measured_accuracy_pct REAL,
                        retry_count INTEGER,
                        migration_count INTEGER,
                        replicated INTEGER,
                        is_cloud_fallback INTEGER,
                        sla_violated INTEGER,
                        created_at REAL,
                        completed_at REAL,
                        payload_json TEXT
                    )
                """)
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS decisions (
                        decision_id TEXT PRIMARY KEY,
                        task_id TEXT,
                        timestamp REAL,
                        action TEXT,
                        source_node_id TEXT,
                        target_node_id TEXT,
                        selected_model_id TEXT,
                        risk_score_at_decision REAL,
                        rationale TEXT
                    )
                """)
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS node_telemetry (
                        node_id TEXT PRIMARY KEY,
                        timestamp REAL,
                        cpu_percent REAL,
                        ram_percent REAL,
                        temperature_c REAL,
                        battery_percent REAL,
                        network_latency_ms REAL,
                        queue_length INTEGER,
                        is_available INTEGER,
                        payload_json TEXT
                    )
                """)
                conn.commit()
            finally:
                conn.close()

    def save_task(self, task: InferenceTask):
        with self._lock:
            conn = self._get_conn()
            try:
                task_payload = task.to_dict()
                input_meta = task_payload.get("input_data_meta")
                if isinstance(input_meta, dict) and "image_base64" in input_meta:
                    input_meta = dict(input_meta)
                    input_meta.pop("image_base64", None)
                    task_payload["input_data_meta"] = input_meta
                conn.execute("""
                    INSERT OR REPLACE INTO tasks (
                        task_id, status, model_id, assigned_node_id,
                        deadline_ms, min_accuracy_pct, execution_time_ms,
                        measured_accuracy_pct, retry_count, migration_count,
                        replicated, is_cloud_fallback, sla_violated,
                        created_at, completed_at, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    task.task_id,
                    task.status.value,
                    task.model_id,
                    task.assigned_node_id,
                    task.deadline_ms,
                    task.min_accuracy_pct,
                    task.execution_time_ms,
                    task.measured_accuracy_pct,
                    task.retry_count,
                    task.migration_count,
                    1 if task.replicated else 0,
                    1 if task.is_cloud_fallback else 0,
                    1 if task.sla_violated else 0,
                    task.created_at,
                    task.completed_at,
                    json.dumps(task_payload)
                ))
                conn.commit()
            finally:
                conn.close()

    def save_decision(self, decision: OrchestratorDecision):
        with self._lock:
            conn = self._get_conn()
            try:
                conn.execute("""
                    INSERT OR REPLACE INTO decisions (
                        decision_id, task_id, timestamp, action,
                        source_node_id, target_node_id, selected_model_id,
                        risk_score_at_decision, rationale
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    decision.decision_id,
                    decision.task_id,
                    decision.timestamp,
                    decision.action.value,
                    decision.source_node_id,
                    decision.target_node_id,
                    decision.selected_model_id,
                    decision.risk_score_at_decision,
                    decision.rationale
                ))
                conn.commit()
            finally:
                conn.close()

    def save_telemetry(self, telemetry: EdgeNodeTelemetry):
        with self._lock:
            conn = self._get_conn()
            try:
                conn.execute("""
                    INSERT OR REPLACE INTO node_telemetry (
                        node_id, timestamp, cpu_percent, ram_percent,
                        temperature_c, battery_percent, network_latency_ms,
                        queue_length, is_available, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    telemetry.node_id,
                    telemetry.timestamp,
                    telemetry.cpu_percent,
                    telemetry.ram_percent,
                    telemetry.temperature_c,
                    telemetry.battery_percent,
                    telemetry.network_latency_ms,
                    telemetry.queue_length,
                    1 if telemetry.is_available else 0,
                    json.dumps(telemetry.to_dict())
                ))
                conn.commit()
            finally:
                conn.close()

    def count_persisted_records(self) -> Dict[str, int]:
        with self._lock:
            conn = self._get_conn()
            try:
                t_cnt = conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]
                d_cnt = conn.execute("SELECT COUNT(*) FROM decisions").fetchone()[0]
                n_cnt = conn.execute("SELECT COUNT(*) FROM node_telemetry").fetchone()[0]
                return {"tasks": t_cnt, "decisions": d_cnt, "nodes": n_cnt}
            finally:
                conn.close()

    def clear_all(self):
        with self._lock:
            conn = self._get_conn()
            try:
                conn.execute("DELETE FROM tasks")
                conn.execute("DELETE FROM decisions")
                conn.execute("DELETE FROM node_telemetry")
                conn.commit()
            finally:
                conn.close()
