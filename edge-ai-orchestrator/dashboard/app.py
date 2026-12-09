"""
Streamlit Dashboard for Edge AI Orchestrator.
Communicates with the central orchestrator service and displays all 15 required telemetry,
risk scores, task execution history, recovery decisions, performance metrics,
and all 8 interactive fault injection & resource tuning controls.
"""

import sys
import os
import time

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

try:
    import streamlit as st
    HAS_STREAMLIT = True
except ImportError:
    HAS_STREAMLIT = False

from orchestrator.api.app import orchestrator_service
from orchestrator.task_manager.models import (
    InferenceTask,
    TaskStatus,
    SchedulingAlgorithm,
    RecoveryAction
)

def run_dashboard():
    if not HAS_STREAMLIT:
        print("[Dashboard] Streamlit not installed. Install via pip install streamlit to run.")
        return

    st.set_page_config(
        page_title="Fault-Tolerant Edge-AI Orchestrator",
        page_icon="⚡",
        layout="wide"
    )

    st.title("⚡ Fault-Tolerant Risk-Aware Edge-AI Orchestrator")
    st.caption("Autonomous edge node risk forecasting, continuous inference monitoring & multi-action recovery")

    telemetries = orchestrator_service.node_monitor.get_all_telemetries()
    all_tasks = orchestrator_service.task_manager.list_tasks()
    decisions = orchestrator_service.task_manager.get_decision_history(limit=50)

    # 1-7. Top KPI summary metrics
    total_nodes = len(telemetries)
    healthy_nodes = sum(1 for t in telemetries.values() if t.is_available and t.cpu_percent < 80.0)
    overloaded_nodes = sum(1 for t in telemetries.values() if t.is_available and t.cpu_percent >= 80.0)
    failed_nodes = sum(1 for t in telemetries.values() if not t.is_available)

    active_tasks = sum(1 for t in all_tasks if t.status in (TaskStatus.SCHEDULED, TaskStatus.RUNNING, TaskStatus.MIGRATING, TaskStatus.PENDING))
    completed_tasks = sum(1 for t in all_tasks if t.status == TaskStatus.COMPLETED)
    failed_tasks = sum(1 for t in all_tasks if t.status in (TaskStatus.FAILED, TaskStatus.DROPPED))

    col1, col2, col3, col4, col5, col6, col7 = st.columns(7)
    col1.metric("1. Total Devices", total_nodes)
    col2.metric("2. Healthy", healthy_nodes)
    col3.metric("3. Overloaded", overloaded_nodes)
    col4.metric("4. Failed Nodes", failed_nodes)
    col5.metric("5. Active Tasks", active_tasks)
    col6.metric("6. Completed", completed_tasks)
    col7.metric("7. Failed Tasks", failed_tasks)

    st.divider()

    # 8-10. Edge Nodes Grid with Risk & Utilization
    st.subheader("🖥️ Connected Edge Nodes & Risk Telemetry")
    node_cols = st.columns(len(telemetries) if telemetries else 1)

    for idx, (nid, telem) in enumerate(telemetries.items()):
        with node_cols[idx]:
            tier = orchestrator_service.node_tiers.get(nid, "unknown")
            risk_assessment = orchestrator_service.risk_engine.evaluate_node(telem)
            
            status_badge = "🟢 ONLINE" if telem.is_available else "🔴 OFFLINE"
            st.markdown(f"### {nid}")
            st.caption(f"Tier: **{tier.upper()}** | Status: **{status_badge}**")
            
            st.metric("8. Risk Score", f"{risk_assessment.risk_score:.2f} ({risk_assessment.category.value})")
            st.progress(min(1.0, risk_assessment.risk_score))
            
            st.write(f"**9. CPU:** {telem.cpu_percent:.1f}% (trend: {telem.cpu_trend:+.1f}%)")
            st.progress(min(1.0, telem.cpu_percent / 100.0))
            
            st.write(f"**9. RAM:** {telem.ram_percent:.1f}% ({telem.ram_used_mb:.0f}/{telem.ram_total_mb:.0f} MB)")
            st.progress(min(1.0, telem.ram_percent / 100.0))

            st.write(f"**Temp:** {telem.temperature_c:.1f}°C {'(Simulated)' if telem.is_temperature_simulated else ''}")
            st.write(f"**Battery:** {telem.battery_percent:.1f}% {'(Simulated)' if telem.is_battery_simulated else ''}")
            st.write(f"**10. Latency:** {telem.network_latency_ms:.1f} ms | **Queue:** {telem.queue_length}")

            if telem.injected_fault:
                st.warning(f"Injected Fault: **{telem.injected_fault}**")

            with st.expander("Risk Contributing Factors"):
                for factor in risk_assessment.contributing_factors:
                    st.write(f"- {factor}")

    st.divider()

    # Interactive Controls: Task Submission, Simulated Resource Sliders & Fault Injection
    st.subheader("🛠️ Interactive Operations, Resource Tuning & Fault Injection")
    ctrl_col1, ctrl_col2 = st.columns(2)

    with ctrl_col1:
        st.markdown("#### 1. Submit AI Inference Task")
        with st.form("submit_task_form"):
            deadline = st.slider("SLA Deadline (ms)", min_value=50, max_value=600, value=200, step=25)
            min_acc = st.slider("Min Required Accuracy (%)", min_value=50, max_value=90, value=65, step=5)
            model_options = [m.id for m in orchestrator_service.model_registry.list_models()]
            selected_model = st.selectbox("11. Selected AI Model", model_options)
            sched_algo = st.selectbox(
                "Scheduling Algorithm",
                [
                    SchedulingAlgorithm.PROPOSED_RISK_AWARE.value,
                    SchedulingAlgorithm.ROUND_ROBIN.value,
                    SchedulingAlgorithm.LEAST_LOADED.value,
                    SchedulingAlgorithm.FIXED_THRESHOLD.value
                ]
            )
            submitted = st.form_submit_button("🚀 Dispatch Task")
            if submitted:
                new_task = InferenceTask(
                    deadline_ms=float(deadline),
                    min_accuracy_pct=float(min_acc),
                    model_id=selected_model
                )
                algo_enum = SchedulingAlgorithm(sched_algo)
                scheduled_task, dec = orchestrator_service.submit_and_schedule(new_task, algorithm=algo_enum)
                st.success(f"Task {scheduled_task.task_id} dispatched to **{dec.target_node_id}** via **{dec.action.value}** ({dec.selected_model_id})")
                st.info(f"Rationale: {dec.rationale}")

    with ctrl_col2:
        st.markdown("#### 2-8. Resource Tuning & Chaos Fault Injection")
        target_fault_node = st.selectbox("Target Node", list(telemetries.keys()))
        fcol1, fcol2, fcol3, fcol4 = st.columns(4)
        if fcol1.button("🔥 CPU Overload"):
            orchestrator_service.node_monitor.inject_fault(target_fault_node, "cpu_overload", {"cpu_percent": 96.0})
            st.rerun()
        if fcol2.button("💾 RAM Overload"):
            orchestrator_service.node_monitor.inject_fault(target_fault_node, "ram_overload", {"ram_percent": 94.0})
            st.rerun()
        if fcol3.button("🌐 Net Failure"):
            orchestrator_service.node_monitor.inject_fault(target_fault_node, "network_failure", {"latency_ms": 480.0})
            st.rerun()
        if fcol4.button("⚡ Fail Task"):
            orchestrator_service.trigger_task_failure(target_fault_node)
            st.rerun()

        fcol5, fcol6, fcol7 = st.columns(3)
        if fcol5.button("🛑 Stop Node"):
            orchestrator_service.node_monitor.inject_fault(target_fault_node, "stop_node")
            st.rerun()
        if fcol6.button("🔄 Restart Node"):
            orchestrator_service.node_monitor.restart_node(target_fault_node)
            st.rerun()
        if fcol7.button("🧹 Clear Faults"):
            orchestrator_service.node_monitor.inject_fault(target_fault_node, "clear")
            st.rerun()

        with st.expander("🎚️ Change Simulated Device Resource Levels"):
            t_node = telemetries[target_fault_node]
            new_cpu = st.slider("Simulated CPU %", 5.0, 100.0, float(t_node.cpu_percent))
            new_ram = st.slider("Simulated RAM %", 10.0, 99.0, float(t_node.ram_percent))
            new_temp = st.slider("Simulated Temp °C", 30.0, 95.0, float(t_node.temperature_c))
            new_lat = st.slider("Simulated Latency ms", 5.0, 500.0, float(t_node.network_latency_ms))
            if st.button("Apply Resource Levels"):
                orchestrator_service.update_node_resources(
                    target_fault_node,
                    cpu_percent=new_cpu,
                    ram_percent=new_ram,
                    temperature_c=new_temp,
                    network_latency_ms=new_lat
                )
                st.rerun()

    st.divider()

    # 12 & 14. Orchestrator Decisions & Recovery Events
    st.subheader("📋 12 & 14. Orchestrator Decisions & Autonomous Recovery Events")
    if decisions:
        dec_data = [{
            "Timestamp": time.strftime("%H:%M:%S", time.localtime(d.timestamp)),
            "Task ID": d.task_id,
            "Action": d.action.value,
            "Source Node": d.source_node_id or "-",
            "Target Node": d.target_node_id,
            "Selected Model": d.selected_model_id,
            "Risk Score": f"{d.risk_score_at_decision:.2f}",
            "Rationale": d.rationale
        } for d in reversed(decisions[-15:])]
        st.dataframe(dec_data, use_container_width=True)
    else:
        st.info("No recovery or scheduling decisions recorded yet.")

    # 13. Task Execution History
    st.subheader("📜 13. Task Execution History")
    if all_tasks:
        task_rows = [{
            "Task ID": t.task_id,
            "Status": t.status.value,
            "Assigned Node": t.assigned_node_id,
            "Model": t.model_id,
            "Latency (ms)": t.execution_time_ms,
            "Deadline (ms)": t.deadline_ms,
            "Accuracy (%)": t.measured_accuracy_pct or t.min_accuracy_pct,
            "Retries": t.retry_count,
            "Migrations": t.migration_count,
            "SLA Violated": t.sla_violated
        } for t in reversed(all_tasks[-20:])]
        st.dataframe(task_rows, use_container_width=True)

    # 15. Performance Evaluation Metrics
    st.subheader("📊 15. Comparative Performance Evaluation Metrics")
    if st.button("Run Comparative Benchmark Suite (4 Baselines)"):
        bench_res = orchestrator_service.run_benchmark(num_tasks=25, seed=42)
        st.dataframe(list(bench_res.values()), use_container_width=True)

if __name__ == "__main__":
    run_dashboard()
