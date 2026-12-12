# Measurement Limitations

- Container CPU and memory prefer cgroup v1/v2 readings. psutil is a host fallback and must not be interpreted as container-only usage.
- GPU utilization is reported only when `nvidia-smi` succeeds.
- Temperature is actual when a thermal sensor is readable; otherwise it is clearly simulated.
- Battery is simulated unless a physical battery API is integrated.
- Network latency is measured through an HTTP request to the orchestrator. Application-injected delay is separate.
- Docker containers on one host are not claims of physical heterogeneous edge hardware.
- Energy is not represented as measured physical energy. Physical measurements require external instrumentation.
- Reassignment re-executes the original input; it is not live container state migration.
