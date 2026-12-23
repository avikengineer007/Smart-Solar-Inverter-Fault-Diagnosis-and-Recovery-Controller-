# Smart Solar Inverter Fault Diagnosis & Recovery Controller

**Role:** 12–24 V DC bench-scale prototype for electrical anomaly detection, ML fault classification, break-before-make isolation switching, and bounded auto-recovery.

## Safety Boundary & Disclaimers
- **Bench Prototype Only:** Designed for 12–24 V DC current-limited lab supplies emulating PV input, DC link, and low-voltage AC output.
- **No Grid / No HV:** Never connect to mains/grid or high-voltage PV strings. Do not bypass or modify protection in any commercial inverter.
- **No Certification Claimed:** This is an engineering/research prototype; no UL 1741, IEEE 1547, IEC 62109, or BIS/CE compliance is claimed.
- **Hardware Verification Required:** Actual ADC noise floor, shunt bandwidth, gate-driver dead-time, MOSFET thermal rise, and hardware comparator trip latency must be verified on physical hardware.

## Project Structure
- `src/inverter_sim/` — Time-domain fault-injection simulator (`[SIMULATED]`, 12 fault classes + `NORMAL`).
- `src/detection/` — Synchronized Butterworth filtering, 16-feature extraction, and Layer-1 deterministic thresholds.
- `src/ml/` — Run-based train/test split (zero sample leakage), Decision Tree, Random Forest, Tiny 1D CNN, and `UNKNOWN_FAULT` rejection.
- `src/controller/` — 6-state machine (`NORMAL`, `SUSPECT`, `ISOLATED`, `RECOVERY_TEST`, `DEGRADED`, `LOCKOUT`) with break-before-make switching and max-3-retry policy.
- `firmware/esp32_inverter_controller/main.cpp` — ESP32-S3 firmware with fail-safe boot-to-isolated and hardware OC interrupt.
- `dashboard/app.py` — Live local web dashboard (`http://127.0.0.1:8050`).
- `docs/CIRCUIT_AND_BOM.md` — Block/circuit diagram and BOM in INR (₹2,395 est.).

## Quick Start
```powershell
python -m pytest -v
python -m dashboard.app
```
