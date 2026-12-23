# Circuit Diagram & Bill of Materials (12–24 V DC Bench Prototype)

> [!CAUTION]
> **SAFETY BOUNDARY:** 12–24 V DC current-limited bench supplies only. No grid connection, no high-voltage PV strings. Do not bypass or modify protection in any commercial inverter.

## 1. System Block & Switching Diagram

```mermaid
flowchart LR
    PV["12-24V Current-Limited PV Supply"] --> F1["Fuse F1 (5A)"]
    F1 --> S_PV["PV Isolation MOSFET"]
    S_PV --> DC["DC Link (24V, 1000uF)"]
    DC --> HB["H-Bridge (4x IRLZ44N + IR2104 Gate Drivers)"]
    HB --> SW_P["Primary Output Relay/MOSFET"]
    HB --> SW_B["Redundant Backup Path"]
    SW_P --> LOAD["Low-Voltage AC Load (12Vrms, 6 Ohm)"]
    SW_B --> LOAD
    DC --> COMP["HW Overcurrent Comparator + Latch"]
    COMP -->|"Immediate Disable (uS)"| HB
    COMP -->|"Immediate Open"| S_PV
```

## 2. Bill of Materials (Estimated in INR)

| Item | Component / Part | Qty | Est. Unit (₹) | Total (₹) |
|---|---|---:|---:|---:|
| MCU | ESP32-S3 DevKitC-1 | 1 | 650 | 650 |
| H-Bridge MOSFETs | IRLZ44N Logic-Level N-MOSFET | 4 | 45 | 180 |
| Gate Drivers | IR2104 Half-Bridge Driver (dead-time) | 2 | 65 | 130 |
| Isolation Switches | IRF540N / 5V Relay Module (Primary + Backup) | 3 | 85 | 255 |
| Current Sensing | INA240 / ACS712-05B Current Sensor | 3 | 140 | 420 |
| Voltage Sensing | Precision 1% Resistor Dividers + TLV9062 Op-Amp | 1 | 180 | 180 |
| Thermal Sensing | 10k NTC Thermistor + 10k Pull-up | 2 | 25 | 50 |
| HW Overcurrent Trip | LM393 Comparator + 74HC74 Latch | 1 | 90 | 90 |
| Protection | 5A Fast-Blow Glass Fuses + Holders | 3 | 30 | 90 |
| DC Link & Passives | 1000µF 35V Cap, Heatsink, Perfboard, Wires | 1 | 350 | 350 |
| **Total** | | | | **₹2,395** |
