/**
 * Smart Solar Inverter Fault Diagnosis & Recovery Controller (ESP32-S3 Bench Prototype)
 * SAFETY: 12-24V DC current-limited bench prototype only. No grid connection.
 * Default state on boot/reset/crash: ISOLATED (all switches OPEN).
 */

#include <Arduino.h>
#include <math.h>

// GPIO Pin Definitions (ESP32-S3)
constexpr int PIN_SW_PRIMARY   = 4;   // Primary isolation MOSFET/relay (LOW = OPEN)
constexpr int PIN_SW_BACKUP    = 5;   // Redundant backup path (LOW = OPEN)
constexpr int PIN_PWM_ENABLE   = 6;   // H-bridge gate driver SD/EN (LOW = DISABLED)
constexpr int PIN_HW_OC_TRIP   = 7;   // Hardware comparator overcurrent trip (active LOW)
constexpr int PIN_MANUAL_RESET = 8;   // Manual reset pushbutton (active LOW)

// ADC Channels
constexpr int ADC_V_PV = 1;
constexpr int ADC_I_PV = 2;
constexpr int ADC_V_DC = 3;
constexpr int ADC_I_DC = 9;
constexpr int ADC_V_AC = 10;
constexpr int ADC_I_AC = 11;
constexpr int ADC_T_SW = 12;

enum class InverterState { NORMAL, SUSPECT, ISOLATED, RECOVERY_TEST, DEGRADED, LOCKOUT };
enum class SwitchPath { ALL_OPEN, PRIMARY, BACKUP };

volatile bool g_hw_trip_latched = false;
InverterState g_state = InverterState::ISOLATED;
SwitchPath g_path = SwitchPath::ALL_OPEN;
int g_retry_count = 0;
unsigned long g_isolated_ms = 0;

void IRAM_ATTR onHardwareOvercurrentTrip() {
    digitalWrite(PIN_PWM_ENABLE, LOW);
    digitalWrite(PIN_SW_PRIMARY, LOW);
    digitalWrite(PIN_SW_BACKUP, LOW);
    g_hw_trip_latched = true;
}

void setSwitchBreakBeforeMake(SwitchPath target) {
    if (target == g_path) return;
    // Break-before-make: always open all paths first
    digitalWrite(PIN_SW_PRIMARY, LOW);
    digitalWrite(PIN_SW_BACKUP, LOW);
    delayMicroseconds(500);  // 500 us dead-time
    if (target == SwitchPath::PRIMARY) {
        digitalWrite(PIN_SW_PRIMARY, HIGH);
    } else if (target == SwitchPath::BACKUP) {
        digitalWrite(PIN_SW_BACKUP, HIGH);
    }
    g_path = target;
}

void setup() {
    // Fail-safe defaults immediately on boot
    pinMode(PIN_SW_PRIMARY, OUTPUT);
    pinMode(PIN_SW_BACKUP, OUTPUT);
    pinMode(PIN_PWM_ENABLE, OUTPUT);
    digitalWrite(PIN_SW_PRIMARY, LOW);
    digitalWrite(PIN_SW_BACKUP, LOW);
    digitalWrite(PIN_PWM_ENABLE, LOW);

    pinMode(PIN_HW_OC_TRIP, INPUT_PULLUP);
    pinMode(PIN_MANUAL_RESET, INPUT_PULLUP);
    attachInterrupt(digitalPinToInterrupt(PIN_HW_OC_TRIP), onHardwareOvercurrentTrip, FALLING);

    Serial.begin(115200);
    analogReadResolution(12);
}

void loop() {
    if (g_hw_trip_latched) {
        g_state = InverterState::LOCKOUT;
    }

    if (digitalRead(PIN_MANUAL_RESET) == LOW && g_state == InverterState::LOCKOUT) {
        g_hw_trip_latched = false;
        g_retry_count = 0;
        setSwitchBreakBeforeMake(SwitchPath::ALL_OPEN);
        g_state = InverterState::ISOLATED;
        delay(200);
    }

    // Read scaled sensors (placeholder scaling for 12-24V bench dividers/shunts)
    float v_dc = analogRead(ADC_V_DC) * (33.0f / 4095.0f);
    float i_ac = (analogRead(ADC_I_AC) - 2048) * (10.0f / 2048.0f);
    float t_sw = analogRead(ADC_T_SW) * (120.0f / 4095.0f);

    // Deterministic Layer-1 protection
    bool hard_trip = (fabsf(i_ac) > 6.5f) || (v_dc > 28.5f) || (t_sw > 85.0f);
    if (hard_trip) {
        digitalWrite(PIN_PWM_ENABLE, LOW);
        setSwitchBreakBeforeMake(SwitchPath::ALL_OPEN);
        g_state = InverterState::LOCKOUT;
    }

    // Telemetry JSON for live dashboard
    Serial.printf("{\"state\":%d,\"v_dc\":%.2f,\"i_ac\":%.2f,\"t_sw\":%.1f,\"retries\":%d}\n",
                  static_cast<int>(g_state), v_dc, i_ac, t_sw, g_retry_count);
    delay(20);  // 50 Hz control/telemetry cycle
}
