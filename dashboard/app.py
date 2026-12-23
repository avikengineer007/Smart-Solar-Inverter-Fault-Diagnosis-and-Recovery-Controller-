"""Lightweight live dashboard server for Smart Solar Inverter Controller.

Serves a real-time HTML5/JS dashboard on http://127.0.0.1:8050 displaying
[SIMULATED] (or bench serial) telemetry, fault diagnosis, and state machine status.
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from src.inverter_sim import InverterSimulator
from src.detection import deterministic_threshold_check, extract_window_features, filter_signals
from src.controller import InverterController

HTML_PAGE = """<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>Smart Solar Inverter Fault & Recovery Dashboard</title>
  <style>
    body { font-family: system-ui, sans-serif; background: #0f172a; color: #e2e8f0; margin: 24px; }
    .card { background: #1e293b; padding: 16px; border-radius: 10px; margin-bottom: 16px; }
    .badge { padding: 4px 10px; border-radius: 6px; font-weight: 600; background: #0284c7; }
    .grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
  </style>
</head>
<body>
  <h2>Smart Solar Inverter Controller <span class="badge">SIMULATED</span></h2>
  <div class="card grid" id="metrics">Loading...</div>
  <div class="card" id="status">State: --</div>
  <script>
    async function refresh() {
      const r = await fetch('/api/telemetry');
      const d = await r.json();
      document.getElementById('metrics').innerHTML =
        `<div><b>V_dc:</b> ${d.v_dc.toFixed(2)} V</div>` +
        `<div><b>I_ac:</b> ${d.i_ac.toFixed(2)} A</div>` +
        `<div><b>P_ac:</b> ${d.p_ac.toFixed(1)} W</div>` +
        `<div><b>T_sw:</b> ${d.t_sw.toFixed(1)} C</div>`;
      document.getElementById('status').innerText =
        `State: ${d.state} | Switch: ${d.switch_path} | Threshold: ${d.reason}`;
    }
    setInterval(refresh, 1000);
    refresh();
  </script>
</body>
</html>"""

_sim = InverterSimulator(seed=42)
_ctrl = InverterController()
_ctrl.enable_normal()


class DashboardHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/api/telemetry":
            run = filter_signals(_sim.simulate_run("NORMAL", duration_s=0.04, fault_start_s=0.02))
            win = {k: v[:200] for k, v in run.items() if hasattr(v, "__len__") and len(v) == 400}
            feats = extract_window_features(win)
            thr = deterministic_threshold_check(feats)
            st = _ctrl.step(0.02, thr.hard_trip, thr.suspect, "NORMAL")
            payload = {
                "source": "SIMULATED",
                "v_dc": float(feats[2]),
                "i_ac": float(feats[6]),
                "p_ac": float(feats[8]),
                "t_sw": float(feats[14]),
                "state": st.value,
                "switch_path": _ctrl.switch_path.value,
                "reason": thr.reason,
            }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(payload).encode())
        else:
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode())


if __name__ == "__main__":
    print("Dashboard running at http://127.0.0.1:8050")
    HTTPServer(("127.0.0.1", 8050), DashboardHandler).serve_forever()
