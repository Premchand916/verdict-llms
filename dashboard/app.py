"""FastAPI dashboard for VERDICT — visual trend view."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="VERDICT Dashboard", version="0.1.0")

REPORT_DIR = Path(".")
STATIC_DIR = Path(__file__).parent / "static"

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve the dashboard UI."""
    return HTMLResponse(content=_dashboard_html())


@app.get("/api/report")
async def get_report():
    """Return the latest report.json."""
    report_path = REPORT_DIR / "report.json"
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="No report.json found. Run 'verdict calibrate' first.")
    return json.loads(report_path.read_text())


@app.get("/api/badge")
async def get_badge():
    """Return shields.io badge JSON."""
    badge_path = REPORT_DIR / "badge.json"
    if not badge_path.exists():
        return {"schemaVersion": 1, "label": "verdict", "message": "uncalibrated", "color": "lightgrey"}
    return json.loads(badge_path.read_text())


@app.get("/report.html", response_class=HTMLResponse)
async def get_html_report():
    """Serve the HTML report."""
    html_path = REPORT_DIR / "report.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="No report.html found.")
    return HTMLResponse(content=html_path.read_text())


def _dashboard_html() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>VERDICT Dashboard</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
  <style>
    :root { --bg:#0f1117; --card:#1a1d27; --border:#2d3040; --text:#e2e8f0; --muted:#94a3b8; --accent:#6366f1; --pass:#22c55e; --fail:#ef4444; }
    * { box-sizing:border-box; margin:0; padding:0; }
    body { background:var(--bg); color:var(--text); font-family:'Segoe UI',system-ui,sans-serif; padding:2rem; }
    h1 { font-size:2rem; color:var(--accent); margin-bottom:0.25rem; }
    .sub { color:var(--muted); margin-bottom:2rem; }
    .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:1rem; margin-bottom:2rem; }
    .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:1.5rem; }
    .label { font-size:0.7rem; text-transform:uppercase; letter-spacing:0.1em; color:var(--muted); margin-bottom:0.5rem; }
    .value { font-size:2rem; font-weight:700; }
    .pass { color:var(--pass); } .fail { color:var(--fail); }
    .badge { display:inline-flex; align-items:center; padding:0.4rem 1.2rem; border-radius:999px; font-weight:700; margin-bottom:1.5rem; }
    .badge.PASS { background:rgba(34,197,94,0.15); color:var(--pass); border:1px solid var(--pass); }
    .badge.FAIL { background:rgba(239,68,68,0.15); color:var(--fail); border:1px solid var(--fail); }
    .badge.unknown { background:rgba(148,163,184,0.15); color:var(--muted); border:1px solid var(--muted); }
    canvas { max-height:280px; }
    a { color:var(--accent); text-decoration:none; }
    a:hover { text-decoration:underline; }
  </style>
</head>
<body>
  <h1>⚖ VERDICT Dashboard</h1>
  <p class="sub">LLM-Judge Calibration Platform · <a href="/report.html">View Full Report →</a></p>
  <div id="verdict-badge" class="badge unknown">Loading...</div>
  <div class="grid" id="metrics"></div>
  <div class="card" style="margin-bottom:2rem;">
    <h2 style="margin-bottom:1rem;font-size:1.1rem;">Calibration Summary</h2>
    <canvas id="chart"></canvas>
  </div>
  <div class="card" id="bias-card" style="display:none;margin-bottom:2rem;">
    <h2 style="margin-bottom:1rem;font-size:1.1rem;">Bias Lab Results</h2>
    <div id="bias-results"></div>
  </div>
  <script>
    async function load() {
      let data;
      try { data = await fetch('/api/report').then(r => r.json()); }
      catch(e) { document.getElementById('verdict-badge').textContent = 'No report available — run verdict calibrate'; return; }

      const cal = data.calibration;
      if (cal) {
        const badge = document.getElementById('verdict-badge');
        badge.textContent = `${cal.verdict} — κ = ${cal.kappa.toFixed(3)} [${cal.ci_low.toFixed(3)}–${cal.ci_high.toFixed(3)}]`;
        badge.className = `badge ${cal.verdict}`;

        document.getElementById('metrics').innerHTML = `
          <div class="card"><div class="label">Cohen's κ</div>
            <div class="value ${cal.kappa >= cal.kappa_floor ? 'pass' : 'fail'}">${cal.kappa.toFixed(4)}</div>
            <div style="color:var(--muted);font-size:.85rem;">floor: ${cal.kappa_floor}</div></div>
          <div class="card"><div class="label">Agreement</div>
            <div class="value ${cal.agreement_rate >= 0.7 ? 'pass' : 'fail'}">${(cal.agreement_rate*100).toFixed(1)}%</div>
            <div style="color:var(--muted);font-size:.85rem;">${cal.n_agreed}/${cal.n_examples}</div></div>
          ${cal.alpha !== null ? `<div class="card"><div class="label">Krippendorff α</div>
            <div class="value ${cal.alpha >= 0.6 ? 'pass' : 'fail'}">${cal.alpha.toFixed(4)}</div></div>` : ''}
          <div class="card"><div class="label">CI Width</div>
            <div class="value">${cal.ci_width.toFixed(4)}</div>
            <div style="color:var(--muted);font-size:.85rem;">95% confidence</div></div>
        `;

        new Chart(document.getElementById('chart'), {
          type: 'bar',
          data: {
            labels: Object.keys(cal.per_class || {}),
            datasets: [
              { label: 'Precision', data: Object.values(cal.per_class||{}).map(v=>v.precision), backgroundColor: 'rgba(99,102,241,0.7)' },
              { label: 'Recall', data: Object.values(cal.per_class||{}).map(v=>v.recall), backgroundColor: 'rgba(34,197,94,0.7)' },
              { label: 'F1', data: Object.values(cal.per_class||{}).map(v=>v.f1), backgroundColor: 'rgba(245,158,11,0.7)' },
            ]
          },
          options: { responsive:true, scales:{y:{min:0,max:1,ticks:{color:'#94a3b8'},grid:{color:'#2d3040'}},x:{ticks:{color:'#94a3b8'},grid:{color:'#2d3040'}}}, plugins:{legend:{labels:{color:'#e2e8f0'}}} }
        });
      }

      if (data.bias && data.bias.length) {
        document.getElementById('bias-card').style.display = '';
        document.getElementById('bias-results').innerHTML = data.bias.map(b => {
          const detected = b.flag.includes('DETECTED') || b.flag.includes('ANTI-');
          const color = detected ? '#fca5a5' : '#86efac';
          const bg = detected ? 'rgba(239,68,68,0.1)' : 'rgba(34,197,94,0.1)';
          return `<div style="padding:.75rem;margin-bottom:.5rem;border-radius:8px;background:${bg};color:${color}">
            <strong>${b.bias_type.toUpperCase()}</strong>: ${b.flag}
            <span style="color:var(--muted);margin-left:.5rem;font-size:.85rem">n=${b.n_pairs}, p=${b.p_value.toFixed(3)}</span>
          </div>`;
        }).join('');
      }
    }
    load();
  </script>
</body>
</html>"""


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
