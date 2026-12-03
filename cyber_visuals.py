"""Cyber-style 3D animated HTML5 canvas component and 3D Plotly charts."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go


CYBER_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=JetBrains+Mono:wght@400;600&display=swap');

.stApp {
    background:
        radial-gradient(circle at 15% 15%, rgba(0, 245, 212, 0.08), transparent 35%),
        radial-gradient(circle at 85% 20%, rgba(0, 187, 249, 0.10), transparent 40%),
        linear-gradient(135deg, #040711 0%, #091124 55%, #050a16 100%);
    color: #e2f1ff;
}

/* Subtle cyber grid backdrop */
.stApp::before {
    content: "";
    position: fixed;
    inset: 0;
    background-image:
        linear-gradient(rgba(0, 245, 212, 0.035) 1px, transparent 1px),
        linear-gradient(90deg, rgba(0, 245, 212, 0.035) 1px, transparent 1px);
    background-size: 42px 42px;
    pointer-events: none;
    z-index: 0;
}

h1, h2, h3, .cyber-title {
    font-family: 'Orbitron', 'Segoe UI', sans-serif !important;
    letter-spacing: 0.06em;
    color: #e6fbff !important;
    text-shadow: 0 0 14px rgba(0, 245, 212, 0.35);
}

[data-testid="stSidebar"] {
    background: rgba(6, 12, 28, 0.92);
    border-right: 1px solid rgba(0, 245, 212, 0.25);
}

[data-testid="stMetric"] {
    background: rgba(9, 19, 40, 0.78);
    border: 1px solid rgba(0, 245, 212, 0.35);
    border-radius: 12px;
    padding: 14px 16px;
    box-shadow: 0 0 22px rgba(0, 187, 249, 0.12), inset 0 0 12px rgba(0, 245, 212, 0.06);
    backdrop-filter: blur(8px);
}

[data-testid="stMetricLabel"] {
    font-family: 'JetBrains Mono', monospace !important;
    color: #7dd3fc !important;
    text-transform: uppercase;
    font-size: 0.75rem !important;
    letter-spacing: 0.08em;
}

[data-testid="stMetricValue"] {
    font-family: 'Orbitron', sans-serif !important;
    color: #00f5d4 !important;
    text-shadow: 0 0 10px rgba(0, 245, 212, 0.4);
}

.cyber-banner {
    padding: 16px 22px;
    border-radius: 14px;
    border: 1px solid rgba(0, 245, 212, 0.45);
    background: linear-gradient(90deg, rgba(0, 245, 212, 0.10), rgba(0, 187, 249, 0.06), rgba(255, 42, 109, 0.08));
    box-shadow: 0 0 26px rgba(0, 245, 212, 0.15);
    margin-bottom: 14px;
}

.cyber-badge {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    padding: 3px 10px;
    border-radius: 999px;
    border: 1px solid #00f5d4;
    color: #00f5d4;
    background: rgba(0, 245, 212, 0.10);
    margin-bottom: 6px;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
}

.stTabs [data-baseweb="tab"] {
    font-family: 'JetBrains Mono', monospace;
    background: rgba(10, 20, 44, 0.75);
    border: 1px solid rgba(0, 187, 249, 0.25);
    border-radius: 8px;
    color: #bae6fd;
    padding: 8px 16px;
}

.stTabs [aria-selected="true"] {
    border-color: #00f5d4 !important;
    color: #00f5d4 !important;
    box-shadow: 0 0 14px rgba(0, 245, 212, 0.25);
}

div.stButton > button, div.stFormSubmitButton > button {
    font-family: 'Orbitron', sans-serif !important;
    background: linear-gradient(90deg, #00bbf9, #00f5d4) !important;
    color: #040711 !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 8px !important;
    box-shadow: 0 0 18px rgba(0, 245, 212, 0.45);
}
</style>
"""


def build_cyber_3d_scene_html(
    decision: str = "MONITOR",
    fraud_prob: float = 0.02,
    total_txns: int = 30000,
    fraud_count: int = 600,
) -> str:
    """Return a self-contained 60 FPS 3D WebGL-free Canvas cyber threat globe HTML snippet."""
    palette_map = {
        "BLOCK": ("#ff2a6d", "#ff6b9d", "THREAT INTERCEPTED // BLOCK"),
        "REVIEW": ("#ffb703", "#ffd166", "ANOMALY DETECTED // REVIEW"),
        "APPROVE": ("#00f5d4", "#00bbf9", "CHANNEL VERIFIED // APPROVE"),
        "MONITOR": ("#00f5d4", "#00bbf9", "ACTIVE 3D TELEMETRY // LIVE"),
    }
    primary, secondary, status_text = palette_map.get(decision, palette_map["MONITOR"])

    return f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  html, body {{
    margin: 0; padding: 0; overflow: hidden;
    background: radial-gradient(circle at center, #0b1736 0%, #040814 100%);
    font-family: 'Courier New', monospace;
    color: #d9f8ff;
  }}
  #wrap {{
    position: relative; width: 100%; height: 360px;
    border: 1px solid rgba(0, 245, 212, 0.35);
    border-radius: 14px; overflow: hidden;
    box-sizing: border-box;
    box-shadow: inset 0 0 36px rgba(0, 187, 249, 0.16);
  }}
  canvas {{ width: 100%; height: 100%; display: block; cursor: grab; }}
  canvas:active {{ cursor: grabbing; }}
  .hud-top {{
    position: absolute; top: 12px; left: 16px; right: 16px;
    display: flex; justify-content: space-between; align-items: center;
    pointer-events: none; font-size: 12px; letter-spacing: 1px;
  }}
  .status-pill {{
    padding: 4px 10px; border-radius: 999px;
    border: 1px solid {primary}; color: {primary};
    background: rgba(4, 8, 20, 0.78);
    box-shadow: 0 0 12px {primary}55;
    font-weight: bold;
  }}
  .hud-bottom {{
    position: absolute; bottom: 10px; left: 16px; right: 16px;
    display: flex; justify-content: space-between;
    pointer-events: none; font-size: 11px; color: #7dd3fc;
  }}
</style>
</head>
<body>
<div id="wrap">
  <div class="hud-top">
    <span class="status-pill">{status_text}</span>
    <span>RISK SCORE: {(fraud_prob * 100):.2f}% | DRAG TO ORBIT 3D MESH</span>
  </div>
  <canvas id="c"></canvas>
  <div class="hud-bottom">
    <span>WALLET NODES: 500 | STREAM TXNS: {total_txns:,} | FLAGGED: {fraud_count:,}</span>
    <span>ENGINE: RANDOM FOREST + 6 CYBER RULES</span>
  </div>
</div>

<script>
const canvas = document.getElementById("c");
const ctx = canvas.getContext("2d");
const PRIMARY = "{primary}";
const SECONDARY = "{secondary}";
const RISK = {fraud_prob:.4f};

function resize() {{
  const rect = canvas.parentElement.getBoundingClientRect();
  canvas.width = rect.width * window.devicePixelRatio;
  canvas.height = rect.height * window.devicePixelRatio;
}}
resize();
window.addEventListener("resize", resize);

// Generate 3D geodesic sphere vertices (Fibonacci lattice)
const N = 110;
const nodes = [];
const golden = Math.PI * (3 - Math.sqrt(5));
for (let i = 0; i < N; i++) {{
  const y = 1 - (i / (N - 1)) * 2;
  const r = Math.sqrt(1 - y * y);
  const theta = golden * i;
  nodes.push({{
    x: Math.cos(theta) * r,
    y: y,
    z: Math.sin(theta) * r,
    alert: (i % 13 === 0) || (RISK > 0.5 && i % 5 === 0)
  }});
}}

// Precompute neighboring edges
const edges = [];
for (let i = 0; i < N; i++) {{
  for (let j = i + 1; j < N; j++) {{
    const dx = nodes[i].x - nodes[j].x;
    const dy = nodes[i].y - nodes[j].y;
    const dz = nodes[i].z - nodes[j].z;
    if (dx*dx + dy*dy + dz*dz < 0.24) edges.push([i, j]);
  }}
}}

// Animated 3D transaction packets flying along orbital rings
const packets = Array.from({{length: 26}}, (_, k) => ({{
  angle: (k / 26) * Math.PI * 2,
  speed: 0.014 + (k % 5) * 0.004,
  tilt: ((k % 4) - 1.5) * 0.45,
  radius: 1.28 + (k % 3) * 0.14,
  isThreat: k % 6 === 0 || (RISK > 0.2 && k % 3 === 0)
}}));

let rotY = 0, rotX = 0.28;
let dragging = false, lastX = 0, lastY = 0;
canvas.addEventListener("mousedown", e => {{ dragging = true; lastX = e.clientX; lastY = e.clientY; }});
window.addEventListener("mouseup", () => dragging = false);
window.addEventListener("mousemove", e => {{
  if (!dragging) return;
  rotY += (e.clientX - lastX) * 0.008;
  rotX += (e.clientY - lastY) * 0.008;
  lastX = e.clientX; lastY = e.clientY;
}});

function project(x, y, z, w, h, scale) {{
  const cy = Math.cos(rotY), sy = Math.sin(rotY);
  const cx = Math.cos(rotX), sx = Math.sin(rotX);
  let x1 = x * cy - z * sy;
  let z1 = z * cy + x * sy;
  let y2 = y * cx - z1 * sx;
  let z2 = z1 * cx + y * sx;
  const fov = 3.2;
  const p = fov / (fov + z2);
  return {{ px: w / 2 + x1 * scale * p, py: h / 2 + y2 * scale * p, z: z2, p }};
}}

let tick = 0;
function frame() {{
  tick += 0.03;
  if (!dragging) rotY += 0.0055;
  const w = canvas.width, h = canvas.height;
  const scale = Math.min(w, h) * 0.28;

  ctx.clearRect(0, 0, w, h);

  // Outer cyber pulse ring
  const pulseR = scale * (1.22 + Math.sin(tick * 2) * 0.03);
  ctx.beginPath();
  ctx.arc(w / 2, h / 2, pulseR, 0, Math.PI * 2);
  ctx.strokeStyle = PRIMARY + "44";
  ctx.lineWidth = 2;
  ctx.stroke();

  const proj = nodes.map(n => project(n.x, n.y, n.z, w, h, scale));

  // Edges
  ctx.lineWidth = 1;
  for (const [i, j] of edges) {{
    const a = proj[i], b = proj[j];
    const alpha = Math.max(0.06, Math.min(0.45, (a.p + b.p) * 0.22));
    ctx.strokeStyle = `rgba(0, 210, 255, ${{alpha}})`;
    ctx.beginPath();
    ctx.moveTo(a.px, a.py);
    ctx.lineTo(b.px, b.py);
    ctx.stroke();
  }}

  // Nodes
  for (let i = 0; i < N; i++) {{
    const pr = proj[i];
    const r = Math.max(1.8, 3.6 * pr.p);
    const col = nodes[i].alert ? (RISK >= 0.2 ? "#ff2a6d" : PRIMARY) : SECONDARY;
    ctx.beginPath();
    ctx.arc(pr.px, pr.py, r, 0, Math.PI * 2);
    ctx.fillStyle = col;
    ctx.fill();
  }}

  // Orbiting transaction packets
  for (const pkt of packets) {{
    pkt.angle += pkt.speed;
    const x = Math.cos(pkt.angle) * pkt.radius;
    const z = Math.sin(pkt.angle) * pkt.radius;
    const y = Math.sin(pkt.angle * 2) * pkt.tilt;
    const pr = project(x, y, z, w, h, scale);
    const col = pkt.isThreat ? "#ff2a6d" : "#00f5d4";
    ctx.beginPath();
    ctx.arc(pr.px, pr.py, 4.2 * pr.p, 0, Math.PI * 2);
    ctx.fillStyle = col;
    ctx.shadowColor = col;
    ctx.shadowBlur = 12;
    ctx.fill();
    ctx.shadowBlur = 0;
  }}

  requestAnimationFrame(frame);
}}
frame();
</script>
</body>
</html>
"""


def build_3d_risk_space_figure(df: pd.DataFrame, max_legit_sample: int = 1200) -> go.Figure:
    """Create an interactive 3D Plotly scatter plot of real wallet risk dimensions."""
    fraud_df = df[df["is_fraud"] == 1]
    legit_df = df[df["is_fraud"] == 0].sample(
        n=min(max_legit_sample, int((df["is_fraud"] == 0).sum())),
        random_state=42,
    )

    fig = go.Figure()
    fig.add_trace(go.Scatter3d(
        x=legit_df["txns_last_10min"],
        y=legit_df["amount_to_avg_ratio"],
        z=legit_df["transaction_amount"],
        mode="markers",
        name="Legitimate (0)",
        marker=dict(size=3.2, color="#00bbf9", opacity=0.45),
    ))
    fig.add_trace(go.Scatter3d(
        x=fraud_df["txns_last_10min"],
        y=fraud_df["amount_to_avg_ratio"],
        z=fraud_df["transaction_amount"],
        mode="markers",
        name="Fraud (1)",
        marker=dict(size=4.5, color="#ff2a6d", opacity=0.88, symbol="diamond"),
    ))
    fig.update_layout(
        title="3D Cyber Risk Space: Velocity vs. Amount Ratio vs. Amount",
        paper_bgcolor="rgba(6, 12, 28, 0.85)",
        plot_bgcolor="rgba(6, 12, 28, 0.85)",
        font=dict(color="#d9f8ff", family="JetBrains Mono, monospace"),
        height=470,
        margin=dict(l=0, r=0, b=0, t=42),
        scene=dict(
            xaxis=dict(title="Txns in 10 Min", backgroundcolor="#071024", gridcolor="#1e3a5f"),
            yaxis=dict(title="Amount / 7d Avg", backgroundcolor="#071024", gridcolor="#1e3a5f"),
            zaxis=dict(title="Amount", backgroundcolor="#071024", gridcolor="#1e3a5f"),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=0.02, x=0.02),
    )
    return fig


def build_risk_gauge(fraud_prob: float, decision: str) -> go.Figure:
    """Create a cyber-styled Plotly probability gauge for single transaction scoring."""
    bar_color = {"APPROVE": "#00f5d4", "REVIEW": "#ffb703", "BLOCK": "#ff2a6d"}.get(decision, "#00f5d4")
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(fraud_prob * 100.0, 2),
        number={"suffix": "%", "font": {"color": bar_color, "size": 34}},
        title={"text": f"AI RISK PROBABILITY ({decision})", "font": {"color": "#e2f1ff", "size": 14}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#7dd3fc"},
            "bar": {"color": bar_color},
            "bgcolor": "#071024",
            "bordercolor": "#1e3a5f",
            "steps": [
                {"range": [0, 20], "color": "rgba(0, 245, 212, 0.16)"},
                {"range": [20, 75], "color": "rgba(255, 183, 3, 0.18)"},
                {"range": [75, 100], "color": "rgba(255, 42, 109, 0.22)"},
            ],
        },
    ))
    fig.update_layout(
        paper_bgcolor="rgba(6, 12, 28, 0.0)",
        font=dict(color="#d9f8ff"),
        height=250,
        margin=dict(l=20, r=20, t=40, b=10),
    )
    return fig
