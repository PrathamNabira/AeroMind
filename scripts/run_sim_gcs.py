#!/usr/bin/env python3
"""Flask Web Ground Control Station (GCS) for the pure-Python SimEngine.

Serves a single-file dark-mode HTML/JS dashboard at http://localhost:8080
and exposes /api/state, /api/command, and /api/reset without requiring ROS2
or Gazebo.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from flask import Flask, Response, jsonify, request

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PKG_ROOT = _REPO_ROOT / 'src' / 'aeromind'
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from aeromind.sim_engine import SimEngine  # noqa: E402

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AeroMind — Zero-Gazebo Sim &amp; Web GCS</title>
  <style>
    :root {
      --bg: #090e17;
      --panel: #111827;
      --panel-alt: #162032;
      --border: #243249;
      --text: #e5edf7;
      --muted: #8fa3bf;
      --cyan: #22d3ee;
      --blue: #3b82f6;
      --emerald: #10b981;
      --amber: #f59e0b;
      --red: #ef4444;
      --red-dark: #b91c1c;
      --purple: #a78bfa;
      --mono: "JetBrains Mono", "Fira Code", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      --sans: Inter, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      min-height: 100vh;
      background: radial-gradient(circle at top right, #121e33 0%, var(--bg) 55%);
      color: var(--text);
      font-family: var(--sans);
      display: flex;
      flex-direction: column;
      gap: 12px;
      padding: 14px 16px;
    }

    header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 16px;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
    }

    .brand-dot {
      width: 10px;
      height: 10px;
      border-radius: 50%;
      background: var(--emerald);
      box-shadow: 0 0 10px var(--emerald);
    }

    .brand h1 {
      font-size: 1.05rem;
      margin: 0;
      font-weight: 650;
      letter-spacing: 0.01em;
    }

    .header-meta {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
      font-size: 0.82rem;
      color: var(--muted);
    }

    .pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 4px 10px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--panel-alt);
      font-family: var(--mono);
      font-size: 0.76rem;
      color: var(--text);
    }

    .btn {
      cursor: pointer;
      border: 1px solid var(--border);
      background: var(--panel-alt);
      color: var(--text);
      padding: 7px 12px;
      border-radius: 7px;
      font-size: 0.82rem;
      font-weight: 600;
      transition: transform 0.08s ease, background 0.15s ease, border-color 0.15s ease;
    }

    .btn:hover { background: #1e2c44; border-color: #3a4f73; }
    .btn:active { transform: translateY(1px); }

    .btn-primary {
      background: #0284c7;
      border-color: #0ea5e9;
      color: #fff;
    }
    .btn-primary:hover { background: #0369a1; }

    .btn-preset {
      background: #132136;
      border-color: #294063;
      color: #bae6fd;
      font-size: 0.78rem;
      padding: 6px 10px;
    }
    .btn-preset:hover {
      background: #1b3150;
      border-color: var(--cyan);
    }

    .telemetry-grid {
      display: grid;
      grid-template-columns: repeat(5, minmax(150px, 1fr));
      gap: 10px;
    }

    @media (max-width: 1024px) {
      .telemetry-grid { grid-template-columns: repeat(2, minmax(140px, 1fr)); }
    }

    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 11px 14px;
      display: flex;
      flex-direction: column;
      gap: 5px;
    }

    .card-label {
      font-size: 0.72rem;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--muted);
    }

    .card-value {
      font-family: var(--mono);
      font-size: 1.35rem;
      font-weight: 700;
      line-height: 1.15;
    }

    .card-sub {
      font-family: var(--mono);
      font-size: 0.75rem;
      color: var(--muted);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    .battery-bar {
      height: 5px;
      width: 100%;
      background: #1f2937;
      border-radius: 999px;
      overflow: hidden;
      margin-top: 2px;
    }

    .battery-fill {
      height: 100%;
      width: 100%;
      background: var(--emerald);
      transition: width 0.25s ease, background-color 0.25s ease;
    }

    .badges {
      display: flex;
      align-items: center;
      gap: 7px;
      flex-wrap: wrap;
    }

    .badge {
      font-family: var(--mono);
      font-size: 0.78rem;
      font-weight: 700;
      padding: 3px 8px;
      border-radius: 6px;
      letter-spacing: 0.04em;
    }

    .badge-armed { background: rgba(16, 185, 129, 0.2); color: #34d399; border: 1px solid #059669; }
    .badge-disarmed { background: rgba(148, 163, 184, 0.14); color: #cbd5e1; border: 1px solid #475569; }
    .badge-mode { background: rgba(34, 211, 238, 0.16); color: var(--cyan); border: 1px solid #0891b2; }
    .badge-warn { background: rgba(245, 158, 11, 0.2); color: #fbbf24; border: 1px solid #d97706; }

    .workspace {
      display: grid;
      grid-template-columns: minmax(420px, 1.35fr) minmax(360px, 1fr);
      gap: 12px;
      flex: 1;
      min-height: 540px;
    }

    @media (max-width: 1080px) {
      .workspace { grid-template-columns: 1fr; }
    }

    .map-panel, .control-panel {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }

    .panel-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      flex-wrap: wrap;
    }

    .panel-title {
      font-size: 0.88rem;
      font-weight: 650;
      color: var(--text);
      letter-spacing: 0.02em;
    }

    .map-controls {
      display: flex;
      align-items: center;
      gap: 6px;
    }

    .canvas-wrap {
      position: relative;
      flex: 1;
      min-height: 440px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: #060b12;
      overflow: hidden;
    }

    canvas {
      display: block;
      width: 100%;
      height: 100%;
      cursor: grab;
    }

    canvas:active { cursor: grabbing; }

    .map-legend {
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      font-size: 0.75rem;
      color: var(--muted);
      padding-top: 2px;
    }

    .legend-item {
      display: inline-flex;
      align-items: center;
      gap: 5px;
    }

    .swatch {
      width: 10px;
      height: 10px;
      border-radius: 50%;
      display: inline-block;
    }

    .emergency-bar {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 8px;
    }

    .btn-emergency {
      background: linear-gradient(180deg, #ef4444 0%, #b91c1c 100%);
      border: 1px solid #f87171;
      color: #fff;
      font-weight: 800;
      font-size: 0.92rem;
      letter-spacing: 0.08em;
      padding: 11px 10px;
      border-radius: 8px;
      cursor: pointer;
      box-shadow: 0 2px 12px rgba(239, 68, 68, 0.28);
      transition: transform 0.08s ease, filter 0.15s ease;
    }

    .btn-emergency:hover { filter: brightness(1.1); }
    .btn-emergency:active { transform: translateY(1px); }

    .cmd-form {
      display: flex;
      gap: 8px;
    }

    .cmd-input {
      flex: 1;
      background: #0a111d;
      border: 1px solid var(--border);
      color: var(--text);
      padding: 9px 12px;
      border-radius: 8px;
      font-size: 0.9rem;
      outline: none;
    }

    .cmd-input:focus {
      border-color: var(--cyan);
      box-shadow: 0 0 0 2px rgba(34, 211, 238, 0.15);
    }

    .presets {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
    }

    .detections-strip {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      padding: 7px 10px;
      border-radius: 8px;
      background: var(--panel-alt);
      border: 1px solid var(--border);
      font-size: 0.78rem;
      color: var(--muted);
    }

    .log-panel {
      flex: 1;
      min-height: 250px;
      max-height: 410px;
      overflow-y: auto;
      background: #070c14;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px;
      font-family: var(--mono);
      font-size: 0.76rem;
      display: flex;
      flex-direction: column;
      gap: 5px;
    }

    .log-row {
      display: grid;
      grid-template-columns: 54px 74px 1fr;
      gap: 8px;
      align-items: start;
      padding: 4px 6px;
      border-radius: 5px;
      background: rgba(255, 255, 255, 0.02);
      line-height: 1.35;
      word-break: break-word;
    }

    .log-time { color: #64748b; }

    .log-cat {
      font-weight: 700;
      text-align: center;
      padding: 1px 5px;
      border-radius: 4px;
      font-size: 0.69rem;
    }

    .cat-THOUGHT { background: rgba(167, 139, 250, 0.18); color: #c4b5fd; }
    .cat-SAFETY { background: rgba(245, 158, 11, 0.22); color: #fcd34d; }
    .cat-EMERGENCY { background: rgba(239, 68, 68, 0.25); color: #fca5a5; }
    .cat-TARGET { background: rgba(16, 185, 129, 0.22); color: #6ee7b7; }
    .cat-MISSION { background: rgba(59, 130, 246, 0.22); color: #93c5fd; }
    .cat-USER { background: rgba(34, 211, 238, 0.18); color: #67e8f9; }
    .cat-LLM { background: rgba(148, 163, 184, 0.15); color: #cbd5e1; }
    .cat-STATUS { background: rgba(148, 163, 184, 0.12); color: #94a3b8; }
    .cat-ERROR { background: rgba(239, 68, 68, 0.25); color: #fca5a5; }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <span class="brand-dot" id="connDot"></span>
      <h1>AeroMind &mdash; Zero-Gazebo Sim &amp; Web GCS</h1>
    </div>
    <div class="header-meta">
      <span class="pill" id="llmPill">LLM: ...</span>
      <span class="pill" id="simTimePill">T+0.0s</span>
      <span class="pill" id="logFilePill">log: ...</span>
      <button class="btn" id="resetBtn" title="Reset simulator to home (0,0,0)">Reset Sim</button>
    </div>
  </header>

  <section class="telemetry-grid">
    <div class="card">
      <div class="card-label">Altitude (AGL)</div>
      <div class="card-value" id="altVal">0.0 m</div>
      <div class="card-sub" id="nedVal">NED: (0.0, 0.0, 0.0)</div>
    </div>
    <div class="card">
      <div class="card-label">Speed / Heading</div>
      <div class="card-value" id="speedVal">0.0 m/s</div>
      <div class="card-sub" id="hdgVal">HDG: 0.0&deg; | Target: 5.0 m/s</div>
    </div>
    <div class="card">
      <div class="card-label">Battery</div>
      <div class="card-value" id="battVal">100.0%</div>
      <div class="battery-bar"><div class="battery-fill" id="battFill"></div></div>
    </div>
    <div class="card">
      <div class="card-label">Armed / Mode</div>
      <div class="badges">
        <span class="badge badge-disarmed" id="armedBadge">DISARMED</span>
        <span class="badge badge-mode" id="modeBadge">IDLE</span>
      </div>
      <div class="card-sub" id="targetVal">SP: (0.0, 0.0, -10.0)</div>
    </div>
    <div class="card">
      <div class="card-label">Active Queue Step</div>
      <div class="card-value" style="font-size: 1.0rem;" id="queueVal">Idle (0 pending)</div>
      <div class="card-sub" id="searchVal">Search: none</div>
    </div>
  </section>

  <main class="workspace">
    <section class="map-panel">
      <div class="panel-header">
        <span class="panel-title">Top-Down NED Tactical Map (North Up / East Right)</span>
        <div class="map-controls">
          <button class="btn" id="zoomTacticalBtn">Tactical (80m)</button>
          <button class="btn" id="zoomGeofenceBtn">Geofence (280m)</button>
          <button class="btn" id="zoomInBtn">+</button>
          <button class="btn" id="zoomOutBtn">&minus;</button>
        </div>
      </div>
      <div class="canvas-wrap">
        <canvas id="mapCanvas"></canvas>
      </div>
      <div class="map-legend">
        <span class="legend-item"><span class="swatch" style="background:#22d3ee"></span>Drone &amp; Trail</span>
        <span class="legend-item"><span class="swatch" style="background:#ef4444"></span>Geofence (250m)</span>
        <span class="legend-item"><span class="swatch" style="background:#f59e0b"></span>Person (20, 0)</span>
        <span class="legend-item"><span class="swatch" style="background:#60a5fa"></span>Car (0, 25)</span>
        <span class="legend-item"><span class="swatch" style="background:#10b981"></span>Waypoints / Target</span>
      </div>
    </section>

    <section class="control-panel">
      <div class="panel-header">
        <span class="panel-title">Emergency Controls</span>
        <span class="badge badge-warn" id="llmBusyBadge" style="display:none;">LLM THINKING...</span>
      </div>
      <div class="emergency-bar">
        <button class="btn-emergency" id="btnHold">HOLD</button>
        <button class="btn-emergency" id="btnRtl">RTL</button>
        <button class="btn-emergency" id="btnLand">LAND</button>
      </div>

      <div class="panel-header" style="margin-top: 2px;">
        <span class="panel-title">Natural-Language Mission Command</span>
      </div>
      <form class="cmd-form" id="cmdForm">
        <input class="cmd-input" id="cmdInput" type="text"
               placeholder='e.g. "Take off to 20m, fly 40m north, then RTL"' autocomplete="off" />
        <button class="btn btn-primary" type="submit">Send</button>
      </form>

      <div class="presets">
        <button class="btn btn-preset" data-cmd="Take off 20m &amp; 30m square">Take off 20m &amp; 30m square</button>
        <button class="btn btn-preset" data-cmd="Search for person">Search for person</button>
        <button class="btn btn-preset" data-cmd="Test geofence block">Test geofence block</button>
        <button class="btn btn-preset" data-cmd="RTL">RTL</button>
      </div>

      <div class="detections-strip">
        <strong>YOLO Detections:</strong>
        <span id="detectionsText">None</span>
      </div>

      <div class="panel-header">
        <span class="panel-title">Live Reasoning, Safety &amp; Mission Log</span>
      </div>
      <div class="log-panel" id="logPanel"></div>
    </section>
  </main>

  <script>
    const canvas = document.getElementById('mapCanvas');
    const ctx = canvas.getContext('2d');

    let latestState = null;
    let viewRadiusM = 85;
    let panN = 0;
    let panE = 0;
    let dragging = false;
    let dragStart = null;
    let lastLogId = 0;

    function resizeCanvas() {
      const rect = canvas.parentElement.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      canvas.width = Math.max(300, Math.floor(rect.width * dpr));
      canvas.height = Math.max(300, Math.floor(rect.height * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    window.addEventListener('resize', () => { resizeCanvas(); drawMap(); });
    resizeCanvas();

    canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      const factor = e.deltaY > 0 ? 1.18 : 0.85;
      viewRadiusM = Math.max(20, Math.min(450, viewRadiusM * factor));
      drawMap();
    }, { passive: false });

    canvas.addEventListener('mousedown', (e) => {
      dragging = true;
      dragStart = { x: e.clientX, y: e.clientY, panN, panE };
    });

    window.addEventListener('mousemove', (e) => {
      if (!dragging || !dragStart) return;
      const w = canvas.clientWidth || 500;
      const h = canvas.clientHeight || 500;
      const pxPerM = Math.min(w, h) / (2 * viewRadiusM);
      const dx = e.clientX - dragStart.x;
      const dy = e.clientY - dragStart.y;
      panE = dragStart.panE - dx / pxPerM;
      panN = dragStart.panN + dy / pxPerM;
      drawMap();
    });

    window.addEventListener('mouseup', () => { dragging = false; });

    document.getElementById('zoomTacticalBtn').onclick = () => { viewRadiusM = 85; panN = 0; panE = 0; drawMap(); };
    document.getElementById('zoomGeofenceBtn').onclick = () => { viewRadiusM = 280; panN = 0; panE = 0; drawMap(); };
    document.getElementById('zoomInBtn').onclick = () => { viewRadiusM = Math.max(20, viewRadiusM * 0.75); drawMap(); };
    document.getElementById('zoomOutBtn').onclick = () => { viewRadiusM = Math.min(450, viewRadiusM * 1.33); drawMap(); };

    function toCanvas(north, east, w, h, pxPerM) {
      return [
        w / 2 + (east - panE) * pxPerM,
        h / 2 - (north - panN) * pxPerM
      ];
    }

    function drawMap() {
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      if (!w || !h) return;

      ctx.clearRect(0, 0, w, h);
      const pxPerM = Math.min(w, h) / (2 * viewRadiusM);

      // Grid spacing adapts to zoom.
      const stepM = viewRadiusM > 180 ? 50 : (viewRadiusM > 70 ? 20 : 10);
      const minE = Math.floor((panE - w / (2 * pxPerM)) / stepM) * stepM;
      const maxE = Math.ceil((panE + w / (2 * pxPerM)) / stepM) * stepM;
      const minN = Math.floor((panN - h / (2 * pxPerM)) / stepM) * stepM;
      const maxN = Math.ceil((panN + h / (2 * pxPerM)) / stepM) * stepM;

      ctx.lineWidth = 1;
      for (let e = minE; e <= maxE; e += stepM) {
        const [cx] = toCanvas(0, e, w, h, pxPerM);
        ctx.strokeStyle = e === 0 ? 'rgba(59, 130, 246, 0.3)' : 'rgba(148, 163, 184, 0.1)';
        ctx.beginPath();
        ctx.moveTo(cx, 0);
        ctx.lineTo(cx, h);
        ctx.stroke();
      }
      for (let n = minN; n <= maxN; n += stepM) {
        const [, cy] = toCanvas(n, 0, w, h, pxPerM);
        ctx.strokeStyle = n === 0 ? 'rgba(59, 130, 246, 0.3)' : 'rgba(148, 163, 184, 0.1)';
        ctx.beginPath();
        ctx.moveTo(0, cy);
        ctx.lineTo(w, cy);
        ctx.stroke();
      }

      // Compass indicator (N up, E right).
      ctx.fillStyle = '#94a3b8';
      ctx.font = 'bold 12px monospace';
      ctx.fillText('N (+X)', w / 2 - 22, 16);
      ctx.fillText('E (+Y)', w - 52, h / 2 - 6);

      if (!latestState) return;
      const st = latestState;

      // Geofence circle.
      const [hx, hy] = toCanvas(0, 0, w, h, pxPerM);
      ctx.save();
      ctx.strokeStyle = 'rgba(239, 68, 68, 0.75)';
      ctx.lineWidth = 2;
      ctx.setLineDash([8, 6]);
      ctx.beginPath();
      ctx.arc(hx, hy, st.geofence_radius_m * pxPerM, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();

      // Home (0, 0) marker.
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(hx, hy, 8, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = '#38bdf8';
      ctx.font = 'bold 11px monospace';
      ctx.fillText('H (0,0)', hx + 10, hy + 4);

      // Active orbit circle.
      if (st.orbit && st.orbit.active) {
        const [ocx, ocy] = toCanvas(st.orbit.cx, st.orbit.cy, w, h, pxPerM);
        ctx.save();
        ctx.strokeStyle = 'rgba(34, 211, 238, 0.55)';
        ctx.lineWidth = 1.5;
        ctx.setLineDash([5, 5]);
        ctx.beginPath();
        ctx.arc(ocx, ocy, st.orbit.radius * pxPerM, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }

      // Active square survey waypoints.
      if (st.square && st.square.active && st.square.waypoints.length) {
        const wps = st.square.waypoints;
        ctx.save();
        ctx.strokeStyle = 'rgba(16, 185, 129, 0.7)';
        ctx.lineWidth = 1.8;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        wps.forEach((wp, i) => {
          const [wx, wy] = toCanvas(wp[0], wp[1], w, h, pxPerM);
          if (i === 0) ctx.moveTo(wx, wy);
          else ctx.lineTo(wx, wy);
        });
        ctx.closePath();
        ctx.stroke();
        ctx.restore();

        wps.forEach((wp, i) => {
          const [wx, wy] = toCanvas(wp[0], wp[1], w, h, pxPerM);
          const isActive = i === st.square.wp_index;
          ctx.fillStyle = isActive ? '#34d399' : '#059669';
          ctx.beginPath();
          ctx.arc(wx, wy, isActive ? 5.5 : 4, 0, Math.PI * 2);
          ctx.fill();
          ctx.font = '10px monospace';
          ctx.fillText('WP' + (i + 1), wx + 7, wy - 5);
        });
      }

      // World objects (person & car).
      (st.world_objects || []).forEach((obj) => {
        const [ox, oy] = toCanvas(obj.x, obj.y, w, h, pxPerM);
        const isPerson = obj.class === 'person';
        if (obj.detected) {
          ctx.strokeStyle = '#10b981';
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(ox, oy, 13, 0, Math.PI * 2);
          ctx.stroke();
        }
        ctx.fillStyle = isPerson ? '#f59e0b' : '#60a5fa';
        if (isPerson) {
          ctx.beginPath();
          ctx.arc(ox, oy, 6, 0, Math.PI * 2);
          ctx.fill();
        } else {
          ctx.fillRect(ox - 7, oy - 5, 14, 10);
        }
        ctx.fillStyle = obj.detected ? '#6ee7b7' : '#e2e8f0';
        ctx.font = 'bold 11px monospace';
        ctx.fillText(
          obj.class + ' (' + obj.x.toFixed(0) + ',' + obj.y.toFixed(0) + ')',
          ox + 10,
          oy + 4
        );
      });

      // Flight trail.
      if (st.trail && st.trail.length > 1) {
        ctx.strokeStyle = 'rgba(34, 211, 238, 0.75)';
        ctx.lineWidth = 2;
        ctx.beginPath();
        st.trail.forEach((pt, idx) => {
          const [tx, ty] = toCanvas(pt[0], pt[1], w, h, pxPerM);
          if (idx === 0) ctx.moveTo(tx, ty);
          else ctx.lineTo(tx, ty);
        });
        ctx.stroke();
      }

      // Drone position + target line + camera FOV wedge + heading arrow.
      const [dx, dy] = toCanvas(st.position.x, st.position.y, w, h, pxPerM);
      const [tx, ty] = toCanvas(st.target.x, st.target.y, w, h, pxPerM);

      if (st.armed) {
        ctx.save();
        ctx.strokeStyle = 'rgba(16, 185, 129, 0.5)';
        ctx.lineWidth = 1.2;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(dx, dy);
        ctx.lineTo(tx, ty);
        ctx.stroke();
        ctx.restore();

        // Active target crosshair.
        ctx.strokeStyle = '#10b981';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(tx - 6, ty); ctx.lineTo(tx + 6, ty);
        ctx.moveTo(tx, ty - 6); ctx.lineTo(tx, ty + 6);
        ctx.stroke();
      }

      // NED yaw=0 is North (-Y on canvas); canvas angle = yaw - pi/2.
      const canvasAngle = st.yaw_rad - Math.PI / 2;

      // Subtle 25m, 90-deg camera FOV cone.
      ctx.save();
      ctx.fillStyle = 'rgba(34, 211, 238, 0.08)';
      ctx.beginPath();
      ctx.moveTo(dx, dy);
      ctx.arc(dx, dy, 25 * pxPerM, canvasAngle - Math.PI / 4, canvasAngle + Math.PI / 4);
      ctx.closePath();
      ctx.fill();
      ctx.restore();

      // Drone chevron + heading arrow.
      ctx.save();
      ctx.translate(dx, dy);
      ctx.rotate(canvasAngle);
      ctx.fillStyle = st.armed ? '#22d3ee' : '#94a3b8';
      ctx.strokeStyle = '#0f172a';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(13, 0);
      ctx.lineTo(-9, -8);
      ctx.lineTo(-5, 0);
      ctx.lineTo(-9, 8);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      ctx.restore();

      // Scale bar bottom-left.
      const scaleMeters = viewRadiusM > 150 ? 50 : 20;
      const scalePx = scaleMeters * pxPerM;
      ctx.strokeStyle = '#94a3b8';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(14, h - 16);
      ctx.lineTo(14 + scalePx, h - 16);
      ctx.stroke();
      ctx.fillStyle = '#cbd5e1';
      ctx.font = '11px monospace';
      ctx.fillText(scaleMeters + ' m', 14, h - 22);
    }

    function updateTelemetry(st) {
      document.getElementById('llmPill').textContent = 'LLM: ' + st.llm_provider.toUpperCase() + ' (' + st.llm_model + ')';
      document.getElementById('simTimePill').textContent = 'T+' + st.sim_time.toFixed(1) + 's';
      document.getElementById('logFilePill').textContent = st.log_file;

      document.getElementById('altVal').textContent = st.position.alt_agl.toFixed(1) + ' m';
      document.getElementById('nedVal').textContent =
        'NED: (' + st.position.x.toFixed(1) + ', ' + st.position.y.toFixed(1) + ', ' + st.position.z.toFixed(1) + ')';

      document.getElementById('speedVal').textContent = st.velocity.speed.toFixed(1) + ' m/s';
      document.getElementById('hdgVal').textContent =
        'HDG: ' + st.heading_deg.toFixed(0) + '° | Target: ' + st.velocity.target_speed.toFixed(1) + ' m/s';

      const batt = st.battery_pct;
      document.getElementById('battVal').textContent = batt.toFixed(1) + '%';
      const fill = document.getElementById('battFill');
      fill.style.width = Math.max(0, Math.min(100, batt)) + '%';
      fill.style.background = batt > 40 ? 'var(--emerald)' : (batt > 20 ? 'var(--amber)' : 'var(--red)');

      const armedBadge = document.getElementById('armedBadge');
      armedBadge.textContent = st.armed ? 'ARMED' : 'DISARMED';
      armedBadge.className = 'badge ' + (st.armed ? 'badge-armed' : 'badge-disarmed');
      document.getElementById('modeBadge').textContent = st.mode;
      document.getElementById('targetVal').textContent =
        'SP: (' + st.target.x.toFixed(1) + ', ' + st.target.y.toFixed(1) + ', ' + st.target.z.toFixed(1) + ')';

      document.getElementById('queueVal').textContent = st.mission.status_label;
      document.getElementById('searchVal').textContent =
        st.orbit.target_class ? ('Searching: ' + st.orbit.target_class) : 'Search: none';

      document.getElementById('llmBusyBadge').style.display = st.llm_busy ? 'inline-block' : 'none';

      if (st.detections && st.detections.length) {
        document.getElementById('detectionsText').textContent = st.detections
          .map((d) => d.class + ' (' + Math.round(d.confidence * 100) + '%)')
          .join(', ');
      } else {
        document.getElementById('detectionsText').textContent = 'None';
      }

      // Append new log entries without rebuilding DOM unnecessarily.
      const logPanel = document.getElementById('logPanel');
      const incoming = st.logs || [];
      if (incoming.length && incoming[incoming.length - 1].id < lastLogId) {
        logPanel.innerHTML = '';
        lastLogId = 0;
      }
      let added = false;
      incoming.forEach((entry) => {
        if (entry.id <= lastLogId) return;
        lastLogId = entry.id;
        added = true;

        const row = document.createElement('div');
        row.className = 'log-row';

        const timeEl = document.createElement('span');
        timeEl.className = 'log-time';
        timeEl.textContent = entry.sim_time.toFixed(1) + 's';

        const catEl = document.createElement('span');
        catEl.className = 'log-cat cat-' + entry.category;
        catEl.textContent = entry.category;

        const msgEl = document.createElement('span');
        msgEl.textContent = entry.message;

        row.appendChild(timeEl);
        row.appendChild(catEl);
        row.appendChild(msgEl);
        logPanel.appendChild(row);
      });
      if (added) {
        logPanel.scrollTop = logPanel.scrollHeight;
      }
    }

    let pollInFlight = false;

    async function pollState() {
      if (pollInFlight) return;
      pollInFlight = true;
      try {
        const res = await fetch('/api/state');
        if (!res.ok) return;
        latestState = await res.json();
        updateTelemetry(latestState);
        drawMap();
      } catch (err) {
        console.error('State poll failed:', err);
      } finally {
        pollInFlight = false;
      }
    }

    async function sendCommand(commandText) {
      if (!commandText || !commandText.trim()) return;
      await fetch('/api/command', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ command: commandText.trim() }),
      });
      pollState();
    }

    async function sendEmergency(action) {
      await fetch('/api/command', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ emergency: action }),
      });
      pollState();
    }

    document.getElementById('cmdForm').addEventListener('submit', (e) => {
      e.preventDefault();
      const input = document.getElementById('cmdInput');
      const val = input.value;
      input.value = '';
      sendCommand(val);
    });

    document.querySelectorAll('.btn-preset').forEach((btn) => {
      btn.addEventListener('click', () => sendCommand(btn.getAttribute('data-cmd')));
    });

    document.getElementById('btnHold').onclick = () => sendEmergency('hold');
    document.getElementById('btnRtl').onclick = () => sendEmergency('rtl');
    document.getElementById('btnLand').onclick = () => sendEmergency('land');

    document.getElementById('resetBtn').onclick = async () => {
      await fetch('/api/reset', { method: 'POST' });
      document.getElementById('logPanel').innerHTML = '';
      lastLogId = 0;
      pollState();
    };

    pollState();
    setInterval(pollState, 150);
  </script>
</body>
</html>
"""


def create_app(engine: SimEngine | None = None) -> Flask:
    """Create the Flask GCS web application wired to ``engine``."""
    app = Flask(__name__)
    sim = engine if engine is not None else SimEngine()
    app.config['SIM_ENGINE'] = sim

    @app.get('/')
    def index() -> Response:
        return Response(DASHBOARD_HTML, mimetype='text/html')

    @app.get('/api/state')
    def api_state() -> Response:
        return jsonify(sim.get_state())

    @app.post('/api/command')
    def api_command():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({'error': 'Request body must be a JSON object'}), 400

        emergency = payload.get('emergency')
        if emergency is not None:
            try:
                result = sim.emergency_action(str(emergency))
            except ValueError as exc:
                return jsonify({'error': str(exc)}), 400
            return jsonify(result), 200

        command = payload.get('command')
        if not isinstance(command, str) or not command.strip():
            return jsonify({'error': "Missing non-empty 'command' string"}), 400

        sync = bool(payload.get('sync', False))
        result = sim.send_command(command, sync=sync)
        return jsonify(result), 200

    @app.post('/api/reset')
    def api_reset() -> Response:
        state = sim.reset()
        return jsonify(state)

    return app


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run the AeroMind zero-Gazebo simulator and web GCS.'
    )
    parser.add_argument(
        '--host',
        default=os.environ.get('SIM_HOST', '0.0.0.0'),
        help='Bind address (default: 0.0.0.0)',
    )
    parser.add_argument(
        '--port',
        type=int,
        default=int(os.environ.get('SIM_PORT', '8080')),
        help='HTTP port (default: 8080)',
    )
    parser.add_argument(
        '--provider',
        default=None,
        help='LLM provider: mock, ollama, openai_compatible, or auto',
    )
    parser.add_argument('--base-url', default=None, help='LLM server base URL')
    parser.add_argument('--model', default=None, help='LLM model name')
    parser.add_argument(
        '--log-dir',
        default='logs',
        help='Directory for JSONL flight logs (default: logs)',
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    )
    # Silence per-request werkzeug polling logs at 10 Hz.
    logging.getLogger('werkzeug').setLevel(logging.WARNING)

    engine = SimEngine(
        llm_provider=args.provider,
        llm_base_url=args.base_url,
        llm_model=args.model,
        log_dir=args.log_dir,
    )
    app = create_app(engine)
    engine.start()
    print(
        f'Sim GCS running at http://localhost:{args.port} '
        f'(LLM={engine.llm_provider}/{engine.llm_model}, log={engine.log_path})',
        flush=True,
    )
    try:
        app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)
    finally:
        engine.stop()


if __name__ == '__main__':
    main()
