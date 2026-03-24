from __future__ import annotations

import json
import threading
import time
import os
import socket
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from flask import Flask, Response, jsonify, render_template_string, request

app = Flask(__name__)

VISION_TARGET_HOST = os.getenv('VISION_TARGET_HOST', 'rov2.local')   
VISION_TARGET_PORT = int(os.getenv('VISION_TARGET_PORT', '5000'))

VISION_MIN_CONF = float(os.getenv('VISION_MIN_CONF', '0.60'))
VISION_DEADBAND = float(os.getenv('VISION_DEADBAND', '0.04'))

VISION_K_FORWARD = float(os.getenv('VISION_K_FORWARD', '0.45'))
VISION_K_LATERAL = float(os.getenv('VISION_K_LATERAL', '0.45'))
VISION_MAX_CMD = float(os.getenv('VISION_MAX_CMD', '0.35'))

vision_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
vision_sock.setblocking(False)


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def build_visual_packet(agent_id: str, record: AgentRecord) -> Dict[str, Any]:
    status = dict(record.status or {})
    mode = str(status.get('mode', 'IDLE'))
    bbox = status.get('bbox')
    conf = float(status.get('confidence', 0.0))
    ex_norm = float(status.get('ex_norm', 0.0))
    ey_norm = float(status.get('ey_norm', 0.0))

    valid = (mode == 'TRACKING') and (bbox is not None) and (conf >= VISION_MIN_CONF)

    if valid:
        # Camera nhìn xuống:
        # ex > 0  => target lệch phải => strafe phải
        # ey > 0  => target lệch xuống => lùi lại => forward âm
        lateral_cmd = clamp(VISION_K_LATERAL * ex_norm, -VISION_MAX_CMD, VISION_MAX_CMD)
        forward_cmd = clamp(-VISION_K_FORWARD * ey_norm, -VISION_MAX_CMD, VISION_MAX_CMD)

        if abs(lateral_cmd) < VISION_DEADBAND:
            lateral_cmd = 0.0
        if abs(forward_cmd) < VISION_DEADBAND:
            forward_cmd = 0.0
    else:
        lateral_cmd = 0.0
        forward_cmd = 0.0

    return {
        'agent_id': agent_id,
        'ts': time.time(),
        'vision_valid': bool(valid),
        'confidence': conf,
        'mode': mode,
        'bbox': bbox,
        'ex_norm': ex_norm,
        'ey_norm': ey_norm,
        'forward_cmd': float(forward_cmd),
        'lateral_cmd': float(lateral_cmd),
    }


def send_visual_packet(agent_id: str, record: AgentRecord) -> None:
    packet = build_visual_packet(agent_id, record)
    try:
        vision_sock.sendto(
            json.dumps(packet).encode('utf-8'),
            (VISION_TARGET_HOST, VISION_TARGET_PORT),
        )
    except OSError:
        pass

@dataclass
class AgentRecord:
    latest_frame: Optional[bytes] = None
    frame_seq: int = 0
    last_seen: float = 0.0
    status: Dict[str, Any] = field(default_factory=dict)
    width: int = 0
    height: int = 0


records: Dict[str, AgentRecord] = defaultdict(AgentRecord)
commands_by_agent: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
next_command_id = 1
lock = threading.Lock()


INDEX_HTML = '''<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Host Web Tracker</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0f172a;
      --panel: #111827;
      --panel-2: #1f2937;
      --text: #e5e7eb;
      --muted: #94a3b8;
      --accent: #22c55e;
      --warn: #f59e0b;
      --danger: #ef4444;
      --border: rgba(255,255,255,0.10);
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: Inter, Arial, sans-serif; background: linear-gradient(180deg, #020617 0%, var(--bg) 100%); color: var(--text); }
    .page { max-width: 1380px; margin: 0 auto; padding: 20px; }
    .toolbar, .toolbar-left, .toolbar-right { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
    .toolbar { justify-content: space-between; margin-bottom: 14px; }
    .badge { display: inline-flex; gap: 8px; align-items: center; padding: 10px 12px; border-radius: 999px; background: rgba(255,255,255,0.05); border: 1px solid var(--border); }
    .dot { width: 10px; height: 10px; border-radius: 999px; background: var(--muted); }
    .dot.TRACKING { background: var(--accent); }
    .dot.LOST { background: var(--danger); }
    .dot.PAUSED { background: var(--warn); }
    input, button { border: 1px solid var(--border); border-radius: 12px; padding: 10px 14px; background: var(--panel-2); color: var(--text); }
    button { cursor: pointer; font-weight: 600; }
    button.danger { background: rgba(239,68,68,0.16); }
    .card { background: rgba(17,24,39,0.85); border: 1px solid var(--border); border-radius: 16px; padding: 14px; }
    .video-card { position: relative; width: 100%; border-radius: 18px; overflow: hidden; border: 1px solid var(--border); background: #000; box-shadow: 0 20px 45px rgba(0,0,0,0.25); }
    #stream { display: block; width: 100%; max-width: 1280px; aspect-ratio: 16/9; object-fit: contain; cursor: crosshair; user-select: none; }
    #overlay { position: absolute; display: none; z-index: 20; pointer-events: none; border: 2px solid #ef4444; background: rgba(239,68,68,0.12); border-radius: 8px; }
    .hud { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-top: 14px; }
    .metric { font-size: 24px; font-weight: 700; margin-top: 4px; }
    .helper { margin-top: 14px; line-height: 1.6; }
    .muted { color: var(--muted); }
  </style>
</head>
<body>
  <div class="page">
    <div class="toolbar">
      <div class="toolbar-left">
        <div class="badge">
          <span id="status-dot" class="dot"></span>
          <strong id="mode-label">IDLE</strong>
          <span id="status-text" class="muted">Chưa có agent gửi dữ liệu</span>
        </div>
        <input id="agent-id" value="edge-1" />
      </div>
      <div class="toolbar-right">
        <button id="pause-btn">Pause</button>
        <button id="points-btn">Ẩn điểm</button>
        <button id="reset-btn" class="danger">Reset</button>
      </div>
    </div>

    <div class="video-card">
      <div id="overlay"></div>
      <img id="stream" src="/video_feed?agent_id=edge-1" draggable="false" alt="stream" />
    </div>

    <div class="hud">
      <div class="card"><div class="muted">Agent</div><div id="agent-name" class="metric">edge-1</div></div>
      <div class="card"><div class="muted">Confidence</div><div id="confidence" class="metric">0%</div></div>
      <div class="card"><div class="muted">Tracked points</div><div id="points" class="metric">0</div></div>
      <div class="card"><div class="muted">Template match</div><div id="template-score" class="metric">0.00</div></div>
      <div class="card"><div class="muted">FPS</div><div id="fps" class="metric">0.0</div></div>
      <div class="card"><div class="muted">Kích thước frame</div><div id="frame-size" class="metric">0×0</div></div>
    </div>

    <div class="card helper">
      Kéo chuột trực tiếp trên video để chọn bbox. Web host chỉ gửi lệnh chọn/reset/pause xuống agent; phần tracking thực sự chạy trên máy nhúng.
    </div>
  </div>

<script>
const stream = document.getElementById('stream');
const overlay = document.getElementById('overlay');
const agentInput = document.getElementById('agent-id');
const agentName = document.getElementById('agent-name');
const modeLabel = document.getElementById('mode-label');
const statusText = document.getElementById('status-text');
const statusDot = document.getElementById('status-dot');
const confidenceEl = document.getElementById('confidence');
const pointsEl = document.getElementById('points');
const templateScoreEl = document.getElementById('template-score');
const fpsEl = document.getElementById('fps');
const frameSizeEl = document.getElementById('frame-size');
const pauseBtn = document.getElementById('pause-btn');
const pointsBtn = document.getElementById('points-btn');
const resetBtn = document.getElementById('reset-btn');

let startX = 0;
let startY = 0;
let isDragging = false;
let currentStatus = null;

function currentAgent() {
  return (agentInput.value || 'edge-1').trim() || 'edge-1';
}

function refreshStreamUrl() {
  const agent = encodeURIComponent(currentAgent());
  stream.src = `/video_feed?agent_id=${agent}&_=${Date.now()}`;
  agentName.textContent = currentAgent();
}

agentInput.addEventListener('change', refreshStreamUrl);
agentInput.addEventListener('blur', refreshStreamUrl);

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

stream.addEventListener('mousedown', function(ev) {
  const rect = stream.getBoundingClientRect();
  startX = clamp(ev.clientX - rect.left, 0, rect.width);
  startY = clamp(ev.clientY - rect.top, 0, rect.height);
  isDragging = true;
  overlay.style.left = startX + 'px';
  overlay.style.top = startY + 'px';
  overlay.style.width = '0px';
  overlay.style.height = '0px';
  overlay.style.display = 'block';
});

stream.addEventListener('mousemove', function(ev) {
  if (!isDragging) return;
  const rect = stream.getBoundingClientRect();
  const currentX = clamp(ev.clientX - rect.left, 0, rect.width);
  const currentY = clamp(ev.clientY - rect.top, 0, rect.height);
  const width = Math.abs(currentX - startX);
  const height = Math.abs(currentY - startY);
  overlay.style.width = width + 'px';
  overlay.style.height = height + 'px';
  overlay.style.left = Math.min(currentX, startX) + 'px';
  overlay.style.top = Math.min(currentY, startY) + 'px';
});

document.addEventListener('mouseup', async function(ev) {
  if (!isDragging) return;
  isDragging = false;
  overlay.style.display = 'none';

  const rect = stream.getBoundingClientRect();
  const endX = clamp(ev.clientX - rect.left, 0, rect.width);
  const endY = clamp(ev.clientY - rect.top, 0, rect.height);
  const rawW = Math.abs(endX - startX);
  const rawH = Math.abs(endY - startY);
  const rawX = Math.min(startX, endX);
  const rawY = Math.min(startY, endY);
  if (rawW < 6 || rawH < 6) return;

  const naturalW = (currentStatus && currentStatus.width) || stream.naturalWidth || rect.width;
  const naturalH = (currentStatus && currentStatus.height) || stream.naturalHeight || rect.height;
  const scaleX = naturalW / rect.width;
  const scaleY = naturalH / rect.height;

  await fetch('/api/ui/select', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      agent_id: currentAgent(),
      x: rawX * scaleX,
      y: rawY * scaleY,
      w: rawW * scaleX,
      h: rawH * scaleY,
    })
  });
});

pauseBtn.addEventListener('click', async () => {
  await fetch('/api/ui/pause', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ agent_id: currentAgent() })
  });
});

pointsBtn.addEventListener('click', async () => {
  await fetch('/api/ui/toggle_points', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ agent_id: currentAgent() })
  });
});

resetBtn.addEventListener('click', async () => {
  await fetch('/api/ui/reset', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ agent_id: currentAgent() })
  });
});

async function pollStatus() {
  try {
    const resp = await fetch(`/api/status?agent_id=${encodeURIComponent(currentAgent())}`);
    currentStatus = await resp.json();
    modeLabel.textContent = currentStatus.mode || 'IDLE';
    statusText.textContent = currentStatus.status_text || 'Chưa có dữ liệu';
    statusDot.className = 'dot ' + (currentStatus.mode || 'IDLE');
    confidenceEl.textContent = Math.round((currentStatus.confidence || 0) * 100) + '%';
    pointsEl.textContent = String(currentStatus.point_count || 0);
    templateScoreEl.textContent = Number(currentStatus.template_score || 0).toFixed(2);
    fpsEl.textContent = Number(currentStatus.stream_fps || 0).toFixed(1);
    frameSizeEl.textContent = `${currentStatus.width || 0}×${currentStatus.height || 0}`;
    pauseBtn.textContent = currentStatus.paused ? 'Resume' : 'Pause';
    pointsBtn.textContent = currentStatus.show_points ? 'Ẩn điểm' : 'Hiện điểm';
    agentName.textContent = currentAgent();
  } catch (_) {}
}

refreshStreamUrl();
pollStatus();
setInterval(pollStatus, 300);
</script>
</body>
</html>'''


def enqueue_command(agent_id: str, command_type: str, payload: Dict[str, Any] | None = None) -> Dict[str, Any]:
    global next_command_id
    payload = payload or {}
    with lock:
        command = {
            "id": next_command_id,
            "type": command_type,
            "payload": payload,
            "created_at": time.time(),
        }
        next_command_id += 1
        commands_by_agent[agent_id].append(command)
    return command


@app.route('/')
def index() -> str:
    return render_template_string(INDEX_HTML)


@app.route('/api/agent/upload', methods=['POST'])
def agent_upload() -> Response:
    agent_id = request.form.get('agent_id', 'edge-1').strip() or 'edge-1'
    status_json = request.form.get('status_json', '{}')
    width = int(float(request.form.get('width', '0') or '0'))
    height = int(float(request.form.get('height', '0') or '0'))
    try:
        status = json.loads(status_json)
    except json.JSONDecodeError:
        status = {}

    frame_bytes = None
    frame_file = request.files.get('frame')
    if frame_file is not None:
        frame_bytes = frame_file.read()

    with lock:
        record = records[agent_id]
        if frame_bytes:
            record.latest_frame = frame_bytes
            record.frame_seq += 1
        record.status = status
        record.width = width
        record.height = height
        record.last_seen = time.time()
        #Gửi dữ liệu về độ lệch tâm
        snapshot = AgentRecord(
            latest_frame=None,
            frame_seq=record.frame_seq,
            last_seen=record.last_seen,
            status=dict(record.status),
            width=record.width,
            height=record.height,
        )

    send_visual_packet(agent_id, snapshot)
    #Endd:\Downloads\rov_controller_pid.py
    return jsonify({"ok": True, "server_time": time.time()})


@app.route('/api/agent/commands')
def agent_commands() -> Response:
    agent_id = request.args.get('agent_id', 'edge-1').strip() or 'edge-1'
    after_id = int(request.args.get('after_id', '0') or '0')
    with lock:
        pending = [cmd for cmd in commands_by_agent.get(agent_id, []) if int(cmd['id']) > after_id]
    return jsonify({"commands": pending})


@app.route('/api/status')
def status() -> Response:
    agent_id = request.args.get('agent_id', 'edge-1').strip() or 'edge-1'
    with lock:
        record = records.get(agent_id)
        if record is None:
            return jsonify({
                "mode": "IDLE",
                "paused": False,
                "confidence": 0.0,
                "point_count": 0,
                "template_score": 0.0,
                "stream_fps": 0.0,
                "status_text": "Chưa có agent gửi dữ liệu",
                "show_points": True,
                "width": 0,
                "height": 0,
                "last_seen": 0.0,
            })
        data = dict(record.status or {})
        data['width'] = record.width
        data['height'] = record.height
        data['last_seen'] = record.last_seen
        if not data:
            data = {
                "mode": "IDLE",
                "paused": False,
                "confidence": 0.0,
                "point_count": 0,
                "template_score": 0.0,
                "stream_fps": 0.0,
                "status_text": "Agent đã kết nối nhưng chưa gửi trạng thái",
                "show_points": True,
                "width": record.width,
                "height": record.height,
                "last_seen": record.last_seen,
            }
        return jsonify(data)


@app.route('/video_feed')
def video_feed() -> Response:
    agent_id = request.args.get('agent_id', 'edge-1').strip() or 'edge-1'

    def generate():
        last_seq = -1
        while True:
            with lock:
                record = records.get(agent_id)
                frame = None if record is None else record.latest_frame
                seq = -1 if record is None else record.frame_seq
            if frame is None:
                time.sleep(0.1)
                continue
            if seq == last_seq:
                time.sleep(0.03)
                continue
            last_seq = seq
            yield (
                b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n'
                b'Content-Length: ' + str(len(frame)).encode() + b'\r\n\r\n' + frame + b'\r\n'
            )

    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/api/ui/select', methods=['POST'])
def ui_select() -> Response:
    data = request.get_json(force=True)
    agent_id = (data.get('agent_id') or 'edge-1').strip() or 'edge-1'
    enqueue_command(agent_id, 'select_bbox', {
        'x': float(data.get('x', 0.0)),
        'y': float(data.get('y', 0.0)),
        'w': float(data.get('w', 0.0)),
        'h': float(data.get('h', 0.0)),
    })
    return jsonify({"ok": True})


@app.route('/api/ui/reset', methods=['POST'])
def ui_reset() -> Response:
    data = request.get_json(force=True) if request.data else {}
    agent_id = (data.get('agent_id') or 'edge-1').strip() or 'edge-1'
    enqueue_command(agent_id, 'reset')
    return jsonify({"ok": True})


@app.route('/api/ui/pause', methods=['POST'])
def ui_pause() -> Response:
    data = request.get_json(force=True) if request.data else {}
    agent_id = (data.get('agent_id') or 'edge-1').strip() or 'edge-1'
    enqueue_command(agent_id, 'toggle_pause')
    return jsonify({"ok": True})


@app.route('/api/ui/toggle_points', methods=['POST'])
def ui_toggle_points() -> Response:
    data = request.get_json(force=True) if request.data else {}
    agent_id = (data.get('agent_id') or 'edge-1').strip() or 'edge-1'
    enqueue_command(agent_id, 'toggle_points')
    return jsonify({"ok": True})


@app.route('/api/ui/ping', methods=['GET'])
def ping() -> Response:
    return jsonify({"ok": True, "time": time.time()})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, threaded=True)
