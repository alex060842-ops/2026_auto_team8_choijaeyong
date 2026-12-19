#!/usr/bin/env python3
"""Click four floor marks on a FLIR frame and save lane-following calibration."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import sys
from threading import Thread
from urllib.parse import urlsplit

from camera_lane_node import (
    ROOT, GroundPlane, CvBridge, QoSProfile, ReliabilityPolicy, RosImage,
    cv2, decode_image, np, rclpy,
)
from rclpy.executors import ExternalShutdownException
from rclpy.signals import SignalHandlerOptions


DEFAULT_CONFIG = ROOT / 'camera_lane_calibration.json'
FIELDS = (
    ('near', '가까운 점까지 전방 거리'),
    ('far', '먼 점까지 전방 거리'),
    ('left', '왼쪽 점의 횡방향 거리'),
    ('right', '오른쪽 점의 횡방향 거리'),
    ('lane_width', '두 테이프 중심 사이 거리'),
    ('lookahead', '조향 목표 전방 거리'),
)


def build_calibration(pixels, size, measurements):
    if len(pixels) != 4:
        raise ValueError('영상에서 바닥 점 네 개를 찍으세요.')
    near, far, left, right, lane_width, lookahead = (
        float(measurements[key]) for key, _ in FIELDS
    )
    if not 0 < near < lookahead < far <= 10 or not 0.3 <= lookahead <= 2:
        raise ValueError('전방 거리는 0 < 가까운 점 < 조향 목표 < 먼 점이어야 합니다. 조향 목표 범위는 0.3~2 m입니다.')
    if not -10 <= right < left <= 10:
        raise ValueError('왼쪽 점의 횡방향 거리는 오른쪽 점보다 커야 합니다.')
    if not 0.35 <= lane_width <= 5:
        raise ValueError('테이프 중심 간 거리는 0.35~5 m 범위여야 합니다.')

    floor = ((near, left), (near, right), (far, right), (far, left))
    points = [value for pixel, xy in zip(pixels, floor) for value in (*pixel, *xy)]
    GroundPlane(points, size, lane_width, lookahead)
    return {
        'calibration': points,
        'image_size': list(size),
        'lane_width': lane_width,
        'lookahead': lookahead,
        'measurements': {key: float(measurements[key]) for key, _ in FIELDS},
    }


def launch_node(args, ros_args=()):
    with args.config.open(encoding='utf-8') as file:
        config = json.load(file)
    points = config['calibration']
    size = config['image_size']
    width = config['lane_width']
    lookahead = config['lookahead']
    GroundPlane(points, size, width, lookahead)
    command = [
        sys.executable, str(ROOT / 'camera_lane_node.py'),
        '--device', args.device, '--speed', str(args.speed),
        '--stop-distance', str(args.stop_distance),
        '--image-size', *map(str, size), '--calibration', *map(str, points),
        '--lane-width', str(width), '--lookahead', str(lookahead),
    ]
    if args.drive:
        command.append('--drive')
    if args.ignore_lidar:
        command.append('--ignore-lidar')
    command.extend(ros_args)
    os.execv(sys.executable, command)


PAGE = r"""<!doctype html>
<html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>F1TENTH 카메라 바닥 보정</title>
<style>
:root{color-scheme:dark;--bg:#101820;--panel:#1a2633;--text:#edf4fc;--muted:#afc2d5;--accent:#5ce4bf}
*{box-sizing:border-box}
[hidden]{display:none!important}
body{margin:0;background:var(--bg);color:var(--text);font:15px system-ui,sans-serif}
main{max-width:1510px;margin:auto;padding:22px;display:grid;grid-template-columns:minmax(0,1fr) 330px;gap:18px;align-items:start}
section,aside{border:1px solid #344657;border-radius:12px;background:var(--panel);overflow:hidden}
aside{padding:18px}h1{font-size:21px;margin:0 0 8px}p{color:var(--muted);line-height:1.5;margin:6px 0}
.visual{background:#080d14;display:grid;aspect-ratio:1.6;place-items:center;overflow:hidden}
canvas{display:block;width:100%;height:auto;cursor:crosshair}
.toolbar{display:flex;align-items:center;gap:7px;flex-wrap:wrap;padding:10px}
button{font:inherit;color:var(--text);background:#283e53;border:1px solid #45617b;border-radius:7px;padding:7px 10px;cursor:pointer}
button:hover{background:#345571}button:disabled{opacity:.45;cursor:default}
.primary{background:var(--accent);color:#102322;border-color:transparent;width:100%;margin-top:10px;font-weight:700}
.primary:hover{background:#91f6db}
li{padding:2px 0;color:var(--muted)}li.active{color:var(--text);font-weight:700}li.done{color:var(--accent)}
label{display:grid;grid-template-columns:1fr 83px;gap:6px;align-items:center;margin:6px 0}
input{min-width:0;padding:5px 7px;border-radius:6px;background:#0d1823;color:var(--text);border:1px solid #4e647b;font:inherit}
#status{min-height:48px;overflow-wrap:anywhere}
@media(max-width:800px){main{grid-template-columns:1fr;padding:10px}}
</style>
<main>
<section aria-label="FLIR 프레임">
<div class="visual"><p id="waiting">FLIR 프레임을 기다리는 중입니다.</p><canvas id="frame" hidden></canvas></div>
<div class="toolbar">
<button id="refresh" type="button">새 프레임</button>
<button id="undo" type="button" disabled>마지막 점 취소</button>
<button id="reset" type="button" disabled>점 모두 지우기</button>
<span id="resolution"></span>
</div>
</section>
<aside>
<h1>카메라 바닥 보정</h1>
<p>테이프 양쪽 바깥에 바닥 표시를 두고, 화면에서 순서대로 찍으세요.</p>
<ol id="steps"></ol>
<p>뒤차축 중앙 기준 거리(m)를 입력하세요. 왼쪽은 양수, 오른쪽은 음수입니다.</p>
<form id="form">
<label>가까운 점 전방 거리<input name="near" type="number" step="any" required></label>
<label>먼 점 전방 거리<input name="far" type="number" step="any" required></label>
<label>왼쪽 점 횡방향 거리<input name="left" type="number" step="any" required></label>
<label>오른쪽 점 횡방향 거리<input name="right" type="number" step="any" required></label>
<label>테이프 중심 간 거리<input name="lane_width" type="number" step="any" required></label>
<label>조향 목표 전방 거리<input name="lookahead" type="number" step="any" value="0.65" required></label>
<button class="primary" id="save" disabled>보정 저장</button>
</form>
<p id="status" role="status">FLIR를 켜면 프레임이 표시됩니다.</p>
</aside>
</main>
<script>
const names = ['가까운 왼쪽', '가까운 오른쪽', '먼 오른쪽', '먼 왼쪽'];
const canvas = document.querySelector('#frame'), context = canvas.getContext('2d');
const steps = document.querySelector('#steps'), form = document.querySelector('#form');
const status = document.querySelector('#status'), waiting = document.querySelector('#waiting');
const undo = document.querySelector('#undo'), reset = document.querySelector('#reset');
const save = document.querySelector('#save'), refresh = document.querySelector('#refresh');
let frame, points = [];
function draw() {
  steps.replaceChildren(...names.map((name, i) => {
    const li = document.createElement('li');
    li.textContent = points[i] ? name + '  (' + points[i].join(', ') + ')' : name;
    li.className = points[i] ? 'done' : (i === points.length ? 'active' : '');
    return li;
  }));
  undo.disabled = reset.disabled = !points.length;
  save.disabled = points.length !== 4;
  if (!frame) return;
  context.drawImage(frame, 0, 0);
  if (!points.length) return;
  const radius = Math.max(10, canvas.width / 110);
  context.strokeStyle = context.fillStyle = '#5ce4bf';
  context.lineWidth = radius / 4;
  context.beginPath();
  points.forEach(([x,y], i) => i ? context.lineTo(x,y) : context.moveTo(x,y));
  if (points.length === 4) context.closePath();
  context.stroke();
  points.forEach(([x,y], i) => {
    context.fillStyle = '#5ce4bf';
    context.beginPath();
    context.arc(x,y,radius,0,2*Math.PI);
    context.fill();
    context.fillStyle = '#102322';
    context.font = 'bold ' + Math.round(radius * 1.2) + 'px system-ui';
    context.textAlign = 'center';
    context.textBaseline = 'middle';
    context.fillText(i + 1, x, y);
  });
}
async function capture(initial = false) {
  refresh.disabled = true;
  try {
    const response = await fetch('/frame?t=' + Date.now(), {cache:'no-store'});
    if (!response.ok) throw new Error(await response.text());
    const url = URL.createObjectURL(await response.blob());
    try {
      const image = new Image();
      image.src = url;
      await image.decode();
      frame = image;
    } finally { URL.revokeObjectURL(url); }
    points = [];
    [canvas.width, canvas.height] = [frame.naturalWidth, frame.naturalHeight];
    canvas.parentElement.style.aspectRatio = canvas.width + '/' + canvas.height;
    canvas.hidden = false;
    waiting.hidden = true;
    document.querySelector('#resolution').textContent = canvas.width + ' × ' + canvas.height;
    status.textContent = '가까운 왼쪽 점부터 클릭하세요.';
    if (initial) await restore();
    draw();
  } catch (error) {
    status.textContent = error.message;
    if (!frame) setTimeout(() => capture(initial), 1500);
  } finally { refresh.disabled = false; }
}
async function restore() {
  try {
    const saved = await (await fetch('/calibration')).json();
    if (!saved) return;
    for (const [key, value] of Object.entries(saved.measurements || {})) {
      if (form.elements.namedItem(key)) form.elements.namedItem(key).value = value;
    }
    if (saved.image_size[0] === canvas.width && saved.image_size[1] === canvas.height) {
      points = [0,4,8,12].map(i => saved.calibration.slice(i,i+2));
      status.textContent = '저장된 점을 불러왔습니다. 장착 위치가 바뀌었다면 다시 찍으세요.';
    }
  } catch (error) {
    status.textContent = '기존 보정값을 읽지 못했습니다. 새 점을 선택할 수 있습니다.';
  }
}
canvas.addEventListener('click', event => {
  if (!frame || points.length === 4) return;
  const box = canvas.getBoundingClientRect();
  points.push([
    Math.min(canvas.width - 1, Math.round((event.clientX - box.left) * canvas.width / box.width)),
    Math.min(canvas.height - 1, Math.round((event.clientY - box.top) * canvas.height / box.height))
  ]);
  status.textContent = points.length === 4 ? '실측값을 입력하고 보정 저장을 누르세요.' : points.length + '/4점 선택';
  draw();
});
function undoPoint() { points.pop(); status.textContent = points.length + '/4점 선택'; draw(); }
canvas.addEventListener('contextmenu', event => { event.preventDefault(); undoPoint(); });
undo.onclick = undoPoint;
reset.onclick = () => { points = []; status.textContent = '가까운 왼쪽 점부터 다시 찍으세요.'; draw(); };
refresh.onclick = () => capture();
form.addEventListener('submit', async event => {
  event.preventDefault();
  save.disabled = true;
  try {
    const response = await fetch('/calibration', {
      method:'POST', headers:{'Content-Type':'application/json','X-Calibration-Session':'__TOKEN__'},
      body:JSON.stringify({pixels:points, size:[canvas.width,canvas.height],
                          measurements:Object.fromEntries(new FormData(form))})
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    status.textContent = '저장 완료 · ' + data.path;
  } catch (error) {
    status.textContent = '저장 실패 · ' + error.message;
  } finally { save.disabled = points.length !== 4; }
});
draw();
capture(true);
</script></html>"""


class CameraFrames:
    def __init__(self, image_path):
        self.node = self.thread = self.message = self.image = None
        if image_path:
            self.image = cv2.imread(str(image_path))
            if self.image is None:
                raise ValueError(f'Cannot open {image_path}')
            return
        rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
        self.node = rclpy.create_node('camera_lane_calibration')
        self.bridge = CvBridge()
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.node.create_subscription(RosImage, '/flir_camera/image_raw', self.receive, qos)
        self.thread = Thread(target=self.spin, daemon=True)
        self.thread.start()

    def spin(self):
        try:
            rclpy.spin(self.node)
        except ExternalShutdownException:
            pass

    def receive(self, message):
        self.message = message

    def snapshot(self):
        if self.image is not None:
            return self.image
        message = self.message
        if message is None:
            raise ValueError('FLIR 프레임이 없습니다. 카메라 노드를 확인하세요.')
        return decode_image(self.bridge, message)

    def close(self):
        if self.node:
            rclpy.try_shutdown()
            self.thread.join(timeout=2)
            self.node.destroy_node()


def serve(args):
    frames = CameraFrames(args.image)
    token = secrets.token_urlsafe()
    config_path = args.config.resolve()

    class Handler(BaseHTTPRequestHandler):
        def respond(self, code, content, content_type='text/plain; charset=utf-8'):
            self.send_response(code)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(content)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Frame-Options', 'DENY')
            self.end_headers()
            self.wfile.write(content)

        def json_response(self, code, document):
            self.respond(code, json.dumps(document, ensure_ascii=False).encode(), 'application/json; charset=utf-8')

        def local_host(self):
            return self.headers.get('Host', '').split(':', 1)[0] in ('localhost', '127.0.0.1')

        def do_GET(self):
            if not self.local_host():
                self.respond(403, b'Use a localhost SSH port forward.')
                return
            route = urlsplit(self.path).path
            if route == '/':
                self.respond(200, PAGE.replace('__TOKEN__', token).encode(), 'text/html; charset=utf-8')
            elif route == '/frame':
                try:
                    image = frames.snapshot()
                    ok, data = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 94])
                    if not ok:
                        raise ValueError('JPEG encoding failed.')
                except Exception as error:
                    self.respond(503, str(error).encode())
                    return
                self.respond(200, data.tobytes(), 'image/jpeg')
            elif route == '/calibration':
                try:
                    data = json.loads(config_path.read_text(encoding='utf-8')) if config_path.is_file() else None
                    self.json_response(200, data)
                except (OSError, ValueError) as error:
                    self.json_response(422, {'error': str(error)})
            else:
                self.respond(404, b'Not found')

        def do_POST(self):
            if (not self.local_host() or self.path != '/calibration'
                    or self.headers.get('X-Calibration-Session') != token
                    or self.headers.get_content_type() != 'application/json'):
                self.json_response(403, {'error': '보정 화면을 새로고침한 뒤 다시 저장하세요.'})
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 4096:
                    raise ValueError('Invalid calibration request size.')
                request = json.loads(self.rfile.read(length))
                width, height = request['size']
                if not isinstance(width, int) or not isinstance(height, int) or min(width, height) <= 0:
                    raise ValueError('Invalid frame size.')
                config = build_calibration(request['pixels'], (width, height), request['measurements'])
                config_path.parent.mkdir(parents=True, exist_ok=True)
                # A unique temporary file keeps concurrent reads and saves atomic.
                temporary = config_path.with_suffix(f'.{secrets.token_hex(6)}.tmp')
                temporary.write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
                temporary.replace(config_path)
            except (KeyError, TypeError, ValueError, OSError, np.linalg.LinAlgError, cv2.error) as error:
                self.json_response(422, {'error': str(error)})
                return
            print(f'Calibration saved: {config_path}', flush=True)
            self.json_response(200, {'path': str(config_path)})

    try:
        with ThreadingHTTPServer(('127.0.0.1', args.port), Handler) as server:
            print(f'Calibration GUI: http://127.0.0.1:{server.server_port}/', flush=True)
            print('Forward this port over SSH to open the GUI on your own computer.', flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        frames.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument('--image', type=Path, help='Calibrate with a saved FLIR image')
    choice.add_argument('--run', action='store_true', help='Run the lane node with the saved calibration')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--drive', action='store_true', help='Enable /drive when used with --run')
    parser.add_argument('--ignore-lidar', action='store_true',
                        help='Track camera lanes without the LiDAR stop check when used with --run')
    parser.add_argument('--speed', type=float, default=0.25)
    parser.add_argument('--stop-distance', type=float, default=0.65,
                        help='Forward obstacle stop distance from LiDAR in m')
    parser.add_argument('--device', choices=('auto', 'cuda', 'cpu'), default='cuda')
    ros_start = sys.argv.index('--ros-args') if '--ros-args' in sys.argv else len(sys.argv)
    args = parser.parse_args(sys.argv[1:ros_start])
    if args.drive and not args.run:
        parser.error('--drive requires --run')
    try:
        if args.run:
            launch_node(args, sys.argv[ros_start:])
        else:
            serve(args)
    except (OSError, TypeError, ValueError, KeyError, np.linalg.LinAlgError, cv2.error) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
