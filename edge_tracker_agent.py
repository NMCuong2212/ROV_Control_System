from __future__ import annotations

import argparse
import json
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import cv2
import requests

from tracker_core import OpticalFlowTracker


@dataclass
class SharedState:
    jpeg_bytes: Optional[bytes] = None
    status: Dict[str, Any] = field(default_factory=dict)
    width: int = 0
    height: int = 0
    frame_seq: int = 0
    last_command_id: int = 0


class EdgeTrackerAgent:
    def __init__(
        self,
        server_url: str,
        agent_id: str = 'edge-1',
        camera_index: int = 0,
        width: int = 1280,
        height: int = 720,
        camera_fps: int = 30,
        upload_fps: float = 10.0,
        jpeg_quality: int = 80,
    ) -> None:
        self.server_url = server_url.rstrip('/')
        self.agent_id = agent_id
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.camera_fps = camera_fps
        self.upload_fps = max(1.0, upload_fps)
        self.jpeg_quality = max(30, min(95, jpeg_quality))

        self.tracker = OpticalFlowTracker()
        self.shared = SharedState()
        self.shared_lock = threading.Lock()
        self.command_queue: queue.Queue[Dict[str, Any]] = queue.Queue()
        self.stop_event = threading.Event()

    def run(self) -> None:
        worker = threading.Thread(target=self.network_worker, daemon=True)
        worker.start()
        self.capture_loop()

    def network_worker(self) -> None:
        session = requests.Session()
        last_uploaded_seq = -1
        upload_interval = 1.0 / self.upload_fps
        next_upload_ts = 0.0

        while not self.stop_event.is_set():
            now = time.time()
            if now >= next_upload_ts:
                self.upload_latest(session, last_uploaded_seq)
                with self.shared_lock:
                    last_uploaded_seq = self.shared.frame_seq
                next_upload_ts = now + upload_interval

            self.poll_commands(session)
            time.sleep(0.03)

    def upload_latest(self, session: requests.Session, last_uploaded_seq: int) -> None:
        with self.shared_lock:
            seq = self.shared.frame_seq
            jpeg_bytes = self.shared.jpeg_bytes
            status = dict(self.shared.status)
            width = self.shared.width
            height = self.shared.height

        if jpeg_bytes is None or seq == last_uploaded_seq:
            return

        try:
            response = session.post(
                f'{self.server_url}/api/agent/upload',
                data={
                    'agent_id': self.agent_id,
                    'status_json': json.dumps(status),
                    'width': str(width),
                    'height': str(height),
                },
                files={
                    'frame': ('frame.jpg', jpeg_bytes, 'image/jpeg'),
                },
                timeout=(0.5, 1.2),
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            print(f'[WARN] Upload failed: {exc}')

    def poll_commands(self, session: requests.Session) -> None:
        with self.shared_lock:
            after_id = self.shared.last_command_id
        try:
            response = session.get(
                f'{self.server_url}/api/agent/commands',
                params={'agent_id': self.agent_id, 'after_id': after_id},
                timeout=(0.5, 1.0),
            )
            response.raise_for_status()
            payload = response.json()
            commands: List[Dict[str, Any]] = payload.get('commands', [])
            if not commands:
                return
            max_id = after_id
            for cmd in commands:
                self.command_queue.put(cmd)
                max_id = max(max_id, int(cmd.get('id', 0)))
            with self.shared_lock:
                self.shared.last_command_id = max_id
        except requests.RequestException:
            return
        except ValueError:
            return

    def apply_pending_commands(self, latest_frame) -> None:
        while True:
            try:
                cmd = self.command_queue.get_nowait()
            except queue.Empty:
                break

            cmd_type = cmd.get('type')
            payload = cmd.get('payload', {}) or {}
            if cmd_type == 'select_bbox':
                ok = self.tracker.select_bbox(
                    latest_frame,
                    float(payload.get('x', 0.0)),
                    float(payload.get('y', 0.0)),
                    float(payload.get('w', 0.0)),
                    float(payload.get('h', 0.0)),
                )
                if not ok:
                    self.tracker.state.status_text = 'Lệnh chọn bbox không hợp lệ hoặc chưa có frame tốt'
                    self.tracker.state.mode = 'IDLE'
            elif cmd_type == 'reset':
                self.tracker.reset()
            elif cmd_type == 'toggle_pause':
                self.tracker.toggle_pause()
            elif cmd_type == 'toggle_points':
                self.tracker.toggle_show_points()

    def capture_loop(self) -> None:
        cap = cv2.VideoCapture(self.camera_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.camera_fps)

        if not cap.isOpened():
            raise RuntimeError(f'Cannot open camera index {self.camera_index}')

        print(f'[INFO] Edge agent {self.agent_id} connected to {self.server_url}')
        print(f'[INFO] Camera index={self.camera_index}, target={self.width}x{self.height}@{self.camera_fps}')

        try:
            while not self.stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.03)
                    continue

                self.apply_pending_commands(frame)
                annotated_frame, status = self.tracker.process_frame(frame, annotate=True)
                encode_ok, buffer = cv2.imencode(
                    '.jpg',
                    annotated_frame,
                    [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
                )
                if not encode_ok:
                    continue

                with self.shared_lock:
                    self.shared.jpeg_bytes = buffer.tobytes()
                    self.shared.status = status
                    self.shared.width = int(annotated_frame.shape[1])
                    self.shared.height = int(annotated_frame.shape[0])
                    self.shared.frame_seq += 1
        except KeyboardInterrupt:
            pass
        finally:
            self.stop_event.set()
            cap.release()
            print('[INFO] Camera released.')


def main() -> None:
    parser = argparse.ArgumentParser(description='Edge optical-flow tracker agent')
    parser.add_argument('--server', default='http://127.0.0.1:5000', help='Host web server URL')
    parser.add_argument('--agent-id', default='edge-1', help='Agent identifier')
    parser.add_argument('--camera', type=int, default=0, help='Camera index')
    parser.add_argument('--width', type=int, default=1280, help='Capture width')
    parser.add_argument('--height', type=int, default=720, help='Capture height')
    parser.add_argument('--camera-fps', type=int, default=30, help='Camera FPS hint')
    parser.add_argument('--upload-fps', type=float, default=10.0, help='JPEG upload FPS')
    parser.add_argument('--jpeg-quality', type=int, default=80, help='JPEG quality 30-95')
    args = parser.parse_args()

    agent = EdgeTrackerAgent(
        server_url=args.server,
        agent_id=args.agent_id,
        camera_index=args.camera,
        width=args.width,
        height=args.height,
        camera_fps=args.camera_fps,
        upload_fps=args.upload_fps,
        jpeg_quality=args.jpeg_quality,
    )
    agent.run()


if __name__ == '__main__':
    main()
