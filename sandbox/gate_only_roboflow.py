#!/usr/bin/env python3
"""
GATE-ONLY controller pakai Roboflow workflow.

Modul Steering saja (tanpa Safety/BRAKE). Subscribe /camera/image_raw,
inference Roboflow workflow setiap N frame, pair orange_cone (kiri) +
blue_cone (kanan), hitung titik tengah gerbang, publish /cmd_vel.

CATATAN: Roboflow hosted API ~1s per call - loop kontrol jadi laggy
(~1 Hz). Cukup untuk demo, BUKAN untuk kontrol real-time. Untuk loop
30 Hz, lanjut Step 2 (train YOLO sendiri) lalu pakai solution
gate_runner.py dengan weights local.

Pre-req:
    pip install inference-sdk
    export ROBOFLOW_API_KEY="your_key"

Jalankan:
    python gate_only_roboflow.py

Visualisasi:
    ros2 run rqt_image_view rqt_image_view /minicv/debug

Stop mobil:
    Ctrl+C di terminal ini (auto-publish 0 cmd_vel di shutdown).
"""

import os
import sys
import time
import tempfile
from collections import Counter

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge
import cv2


# ===== Konfigurasi Roboflow =====
ROBOFLOW_URL = "https://serverless.roboflow.com"
WORKSPACE = "first-tg3el"
WORKFLOW = "general-segmentation-api-3"
CLASSES = "blue_cone,orange_cone"

GATE_LEFT_CLASSES = {'orange_cone'}
GATE_RIGHT_CLASSES = {'blue_cone'}

CLASS_COLORS = {
    'orange_cone': (0, 165, 255),
    'large_orange_cone': (0, 100, 200),
    'blue_cone': (255, 0, 0),
    'yellow_cone': (0, 255, 255),
    'unknown_cone': (128, 128, 128),
}

# ===== Konfigurasi kontrol =====
INFER_EVERY_N = 10        # inference tiap N frame (hemat API call)
KP = 0.005                # proportional gain (tune di sini)
LINEAR_X = 0.3            # m/s, konservatif untuk demo
ANGULAR_MAX = 0.523       # rad/s, batas controller ackermann


def _load_client():
    try:
        from inference_sdk import InferenceHTTPClient
    except ImportError:
        print("inference-sdk belum terinstall.", file=sys.stderr)
        print("Run: pip install inference-sdk", file=sys.stderr)
        sys.exit(1)

    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        print("ROBOFLOW_API_KEY env var tidak diset.", file=sys.stderr)
        sys.exit(1)

    return InferenceHTTPClient(api_url=ROBOFLOW_URL, api_key=api_key)


def _parse_predictions(result):
    """Roboflow workflow output bisa nested. Cari list of predictions."""
    if isinstance(result, list) and len(result) > 0:
        first = result[0]
        if isinstance(first, dict):
            for key in ('predictions', 'model_predictions', 'output'):
                if key in first:
                    val = first[key]
                    if isinstance(val, list):
                        return val
                    if isinstance(val, dict) and 'predictions' in val:
                        return val['predictions']
            for v in first.values():
                if isinstance(v, list):
                    return v
    elif isinstance(result, dict):
        for key in ('predictions', 'model_predictions', 'output'):
            if key in result:
                val = result[key]
                if isinstance(val, list):
                    return val
                if isinstance(val, dict) and 'predictions' in val:
                    return val['predictions']
    return []


def _bbox_xyxy(det):
    """Extract (x1, y1, x2, y2) dari prediction dict, atau None kalau gagal."""
    try:
        x, y = det['x'], det['y']
        w, h = det['width'], det['height']
        return (
            int(x - w / 2), int(y - h / 2),
            int(x + w / 2), int(y + h / 2),
        )
    except (KeyError, TypeError):
        try:
            return (
                int(det['x1']), int(det['y1']),
                int(det['x2']), int(det['y2']),
            )
        except (KeyError, TypeError):
            return None


class GateOnlyRoboflow(Node):
    def __init__(self):
        super().__init__('gate_only_roboflow')
        self.bridge = CvBridge()
        self.client = _load_client()
        self.frame_count = 0

        # State antar-frame
        self.last_predictions = []
        self.last_dt_ms = 0.0
        self.last_gate_cx = None
        self.last_orange = []
        self.last_blue = []

        # Pubs/subs
        img_qos = QoSProfile(depth=5)
        img_qos.reliability = ReliabilityPolicy.BEST_EFFORT
        self.sub = self.create_subscription(
            Image, '/camera/image_raw', self.on_image, img_qos
        )

        # cmd_vel_relay subscribe dengan TRANSIENT_LOCAL, jadi publisher harus match.
        cmd_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.pub_cmd = self.create_publisher(Twist, '/cmd_vel', cmd_qos)
        self.pub_debug = self.create_publisher(Image, '/minicv/debug', 5)

        self.get_logger().info(
            f'GATE-ONLY controller started.'
            f' KP={KP} LINEAR_X={LINEAR_X} INFER_EVERY_N={INFER_EVERY_N}'
        )

    def on_image(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception as e:
            self.get_logger().warn(f'cv_bridge fail: {e}')
            return

        self.frame_count += 1
        h, w = frame.shape[:2]

        # ===== Inference tiap N frame =====
        if self.frame_count % INFER_EVERY_N == 0:
            with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
                cv2.imwrite(f.name, frame)
                tmp_path = f.name

            predictions = []
            dt_ms = 0.0
            try:
                t0 = time.time()
                result = self.client.run_workflow(
                    workspace_name=WORKSPACE,
                    workflow_id=WORKFLOW,
                    images={"image": tmp_path},
                    parameters={"classes": CLASSES},
                    use_cache=True,
                )
                dt_ms = (time.time() - t0) * 1000
                predictions = _parse_predictions(result)
            except Exception as e:
                self.get_logger().warn(f'Roboflow call gagal: {e}')
            finally:
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

            self.last_predictions = predictions
            self.last_dt_ms = dt_ms

            # Split per kelas
            self.last_orange = []
            self.last_blue = []
            for det in predictions:
                cls = det.get('class', 'unknown')
                bb = _bbox_xyxy(det)
                if bb is None:
                    continue
                if cls in GATE_LEFT_CLASSES:
                    self.last_orange.append(bb)
                elif cls in GATE_RIGHT_CLASSES:
                    self.last_blue.append(bb)

            class_counts = Counter(d.get('class', '?') for d in predictions)
            self.get_logger().info(
                f'frame={self.frame_count} '
                f'L={len(self.last_orange)} R={len(self.last_blue)} '
                f'classes={dict(class_counts)} infer={dt_ms:.0f}ms'
            )

        # ===== Steering layer (jalan TIAP frame pakai cached detections) =====
        lin_x, ang_z = self._steering_layer(self.last_orange, self.last_blue, w)

        cmd = Twist()
        cmd.linear.x = float(lin_x)
        cmd.angular.z = float(ang_z)
        self.pub_cmd.publish(cmd)

        # ===== Debug visualization =====
        self._publish_debug(frame, w, h)

    def _steering_layer(self, orange_bboxes, blue_bboxes, frame_w):
        """Pair gerbang terdepan: orange max y2 + blue max y2."""
        if not orange_bboxes or not blue_bboxes:
            self.last_gate_cx = None
            # Salah satu sisi tidak terlihat: STOP supaya aman, bukan ngebut tanpa pair.
            return 0.0, 0.0

        orange_chosen = max(orange_bboxes, key=lambda c: c[3])
        blue_chosen = max(blue_bboxes, key=lambda c: c[3])

        orange_cx = (orange_chosen[0] + orange_chosen[2]) / 2.0
        blue_cx = (blue_chosen[0] + blue_chosen[2]) / 2.0
        gate_cx = (orange_cx + blue_cx) / 2.0
        self.last_gate_cx = gate_cx

        error = gate_cx - (frame_w / 2.0)
        angular_z = -KP * error
        angular_z = max(-ANGULAR_MAX, min(ANGULAR_MAX, angular_z))
        return LINEAR_X, angular_z

    def _publish_debug(self, frame, w, h):
        debug = frame.copy()

        # Render semua predictions dengan warna sesuai kelas
        for det in self.last_predictions:
            cls = det.get('class', 'unknown')
            conf = det.get('confidence', 0.0)
            bb = _bbox_xyxy(det)
            if bb is None:
                continue
            color = CLASS_COLORS.get(cls, (180, 180, 180))
            cv2.rectangle(debug, (bb[0], bb[1]), (bb[2], bb[3]), color, 2)
            cv2.putText(debug, f'{cls} {conf:.2f}',
                        (bb[0], max(0, bb[1] - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # Garis tengah frame (target gate_cx)
        cv2.line(debug, (w // 2, 0), (w // 2, h), (255, 255, 255), 1)

        # Titik gate_cx kalau ada
        if self.last_gate_cx is not None:
            cv2.circle(debug, (int(self.last_gate_cx), h - 30),
                       8, (0, 0, 255), -1)
            cv2.line(debug, (w // 2, h - 30),
                     (int(self.last_gate_cx), h - 30), (0, 0, 255), 2)

        # Banner status
        if self.last_gate_cx is None:
            status, color = 'NO GATE - STOP', (0, 0, 255)
        else:
            err = self.last_gate_cx - w / 2
            status = f'GATE OK err={err:+.0f}px'
            color = (0, 255, 0)
        cv2.putText(debug, status, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(debug, f'infer {self.last_dt_ms:.0f}ms',
                    (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        self.pub_debug.publish(self.bridge.cv2_to_imgmsg(debug, 'bgr8'))

    def stop(self):
        """Publish 0 cmd_vel sebagai safety di shutdown."""
        cmd = Twist()
        self.pub_cmd.publish(cmd)


def main():
    rclpy.init()
    node = GateOnlyRoboflow()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        time.sleep(0.1)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
