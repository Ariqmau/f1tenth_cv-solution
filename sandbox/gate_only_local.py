#!/usr/bin/env python3
"""
GATE-ONLY controller pakai YOLO LOCAL (Ultralytics).

Sama dengan gate_only_roboflow.py, TAPI inference local pakai .pt weights
Ultralytics. ~5-10x lebih cepat dari Roboflow hosted (~50-100 ms vs ~1000 ms).

Modul Steering saja (tanpa Safety/BRAKE). Subscribe /camera/image_raw,
inference YOLO setiap N frame, pair orange (kiri) + blue (kanan), hitung
titik tengah gerbang, publish /cmd_vel.

Pre-req:
    pip install ultralytics
    Download .pt weights dari Roboflow (atau train sendiri di Step 2).
    Letakkan misalnya di ~/dev/models/cone_3class.pt

Jalankan:
    python gate_only_local.py /path/to/best.pt

Visualisasi:
    ros2 run rqt_image_view rqt_image_view /minicv/debug

Stop:
    Ctrl+C (auto-publish 0 cmd_vel di shutdown).
"""

import os
import sys
import time
from collections import Counter

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge
import cv2


# ===== Class mapping =====
# Dataset cone-detector-zruok punya 5 kelas. Kita pakai 3 untuk gate logic.
GATE_LEFT_CLASSES = {'orange_cone', 'large_orange_cone'}
GATE_RIGHT_CLASSES = {'blue_cone'}
OBSTACLE_CLASSES = {'yellow_cone'}

CLASS_COLORS = {
    'orange_cone': (0, 165, 255),
    'large_orange_cone': (0, 100, 200),
    'blue_cone': (255, 0, 0),
    'yellow_cone': (0, 255, 255),
    'unknown_cone': (128, 128, 128),
}

# ===== Konfigurasi kontrol =====
INFER_EVERY_N = 3         # local inference cepat, bisa lebih sering
CONF_THRESHOLD = 0.3      # confidence minimum
KP = 0.005                # proportional gain
LINEAR_X = 0.3            # m/s, konservatif untuk demo
ANGULAR_MAX = 0.523       # rad/s, batas controller ackermann


def _load_model(weights_path):
    try:
        from ultralytics import YOLO
    except ImportError:
        print("ultralytics belum terinstall.", file=sys.stderr)
        print("Run: pip install ultralytics", file=sys.stderr)
        sys.exit(1)

    if not os.path.exists(weights_path):
        print(f"Weights tidak ditemukan: {weights_path}", file=sys.stderr)
        sys.exit(1)

    model = YOLO(weights_path)
    print(f"Loaded YOLO: {weights_path}")
    print(f"Classes: {model.names}")
    return model


class GateOnlyLocal(Node):
    def __init__(self, weights_path):
        super().__init__('gate_only_local')
        self.bridge = CvBridge()
        self.model = _load_model(weights_path)
        self.frame_count = 0

        # State antar-frame
        self.last_detections = []  # list of (cls_name, x1, y1, x2, y2, conf)
        self.last_dt_ms = 0.0
        self.last_gate_cx = None

        img_qos = QoSProfile(depth=5)
        img_qos.reliability = ReliabilityPolicy.BEST_EFFORT
        self.sub = self.create_subscription(
            Image, '/camera/image_raw', self.on_image, img_qos
        )

        cmd_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.pub_cmd = self.create_publisher(Twist, '/cmd_vel', cmd_qos)
        self.pub_debug = self.create_publisher(Image, '/minicv/debug', 5)

        self.get_logger().info(
            f'GATE-ONLY LOCAL controller started.'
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

        # ===== Inference local tiap N frame =====
        if self.frame_count % INFER_EVERY_N == 0:
            t0 = time.time()
            results = self.model(frame, conf=CONF_THRESHOLD, verbose=False)
            self.last_dt_ms = (time.time() - t0) * 1000

            detections = []
            for r in results:
                if r.boxes is None:
                    continue
                for box in r.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    cls_name = self.model.names[int(box.cls[0].item())]
                    conf = float(box.conf[0].item())
                    detections.append((cls_name, x1, y1, x2, y2, conf))
            self.last_detections = detections

            class_counts = Counter(d[0] for d in detections)
            self.get_logger().info(
                f'frame={self.frame_count} det={len(detections)} '
                f'classes={dict(class_counts)} '
                f'infer={self.last_dt_ms:.0f}ms'
            )

        # ===== Steering layer (tiap frame pakai cached detections) =====
        orange_bbs = [(d[1], d[2], d[3], d[4]) for d in self.last_detections
                      if d[0] in GATE_LEFT_CLASSES]
        blue_bbs = [(d[1], d[2], d[3], d[4]) for d in self.last_detections
                    if d[0] in GATE_RIGHT_CLASSES]

        lin_x, ang_z = self._steering_layer(orange_bbs, blue_bbs, w)

        cmd = Twist()
        cmd.linear.x = float(lin_x)
        cmd.angular.z = float(ang_z)
        self.pub_cmd.publish(cmd)

        self._publish_debug(frame, w, h)

    def _steering_layer(self, orange_bboxes, blue_bboxes, frame_w):
        """Pair gerbang terdepan: orange max y2 + blue max y2."""
        if not orange_bboxes or not blue_bboxes:
            self.last_gate_cx = None
            return 0.0, 0.0

        # Sort by y_bottom (y2) desc - cone terdekat punya y2 paling besar.
        # Gerbang yang sama punya y2 mirip karena di jarak yang sama dari mobil.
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

        for cls_name, x1, y1, x2, y2, conf in self.last_detections:
            color = CLASS_COLORS.get(cls_name, (180, 180, 180))
            cv2.rectangle(debug, (x1, y1), (x2, y2), color, 2)
            cv2.putText(debug, f'{cls_name} {conf:.2f}',
                        (x1, max(0, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # Garis tengah frame
        cv2.line(debug, (w // 2, 0), (w // 2, h), (255, 255, 255), 1)

        if self.last_gate_cx is not None:
            cv2.circle(debug, (int(self.last_gate_cx), h - 30),
                       8, (0, 0, 255), -1)
            cv2.line(debug, (w // 2, h - 30),
                     (int(self.last_gate_cx), h - 30), (0, 0, 255), 2)

        # Banner
        if self.last_gate_cx is None:
            status, color = 'NO GATE - STOP', (0, 0, 255)
        else:
            err = self.last_gate_cx - w / 2
            status = f'GATE OK err={err:+.0f}px'
            color = (0, 255, 0)
        cv2.putText(debug, status, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(debug, f'infer {self.last_dt_ms:.0f}ms',
                    (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (200, 200, 200), 1)

        self.pub_debug.publish(self.bridge.cv2_to_imgmsg(debug, 'bgr8'))

    def stop(self):
        cmd = Twist()
        self.pub_cmd.publish(cmd)


def main():
    if len(sys.argv) < 2:
        print("Usage: python gate_only_local.py /path/to/best.pt", file=sys.stderr)
        sys.exit(1)

    weights_path = sys.argv[1]

    rclpy.init()
    node = GateOnlyLocal(weights_path)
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
