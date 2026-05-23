#!/usr/bin/env python3
"""
MINI-AUTONOMY controller pakai YOLO LOCAL.

Gabungan dua modul:
- Steering: pair orange (kiri) + blue (kanan), arahkan ke titik tengah gerbang.
- Safety/Brake: kalau yellow cone (obstacle) cukup dekat, brake total.

Prinsip default: **jalan terus**. Kalau tidak ada gate terlihat, mobil tetap
maju lurus (angular_z=0). Hanya brake kalau yellow obstacle dekat. Ini beda
dengan gate_only_local.py yang stop saat tidak ada gate.

Priority decision tree:
    1. Yellow dekat       → BRAKE (linear=0)
    2. Gate terdeteksi    → STEER (linear=LINEAR_X, angular dari error)
    3. Tidak ada gate     → CRUISE (linear=LINEAR_X, angular=0)

Pre-req:
    pip install ultralytics
    weights .pt dari training Step 2.

Jalankan:
    python mini_autonomy_local.py /path/to/best.pt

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
GATE_LEFT_CLASSES = {'orange_cone'}
GATE_RIGHT_CLASSES = {'blue_cone'}
OBSTACLE_CLASSES = {'yellow_cone'}

CLASS_COLORS = {
    'orange_cone': (0, 165, 255),
    'blue_cone': (255, 0, 0),
    'yellow_cone': (0, 255, 255),
}

# ===== Konfigurasi kontrol =====
INFER_EVERY_N = 1         # local inference cepat
CONF_THRESHOLD = 0.3      # confidence minimum
KP = 0.005                # proportional gain steering
LINEAR_X = 1.5            # m/s default cruise speed
ANGULAR_MAX = 0.523       # rad/s, batas controller ackermann

# Yellow obstacle dianggap "dekat" kalau y2-nya > rasio ini terhadap tinggi frame.
# y2 mendekati h artinya cone hampir di kaki mobil = harus brake.
BRAKE_Y2_THRESHOLD_RATIO = 0.9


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


class MiniAutonomy(Node):
    def __init__(self, weights_path):
        super().__init__('mini_autonomy')
        self.bridge = CvBridge()
        self.model = _load_model(weights_path)
        self.frame_count = 0

        # State antar-frame
        self.last_detections = []
        self.last_dt_ms = 0.0
        self.last_gate_cx = None
        self.last_mode = 'CRUISE'   # CRUISE | STEER | BRAKE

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
            f'MINI-AUTONOMY started.'
            f' KP={KP} LINEAR_X={LINEAR_X} INFER_EVERY_N={INFER_EVERY_N}'
            f' brake_thr={BRAKE_Y2_THRESHOLD_RATIO}'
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
                f'mode={self.last_mode} infer={self.last_dt_ms:.0f}ms'
            )

        # Split detections per kelas
        orange_bbs = [(d[1], d[2], d[3], d[4]) for d in self.last_detections
                      if d[0] in GATE_LEFT_CLASSES]
        blue_bbs = [(d[1], d[2], d[3], d[4]) for d in self.last_detections
                    if d[0] in GATE_RIGHT_CLASSES]
        yellow_bbs = [(d[1], d[2], d[3], d[4]) for d in self.last_detections
                      if d[0] in OBSTACLE_CLASSES]

        lin_x, ang_z = self._combined_control(orange_bbs, blue_bbs, yellow_bbs, w, h)

        cmd = Twist()
        cmd.linear.x = float(lin_x)
        cmd.angular.z = float(ang_z)
        self.pub_cmd.publish(cmd)

        self._publish_debug(frame, w, h)

    def _combined_control(self, orange_bboxes, blue_bboxes, yellow_bboxes, frame_w, frame_h):
        """Priority: BRAKE > STEER > CRUISE."""
        # === 1. Safety: brake kalau yellow dekat ===
        if self._yellow_is_close(yellow_bboxes, frame_h):
            self.last_mode = 'BRAKE'
            self.last_gate_cx = None
            return 0.0, 0.0

        # === 2. Steering: kalau gate terlihat, follow ===
        gate_cx = self._gate_center(orange_bboxes, blue_bboxes)
        if gate_cx is not None:
            self.last_mode = 'STEER'
            self.last_gate_cx = gate_cx
            error = gate_cx - (frame_w / 2.0)
            angular_z = -KP * error
            angular_z = max(-ANGULAR_MAX, min(ANGULAR_MAX, angular_z))
            return LINEAR_X, angular_z

        # === 3. Default: cruise lurus ===
        self.last_mode = 'CRUISE'
        self.last_gate_cx = None
        return LINEAR_X, 0.0

    def _yellow_is_close(self, yellow_bboxes, frame_h):
        if not yellow_bboxes:
            return False
        # Cek yellow terdepan (y2 terbesar). Kalau y2 > threshold rasio, brake.
        y2_max = max(bb[3] for bb in yellow_bboxes)
        return y2_max > BRAKE_Y2_THRESHOLD_RATIO * frame_h

    def _gate_center(self, orange_bboxes, blue_bboxes):
        if not orange_bboxes or not blue_bboxes:
            return None
        orange_chosen = max(orange_bboxes, key=lambda c: c[3])
        blue_chosen = max(blue_bboxes, key=lambda c: c[3])
        orange_cx = (orange_chosen[0] + orange_chosen[2]) / 2.0
        blue_cx = (blue_chosen[0] + blue_chosen[2]) / 2.0
        return (orange_cx + blue_cx) / 2.0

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

        # Garis threshold brake (yellow di bawah garis ini = brake)
        brake_line_y = int(BRAKE_Y2_THRESHOLD_RATIO * h)
        cv2.line(debug, (0, brake_line_y), (w, brake_line_y), (0, 255, 255), 1)

        # Gate center marker
        if self.last_gate_cx is not None:
            cv2.circle(debug, (int(self.last_gate_cx), h - 30),
                       8, (0, 0, 255), -1)
            cv2.line(debug, (w // 2, h - 30),
                     (int(self.last_gate_cx), h - 30), (0, 0, 255), 2)

        # Banner mode
        if self.last_mode == 'BRAKE':
            status, color = 'BRAKE - yellow obstacle', (0, 0, 255)
        elif self.last_mode == 'STEER':
            err = self.last_gate_cx - w / 2 if self.last_gate_cx is not None else 0
            status = f'STEER err={err:+.0f}px'
            color = (0, 255, 0)
        else:
            status, color = 'CRUISE - no gate, going straight', (255, 200, 0)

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
        print("Usage: python mini_autonomy_local.py /path/to/best.pt", file=sys.stderr)
        sys.exit(1)

    weights_path = sys.argv[1]

    rclpy.init()
    node = MiniAutonomy(weights_path)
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
