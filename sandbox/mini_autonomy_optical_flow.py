#!/usr/bin/env python3
"""
MINI-AUTONOMY dengan SAFETY pakai SPARSE OPTICAL FLOW (looming detection).

Mengikuti Step 4 docs: deteksi mendekatnya yellow obstacle pakai Lucas-Kanade
sparse optical flow + median growth ratio, bukan threshold bbox y2.

Tiga state, priority BRAKE > STEER > CRUISE:
    1. BRAKE:  growth feature points di yellow bbox melewati threshold.
    2. STEER:  orange + blue keduanya terlihat, follow titik tengah gerbang.
    3. CRUISE: tidak ada gate / yellow looming, mobil tetap maju lurus.

Looming detection (per Step 4 docs):
    - YOLO deteksi yellow → seed N feature points pakai goodFeaturesToTrack
      di dalam bbox terbesar (= terdekat).
    - Tiap frame setelahnya, Lucas-Kanade track points itu di antar frame.
    - growth = median(d_now / d_init) dari pusat bbox awal.
    - growth > GROWTH_THRESHOLD = obstacle "memuai" cepat = brake.

Pre-req:
    pip install ultralytics
    weights .pt dari training Step 2.

Jalankan:
    python mini_autonomy_optical_flow.py /path/to/best.pt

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
import numpy as np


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
INFER_EVERY_N = 1         # YOLO tiap frame (local cepat)
CONF_THRESHOLD = 0.3      # confidence minimum YOLO
KP = 0.005                # proportional gain steering
LINEAR_X = 1.5            # m/s cruise speed (fast!)
ANGULAR_MAX = 0.523       # rad/s, batas controller ackermann

# ===== Konfigurasi Safety (optical flow looming) =====
# Threshold growth ratio. Lebih kecil = lebih sensitif (brake lebih awal).
# Pada LINEAR_X tinggi, kita butuh sensitif karena obstacle membesar cepat.
GROWTH_THRESHOLD = 1.15
# Tahan brake minimal beberapa detik supaya tidak chattering (on/off rapid).
BRAKE_HOLD_S = 0.5
# Kalau yellow hilang dari inference > grace frame, anggap obstacle hilang
# dan reset tracking. Mencegah seed lama bertahan terus.
YELLOW_MISS_GRACE = 3

LK_PARAMS = dict(
    winSize=(15, 15), maxLevel=2,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
)
GFTT_PARAMS = dict(
    maxCorners=50, qualityLevel=0.3, minDistance=7, blockSize=7,
)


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


class MiniAutonomyOF(Node):
    def __init__(self, weights_path):
        super().__init__('mini_autonomy_of')
        self.bridge = CvBridge()
        self.model = _load_model(weights_path)
        self.frame_count = 0

        # State YOLO antar-frame
        self.last_detections = []
        self.last_dt_ms = 0.0
        self.last_gate_cx = None
        self.last_mode = 'CRUISE'

        # State Safety (optical flow)
        self.prev_gray = None
        self.p0 = None                  # (N, 1, 2) titik tracked sekarang
        self.p0_initial = None          # snapshot saat seed
        self.bbox_center_initial = None # (cx, cy) pusat bbox saat seed
        self.tracking_active = False
        self.brake_active = False
        self.last_brake_t = 0.0
        self.last_growth = 1.0
        self.yellow_miss_count = 0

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
            f'MINI-AUTONOMY OF started.'
            f' KP={KP} LINEAR_X={LINEAR_X} INFER_EVERY_N={INFER_EVERY_N}'
            f' GROWTH_THRESHOLD={GROWTH_THRESHOLD} BRAKE_HOLD_S={BRAKE_HOLD_S}'
        )

    def on_image(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception as e:
            self.get_logger().warn(f'cv_bridge fail: {e}')
            return

        self.frame_count += 1
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ===== YOLO inference tiap N frame =====
        yolo_ran_this_frame = (self.frame_count % INFER_EVERY_N == 0)
        if yolo_ran_this_frame:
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
                f'mode={self.last_mode} growth={self.last_growth:.2f} '
                f'infer={self.last_dt_ms:.0f}ms'
            )

        # ===== Split detections =====
        orange_bbs = [(d[1], d[2], d[3], d[4]) for d in self.last_detections
                      if d[0] in GATE_LEFT_CLASSES]
        blue_bbs = [(d[1], d[2], d[3], d[4]) for d in self.last_detections
                    if d[0] in GATE_RIGHT_CLASSES]
        yellow_bbs = [(d[1], d[2], d[3], d[4]) for d in self.last_detections
                      if d[0] in OBSTACLE_CLASSES]

        # ===== Safety: looming detection =====
        brake = self._safety_layer(yellow_bbs, gray, yolo_ran_this_frame)

        # ===== Decision: BRAKE > STEER > CRUISE =====
        if brake:
            self.last_mode = 'BRAKE'
            self.last_gate_cx = None
            lin_x, ang_z = 0.0, 0.0
        else:
            gate_cx = self._gate_center(orange_bbs, blue_bbs)
            if gate_cx is not None:
                self.last_mode = 'STEER'
                self.last_gate_cx = gate_cx
                error = gate_cx - (w / 2.0)
                ang_z = -KP * error
                ang_z = max(-ANGULAR_MAX, min(ANGULAR_MAX, ang_z))
                lin_x = LINEAR_X
            else:
                self.last_mode = 'CRUISE'
                self.last_gate_cx = None
                lin_x, ang_z = LINEAR_X, 0.0

        cmd = Twist()
        cmd.linear.x = float(lin_x)
        cmd.angular.z = float(ang_z)
        self.pub_cmd.publish(cmd)

        self._publish_debug(frame, w, h)

        # Update prev_gray UNTUK NEXT FRAME (di akhir).
        self.prev_gray = gray

    def _safety_layer(self, yellow_bboxes, gray, yolo_ran_this_frame):
        """Looming detection via sparse optical flow. Return True kalau brake."""
        # === Seed/re-seed pada inference frame ===
        if yolo_ran_this_frame:
            if len(yellow_bboxes) > 0:
                self.yellow_miss_count = 0
                # Seed cuma kalau belum tracking. Kalau sudah tracking,
                # biarkan growth terakumulasi tanpa reset.
                if not self.tracking_active:
                    best_bbox = max(
                        yellow_bboxes,
                        key=lambda c: (c[2] - c[0]) * (c[3] - c[1]),
                    )
                    if self._seed_points(gray, best_bbox):
                        self.tracking_active = True
            else:
                self.yellow_miss_count += 1
                if self.yellow_miss_count >= YELLOW_MISS_GRACE:
                    self.tracking_active = False
                    self.p0 = None
                    self.p0_initial = None

        # === Lucas-Kanade tiap frame ===
        growth = 1.0
        if (self.tracking_active and self.p0 is not None
                and self.prev_gray is not None
                and self.p0_initial is not None):
            try:
                p1, status, _err = cv2.calcOpticalFlowPyrLK(
                    self.prev_gray, gray, self.p0, None, **LK_PARAMS
                )
            except cv2.error as e:
                self.get_logger().warn(f'LK error: {e}')
                p1, status = None, None

            if p1 is not None and status is not None:
                status_flat = status.flatten()
                good_p1 = p1.reshape(-1, 2)[status_flat == 1]
                good_init = self.p0_initial.reshape(-1, 2)[status_flat == 1]

                if len(good_p1) > 5:
                    center = np.array(self.bbox_center_initial)
                    d_init = np.linalg.norm(good_init - center, axis=1)
                    d_now = np.linalg.norm(good_p1 - center, axis=1)
                    mask_valid = d_init > 2
                    if mask_valid.sum() > 3:
                        ratios = d_now[mask_valid] / d_init[mask_valid]
                        growth = float(np.median(ratios))

                    # Update p0 untuk next frame
                    self.p0 = good_p1.reshape(-1, 1, 2).astype(np.float32)

                    if growth > GROWTH_THRESHOLD:
                        self.brake_active = True
                        self.last_brake_t = time.time()
                else:
                    # Terlalu sedikit titik survive - lost tracking
                    self.tracking_active = False
                    self.p0 = None
                    self.p0_initial = None

        self.last_growth = growth

        # Release brake setelah BRAKE_HOLD_S
        now = time.time()
        if self.brake_active and (now - self.last_brake_t) > BRAKE_HOLD_S:
            self.brake_active = False

        return self.brake_active

    def _seed_points(self, gray, bbox):
        """Seed goodFeaturesToTrack di dalam bbox. Return True kalau berhasil."""
        x1, y1, x2, y2 = bbox[:4]
        roi = gray[y1:y2, x1:x2]
        if roi.size == 0:
            return False

        p0_roi = cv2.goodFeaturesToTrack(roi, mask=None, **GFTT_PARAMS)
        if p0_roi is None or len(p0_roi) < 5:
            return False

        # Konversi koordinat ROI lokal -> frame penuh
        p0_full = (p0_roi + np.array([[x1, y1]], dtype=np.float32)).astype(np.float32)
        self.p0 = p0_full
        self.p0_initial = p0_full.copy()
        self.bbox_center_initial = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        return True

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

        # YOLO bbox
        for cls_name, x1, y1, x2, y2, conf in self.last_detections:
            color = CLASS_COLORS.get(cls_name, (180, 180, 180))
            cv2.rectangle(debug, (x1, y1), (x2, y2), color, 2)
            cv2.putText(debug, f'{cls_name} {conf:.2f}',
                        (x1, max(0, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # Garis tengah frame
        cv2.line(debug, (w // 2, 0), (w // 2, h), (255, 255, 255), 1)

        # Gate center marker
        if self.last_gate_cx is not None:
            cv2.circle(debug, (int(self.last_gate_cx), h - 30),
                       8, (0, 0, 255), -1)
            cv2.line(debug, (w // 2, h - 30),
                     (int(self.last_gate_cx), h - 30), (0, 0, 255), 2)

        # Optical flow feature points + motion trail
        if self.p0 is not None:
            for p in self.p0.reshape(-1, 2):
                cv2.circle(debug, (int(p[0]), int(p[1])), 3, (0, 255, 0), -1)
            if (self.p0_initial is not None
                    and self.p0.shape == self.p0_initial.shape):
                for pi, pn in zip(self.p0_initial.reshape(-1, 2),
                                  self.p0.reshape(-1, 2)):
                    cv2.line(debug, (int(pi[0]), int(pi[1])),
                             (int(pn[0]), int(pn[1])), (255, 0, 255), 1)

        # Bbox center initial (untuk visualisasi growth)
        if self.bbox_center_initial is not None and self.tracking_active:
            cx, cy = int(self.bbox_center_initial[0]), int(self.bbox_center_initial[1])
            cv2.drawMarker(debug, (cx, cy), (255, 255, 0),
                           cv2.MARKER_CROSS, 12, 2)

        # Banner mode
        if self.last_mode == 'BRAKE':
            status = f'BRAKE  growth={self.last_growth:.2f}'
            color = (0, 0, 255)
        elif self.last_mode == 'STEER':
            err = self.last_gate_cx - w / 2 if self.last_gate_cx is not None else 0
            status = f'STEER err={err:+.0f}px  growth={self.last_growth:.2f}'
            color = (0, 255, 0)
        else:
            status = f'CRUISE  growth={self.last_growth:.2f}'
            color = (255, 200, 0)

        # Track status sub-label
        if self.tracking_active:
            track_label = f'TRACK ({0 if self.p0 is None else len(self.p0)} pts)'
            track_color = (0, 200, 200)
        else:
            track_label = 'CLEAR'
            track_color = (180, 180, 180)

        cv2.putText(debug, status, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(debug, track_label, (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, track_color, 1)
        cv2.putText(debug, f'infer {self.last_dt_ms:.0f}ms',
                    (10, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (200, 200, 200), 1)

        self.pub_debug.publish(self.bridge.cv2_to_imgmsg(debug, 'bgr8'))

    def stop(self):
        cmd = Twist()
        self.pub_cmd.publish(cmd)


def main():
    if len(sys.argv) < 2:
        print("Usage: python mini_autonomy_optical_flow.py /path/to/best.pt",
              file=sys.stderr)
        sys.exit(1)

    weights_path = sys.argv[1]

    rclpy.init()
    node = MiniAutonomyOF(weights_path)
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
