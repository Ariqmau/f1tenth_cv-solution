#!/usr/bin/env python3
"""
Test Roboflow cone-detector-zruok workflow di stream sim.

Subscribe /camera/image_raw, kirim frame ke Roboflow serverless workflow
setiap 10 frame, render bbox dengan warna sesuai kelas, publish ke
/minicv/debug.

Pre-req:
    pip install inference-sdk
    export ROBOFLOW_API_KEY="your_key"

Jalankan dari sandbox/ folder:
    python test_roboflow_workflow.py

Lihat hasilnya:
    ros2 run rqt_image_view rqt_image_view /minicv/debug

NOTE: ini script eksperimen sandbox, BUKAN solusi Mini-Autonomy. Untuk
proyek aktual, kamu bikin ROS package terpisah dengan node yang structured
(lihat Step 3 di tutorial).
"""

import os
import sys
import time
import tempfile
from collections import Counter

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2


# ===== Konfigurasi Roboflow =====
# Dataset: https://universe.roboflow.com/fsbdriverless/cone-detector-zruok
ROBOFLOW_URL = "https://serverless.roboflow.com"
WORKSPACE = "first-tg3el"
WORKFLOW = "general-segmentation-api-3"
# Catatan: parameter `classes` di workflow ini mungkin tidak benar-benar filter
# server-side, jadi kita filter di client (lihat render loop).
CLASSES = "blue_cone, orange_cone, yellow_cone, large_orange_cone"

# Warna bbox per kelas (BGR untuk OpenCV).
# Kita render SEMUA kelas (bahkan yang "unknown") untuk visibility debug:
# kalau model salah klasifikasi (mis. orange di sim jadi large_orange), kamu
# bisa lihat langsung di image dengan warna distinct.
CLASS_COLORS = {
    'orange_cone': (0, 165, 255),         # oranye bright
    'large_orange_cone': (0, 100, 200),   # oranye gelap (visually distinct)
    'blue_cone': (255, 0, 0),             # biru
    'yellow_cone': (0, 255, 255),         # kuning
    'unknown_cone': (128, 128, 128),      # abu-abu (debug visibility)
}

# Kelas yang RELEVAN untuk Mini-Autonomy gate logic.
# large_orange_cone diperlakukan sama dengan orange_cone karena fungsinya identik.
GATE_LEFT_CLASSES = {'orange_cone', 'large_orange_cone'}
GATE_RIGHT_CLASSES = {'blue_cone'}
OBSTACLE_CLASSES = {'yellow_cone'}

# Inference setiap N frame (10 = ~3 inference/detik kalau kamera 30 Hz).
# Hosted API ~200-500 ms per call, jadi jangan terlalu cepat.
INFER_EVERY_N = 10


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
        print('Run: export ROBOFLOW_API_KEY="your_key"', file=sys.stderr)
        sys.exit(1)

    return InferenceHTTPClient(api_url=ROBOFLOW_URL, api_key=api_key)


def _parse_predictions(result):
    """Roboflow workflow output bisa nested. Cari list of predictions."""
    if isinstance(result, list) and len(result) > 0:
        first = result[0]
        if isinstance(first, dict):
            # Cek common keys
            for key in ('predictions', 'model_predictions', 'output'):
                if key in first:
                    val = first[key]
                    if isinstance(val, list):
                        return val
                    if isinstance(val, dict) and 'predictions' in val:
                        return val['predictions']
            # Fallback: cari list field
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


class TestRoboflow(Node):
    def __init__(self):
        super().__init__('test_roboflow')
        self.bridge = CvBridge()
        self.client = _load_client()
        self.frame_count = 0

        # State antar-frame: cache predictions terakhir.
        # Kita render bbox setiap frame (overlay tetap visible) tapi cuma
        # inference setiap N frame (hemat API call).
        self.last_predictions = []
        self.last_dt_ms = 0.0

        qos = QoSProfile(depth=5)
        qos.reliability = ReliabilityPolicy.BEST_EFFORT
        self.sub = self.create_subscription(
            Image, '/camera/image_raw', self.on_image, qos
        )
        self.pub_debug = self.create_publisher(Image, '/minicv/debug', 5)
        self.get_logger().info(
            f'Subscribed /camera/image_raw, infer every {INFER_EVERY_N} frames.'
            ' Debug image at /minicv/debug.'
        )

    def on_image(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception as e:
            self.get_logger().warn(f'cv_bridge fail: {e}')
            return

        self.frame_count += 1

        # Inference hanya di tiap N frame. Update self.last_predictions di sini.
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

            # Log breakdown per kelas supaya bisa lihat apa yang model deteksi
            # (visibility ke "kenapa 12 deteksi tapi cuma 3 bbox" issue).
            class_counts = Counter(
                d.get('class', 'unknown') for d in predictions
            )
            self.get_logger().info(
                f'frame={self.frame_count} det={len(predictions)} '
                f'classes={dict(class_counts)} infer={dt_ms:.0f}ms'
            )

        # Render bbox di SETIAP frame pakai cached predictions.
        # SEMUA kelas di-render (termasuk yang non-relevan) supaya kamu lihat
        # apa yang model klasifikasikan, dengan warna distinct per kelas.
        debug = frame.copy()
        n_rendered = 0
        n_skipped = 0
        for det in self.last_predictions:
            cls_name = det.get('class', 'unknown')
            conf = det.get('confidence', 0.0)

            # Roboflow biasanya kasih center+w/h. Kalau format beda, adjust.
            try:
                x, y = det['x'], det['y']
                w, h = det['width'], det['height']
                x1, y1 = int(x - w / 2), int(y - h / 2)
                x2, y2 = int(x + w / 2), int(y + h / 2)
            except (KeyError, TypeError):
                try:
                    x1, y1, x2, y2 = (
                        int(det['x1']), int(det['y1']),
                        int(det['x2']), int(det['y2']),
                    )
                except (KeyError, TypeError):
                    n_skipped += 1
                    continue

            # Pakai warna distinct kalau kelas dikenal, abu-abu tipis untuk unknown
            color = CLASS_COLORS.get(cls_name, (180, 180, 180))
            thickness = 2 if cls_name in CLASS_COLORS else 1
            cv2.rectangle(debug, (x1, y1), (x2, y2), color, thickness)
            cv2.putText(debug, f'{cls_name} {conf:.2f}',
                        (x1, max(0, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            n_rendered += 1

        # Banner info di pojok kiri-atas
        cv2.putText(debug,
                    f'infer {self.last_dt_ms:.0f}ms  rendered={n_rendered}',
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        self.pub_debug.publish(self.bridge.cv2_to_imgmsg(debug, 'bgr8'))


def main():
    rclpy.init()
    node = TestRoboflow()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
