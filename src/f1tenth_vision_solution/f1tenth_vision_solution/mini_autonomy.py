"""
mini_autonomy.py - Combined Steering + Safety (advanced version).

Steering: orange_cone + blue_cone pair → angular_z
Safety: yellow_cone + Lucas-Kanade growth → brake override

Final decision: brake aktif → linear_x = 0; else pakai Steering output.

Versi advanced (optical flow). Versi simple di sandbox/mini_autonomy_local.py.
"""

import time
import numpy as np
import cv2

from .core_flow_base import CoreFlowNode, run_node


ORANGE_CLASSES = ('orange_cone', 'orange')
BLUE_CLASSES = ('blue_cone', 'blue')
YELLOW_CLASSES = ('yellow_cone', 'yellow')


class MiniAutonomy(CoreFlowNode):
    def __init__(self):
        super().__init__('mini_autonomy')

    def on_init(self):
        # Parameter Steering
        self.declare_parameter('model_path', '')
        self.declare_parameter('kp', 0.005)
        self.declare_parameter('linear_x', 0.6)
        self.declare_parameter('infer_every_n', 3)
        self.declare_parameter('conf', 0.4)
        # Parameter Safety
        self.declare_parameter('growth_threshold', 1.20)
        self.declare_parameter('brake_hold_s', 0.5)

        self.KP = float(self.get_parameter('kp').value)
        self.LINEAR_X = float(self.get_parameter('linear_x').value)
        self.INFER_EVERY_N = int(self.get_parameter('infer_every_n').value)
        self.CONF = float(self.get_parameter('conf').value)
        self.GROWTH_THRESHOLD = float(self.get_parameter('growth_threshold').value)
        self.BRAKE_HOLD_S = float(self.get_parameter('brake_hold_s').value)

        # Load YOLO 3-class model
        model_path = self.get_parameter('model_path').value
        self.model = None
        if model_path:
            try:
                from ultralytics import YOLO
                self.model = YOLO(model_path)
                self.get_logger().info(f'YOLO loaded: {model_path}')
                self.get_logger().info(f'Classes: {self.model.names}')
            except Exception as e:
                self.get_logger().error(f'gagal load model: {e}')

        # State antar-frame
        self.frame_count = 0
        # Steering state
        self.last_orange = []
        self.last_blue = []
        self.last_gate_cx = None
        # Safety state
        self.last_yellow = []
        self.prev_gray = None
        self.p0 = None
        self.p0_initial = None
        self.bbox_center_initial = None
        self.tracking_active = False
        self.brake_active = False
        self.last_brake_t = 0.0
        self.last_growth = 1.0

        self.LK_PARAMS = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
        )
        self.GFTT_PARAMS = dict(
            maxCorners=50, qualityLevel=0.3, minDistance=7, blockSize=7,
        )

    # ===== Detection =====

    def _detect_cones(self, frame):
        out = {'orange': [], 'blue': [], 'yellow': []}
        if self.model is None:
            return out
        results = self.model(frame, conf=self.CONF, verbose=False)
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                cls_name = self.model.names[int(box.cls[0].item())]
                conf = float(box.conf[0].item())
                bbox = (int(x1), int(y1), int(x2), int(y2), conf)
                if cls_name in ORANGE_CLASSES:
                    out['orange'].append(bbox)
                elif cls_name in BLUE_CLASSES:
                    out['blue'].append(bbox)
                elif cls_name in YELLOW_CLASSES:
                    out['yellow'].append(bbox)
        return out

    # ===== Modul Steering =====

    def steering_layer(self, orange_bboxes, blue_bboxes, frame_shape):
        """
        Pair gerbang terdekat: orange dengan y2 terbesar (paling depan)
        + blue dengan y2 terbesar (paling depan). Asumsi dua cone gerbang
        yang sama punya y_bottom yang sebanding di image.

        Saat mobil lewat gerbang, cone yang sudah dilewati keluar frame,
        otomatis gerbang berikutnya jadi pasangan "paling depan".
        """
        h, w = frame_shape[:2]
        if not orange_bboxes or not blue_bboxes:
            self.last_gate_cx = None
            return self.LINEAR_X, 0.0

        orange_chosen = max(orange_bboxes, key=lambda c: c[3])
        blue_chosen = max(blue_bboxes, key=lambda c: c[3])

        ocx = (orange_chosen[0] + orange_chosen[2]) / 2.0
        blue_cx = (blue_chosen[0] + blue_chosen[2]) / 2.0
        gate_cx = (ocx + blue_cx) / 2.0
        self.last_gate_cx = gate_cx

        error = gate_cx - (w / 2.0)
        angular_z = -self.KP * error
        angular_z = max(-0.523, min(0.523, angular_z))
        return self.LINEAR_X, angular_z

    # ===== Modul Safety =====

    def _seed_points(self, gray, bbox):
        x1, y1, x2, y2 = bbox
        roi = gray[y1:y2, x1:x2]
        if roi.size == 0:
            return False
        p0_roi = cv2.goodFeaturesToTrack(roi, mask=None, **self.GFTT_PARAMS)
        if p0_roi is None or len(p0_roi) < 5:
            return False
        p0_full = (p0_roi + np.array([[x1, y1]], dtype=np.float32)).astype(np.float32)
        self.p0 = p0_full
        self.p0_initial = p0_full.copy()
        self.bbox_center_initial = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        return True

    def safety_layer(self, yellow_bboxes, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Seed / re-seed di YOLO inference frame
        if self.frame_count % self.INFER_EVERY_N == 0:
            best_bbox = None
            if yellow_bboxes:
                best = max(yellow_bboxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
                best_bbox = (best[0], best[1], best[2], best[3])

            if best_bbox is not None:
                self.tracking_active = self._seed_points(gray, best_bbox)
            else:
                self.tracking_active = False
                self.p0 = None
                self.p0_initial = None

        # LK tracking tiap frame
        growth = 1.0
        if (self.tracking_active and self.p0 is not None
                and self.prev_gray is not None
                and self.p0_initial is not None):
            try:
                p1, status, _err = cv2.calcOpticalFlowPyrLK(
                    self.prev_gray, gray, self.p0, None, **self.LK_PARAMS
                )
                if p1 is None or status is None:
                    self.tracking_active = False
                else:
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
                        self.p0 = good_p1.reshape(-1, 1, 2).astype(np.float32)
                        if growth > self.GROWTH_THRESHOLD:
                            self.brake_active = True
                            self.last_brake_t = time.time()
                    else:
                        self.tracking_active = False
                        self.p0 = None
                        self.p0_initial = None
            except cv2.error as e:
                self.get_logger().warn(f'LK error: {e}')
                self.tracking_active = False

        self.last_growth = growth
        self.prev_gray = gray

        now = time.time()
        if self.brake_active and (now - self.last_brake_t) < self.BRAKE_HOLD_S:
            return True
        else:
            self.brake_active = False
            return False

    # ===== Main loop =====

    def custom_process(self, frame):
        self.frame_count += 1

        if self.frame_count % self.INFER_EVERY_N == 0:
            d = self._detect_cones(frame)
            self.last_orange = d['orange']
            self.last_blue = d['blue']
            self.last_yellow = d['yellow']

        # Run both layers
        brake = self.safety_layer(self.last_yellow, frame)
        lin_x, ang_z = self.steering_layer(self.last_orange, self.last_blue, frame.shape)

        # Safety wins
        if brake:
            lin_x = 0.0

        return lin_x, ang_z

    def render_debug(self, frame):
        debug = frame.copy()
        h, w = debug.shape[:2]

        for (x1, y1, x2, y2, conf) in self.last_orange:
            cv2.rectangle(debug, (x1, y1), (x2, y2), (0, 165, 255), 2)
        for (x1, y1, x2, y2, conf) in self.last_blue:
            cv2.rectangle(debug, (x1, y1), (x2, y2), (255, 0, 0), 2)
        for (x1, y1, x2, y2, conf) in self.last_yellow:
            cv2.rectangle(debug, (x1, y1), (x2, y2), (0, 255, 255), 2)

        cv2.line(debug, (w // 2, 0), (w // 2, h), (255, 255, 255), 1)

        if self.last_gate_cx is not None:
            cv2.circle(debug, (int(self.last_gate_cx), h - 30), 8, (0, 0, 255), -1)
            cv2.line(debug, (w // 2, h - 30), (int(self.last_gate_cx), h - 30),
                     (0, 0, 255), 2)

        # LK points
        if self.p0 is not None:
            for p in self.p0.reshape(-1, 2):
                cv2.circle(debug, (int(p[0]), int(p[1])), 2, (0, 255, 0), -1)

        # Status banner
        if self.brake_active:
            status, color = 'BRAKE!', (0, 0, 255)
        elif self.tracking_active:
            status, color = 'TRACK', (0, 200, 200)
        else:
            status, color = 'CLEAR', (200, 200, 200)
        cv2.putText(debug, f'{status} g={self.last_growth:.2f}',
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        return debug


def main():
    run_node(MiniAutonomy)


if __name__ == '__main__':
    main()
