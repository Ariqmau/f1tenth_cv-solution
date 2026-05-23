"""
ghost_brake.py - Safety module (advanced, optical flow looming).

Filter yellow_cone dari YOLO 3-class output, seed Lucas-Kanade optical flow
points di bbox, deteksi growth ratio (looming), output brake signal.

Versi advanced. Versi simple (threshold y2 bbox) ada di sandbox/mini_autonomy_local.py.

REFERENSI - lihat docs tutorial dulu sebelum baca implementasi sini.
"""

import time
import numpy as np
import cv2

from .core_flow_base import CoreFlowNode, run_node


YELLOW_CLASSES = ('yellow_cone', 'yellow')


class GhostBrake(CoreFlowNode):
    def __init__(self):
        super().__init__('ghost_brake')

    def on_init(self):
        self.declare_parameter('model_path', '')
        self.declare_parameter('linear_x_normal', 0.6)
        self.declare_parameter('growth_threshold', 1.20)
        self.declare_parameter('brake_hold_s', 0.5)
        self.declare_parameter('infer_every_n', 8)
        self.declare_parameter('conf', 0.4)

        self.LINEAR_X_NORMAL = float(self.get_parameter('linear_x_normal').value)
        self.GROWTH_THRESHOLD = float(self.get_parameter('growth_threshold').value)
        self.BRAKE_HOLD_S = float(self.get_parameter('brake_hold_s').value)
        self.INFER_EVERY_N = int(self.get_parameter('infer_every_n').value)
        self.CONF = float(self.get_parameter('conf').value)

        model_path = self.get_parameter('model_path').value
        self.model = None
        if model_path:
            try:
                from ultralytics import YOLO
                self.model = YOLO(model_path)
                self.get_logger().info(f'YOLO loaded: {model_path}')
            except Exception as e:
                self.get_logger().error(f'gagal load model: {e}')

        # State antar-frame
        self.frame_count = 0
        self.prev_gray = None
        self.p0 = None              # shape (N, 1, 2)
        self.p0_initial = None
        self.bbox_center_initial = None
        self.tracking_active = False
        self.brake_active = False
        self.last_brake_t = 0.0
        self.last_growth = 1.0
        self.last_yellow_bbox = None

        self.LK_PARAMS = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
        )
        self.GFTT_PARAMS = dict(
            maxCorners=50, qualityLevel=0.3, minDistance=7, blockSize=7,
        )

    def _detect_yellow(self, frame):
        """Return bbox terbesar (paling dekat) atau None."""
        if self.model is None:
            return None
        results = self.model(frame, conf=self.CONF, verbose=False)
        best_area = 0
        best_bbox = None
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                cls_name = self.model.names[int(box.cls[0].item())]
                if cls_name not in YELLOW_CLASSES:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                area = (x2 - x1) * (y2 - y1)
                if area > best_area:
                    best_area = area
                    best_bbox = (x1, y1, x2, y2)
        return best_bbox

    def _seed_points(self, gray, bbox):
        x1, y1, x2, y2 = bbox
        roi = gray[y1:y2, x1:x2]
        if roi.size == 0:
            self.p0 = None
            self.p0_initial = None
            return False
        p0_roi = cv2.goodFeaturesToTrack(roi, mask=None, **self.GFTT_PARAMS)
        if p0_roi is None or len(p0_roi) < 5:
            self.p0 = None
            self.p0_initial = None
            return False
        p0_full = (p0_roi + np.array([[x1, y1]], dtype=np.float32)).astype(np.float32)
        self.p0 = p0_full
        self.p0_initial = p0_full.copy()
        self.bbox_center_initial = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        return True

    def custom_process(self, frame):
        self.frame_count += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # YOLO trigger untuk seed/re-seed (tiap N frame)
        if self.frame_count % self.INFER_EVERY_N == 0:
            new_bbox = self._detect_yellow(frame)
            self.last_yellow_bbox = new_bbox
            if new_bbox is not None:
                if self._seed_points(gray, new_bbox):
                    self.tracking_active = True
                else:
                    self.tracking_active = False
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

        # Brake hold
        now = time.time()
        if self.brake_active and (now - self.last_brake_t) < self.BRAKE_HOLD_S:
            linear_x = 0.0
        else:
            self.brake_active = False
            linear_x = self.LINEAR_X_NORMAL

        # Modul Safety isolated: ang_z = 0 (no steering)
        return linear_x, 0.0

    def render_debug(self, frame):
        debug = frame.copy()

        if self.last_yellow_bbox is not None:
            x1, y1, x2, y2 = self.last_yellow_bbox
            cv2.rectangle(debug, (x1, y1), (x2, y2), (0, 255, 255), 2)

        if self.p0 is not None:
            for p in self.p0.reshape(-1, 2):
                cv2.circle(debug, (int(p[0]), int(p[1])), 2, (0, 255, 0), -1)
            if (self.p0_initial is not None
                    and self.p0.shape == self.p0_initial.shape):
                for pi, pn in zip(self.p0_initial.reshape(-1, 2),
                                  self.p0.reshape(-1, 2)):
                    cv2.line(debug, (int(pi[0]), int(pi[1])),
                             (int(pn[0]), int(pn[1])), (255, 0, 255), 1)

        if self.brake_active:
            status, color = 'BRAKE!', (0, 0, 255)
        elif self.tracking_active:
            status, color = 'TRACK', (0, 200, 200)
        else:
            status, color = 'CLEAR', (200, 200, 200)
        cv2.putText(debug, f'{status}  growth={self.last_growth:.2f}',
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        return debug


def main():
    run_node(GhostBrake)


if __name__ == '__main__':
    main()
