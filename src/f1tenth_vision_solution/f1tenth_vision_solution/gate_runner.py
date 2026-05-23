"""
gate_runner.py - Steering module (isolated for testing).

Filter orange_cone + blue_cone dari YOLO 3-class output, pair by y2-max,
kontrol angular_z proportional.

Untuk test layer Steering sendirian sebelum gabung di mini_autonomy.py.
"""

import numpy as np
import cv2

from .core_flow_base import CoreFlowNode, run_node


# Class names dari Roboflow cone-detector-zruok dataset.
# Kalau kamu train sendiri pakai naming lain (e.g. 'orange', 'blue'),
# sesuaikan tuple di bawah - atau pakai parameter ROS untuk override.
ORANGE_CLASSES = ('orange_cone', 'orange')
BLUE_CLASSES = ('blue_cone', 'blue')


class GateRunner(CoreFlowNode):
    def __init__(self):
        super().__init__('gate_runner')

    def on_init(self):
        self.declare_parameter('model_path', '')
        self.declare_parameter('kp', 0.005)
        self.declare_parameter('linear_x', 0.6)
        self.declare_parameter('infer_every_n', 3)
        self.declare_parameter('conf', 0.4)

        self.KP = float(self.get_parameter('kp').value)
        self.LINEAR_X = float(self.get_parameter('linear_x').value)
        self.INFER_EVERY_N = int(self.get_parameter('infer_every_n').value)
        self.CONF = float(self.get_parameter('conf').value)

        model_path = self.get_parameter('model_path').value
        self.model = None
        if model_path:
            try:
                from ultralytics import YOLO
                self.model = YOLO(model_path)
                self.get_logger().info(f'YOLO loaded: {model_path}')
                self.get_logger().info(f'Class names: {self.model.names}')
            except Exception as e:
                self.get_logger().error(f'gagal load model: {e}')

        self.frame_count = 0
        self.last_orange = []
        self.last_blue = []
        self.last_yellow = []   # tetap detect untuk completeness (tidak dipakai modul ini)
        self.last_gate_cx = None

    def _detect_cones(self, frame):
        """Return dict: {'orange': [...], 'blue': [...], 'yellow': [...]}"""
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
                elif 'yellow' in cls_name:
                    out['yellow'].append(bbox)
        return out

    def _pair_gate(self, orange_bboxes, blue_bboxes):
        """
        Pair gerbang terdekat: ambil orange dengan y2 terbesar (paling depan),
        DAN blue dengan y2 terbesar (paling depan). Asumsi: dua cone di gerbang
        yang sama punya jarak ke mobil sebanding, jadi y_bottom mereka di image
        juga sebanding.

        Lebih robust dari pair-by-euclidean saat banyak gerbang visible di frame.
        Saat mobil baru lewat gerbang, cone yang baru dilewati keluar frame,
        otomatis gerbang berikutnya jadi "paling depan".

        Return (orange_bbox, blue_bbox) atau (None, None) kalau salah satu kosong.
        """
        if not orange_bboxes or not blue_bboxes:
            return None, None

        orange_chosen = max(orange_bboxes, key=lambda c: c[3])
        blue_chosen = max(blue_bboxes, key=lambda c: c[3])
        return orange_chosen, blue_chosen

    def custom_process(self, frame):
        h, w = frame.shape[:2]
        self.frame_count += 1

        if self.frame_count % self.INFER_EVERY_N == 0:
            d = self._detect_cones(frame)
            self.last_orange = d['orange']
            self.last_blue = d['blue']
            self.last_yellow = d['yellow']

        orange_chosen, blue_chosen = self._pair_gate(self.last_orange, self.last_blue)

        if orange_chosen is None or blue_chosen is None:
            self.last_gate_cx = None
            return self.LINEAR_X, 0.0

        orange_cx = (orange_chosen[0] + orange_chosen[2]) / 2.0
        blue_cx = (blue_chosen[0] + blue_chosen[2]) / 2.0
        gate_cx = (orange_cx + blue_cx) / 2.0
        self.last_gate_cx = gate_cx

        error = gate_cx - (w / 2.0)
        angular_z = -self.KP * error
        return self.LINEAR_X, angular_z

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

        return debug


def main():
    run_node(GateRunner)


if __name__ == '__main__':
    main()
