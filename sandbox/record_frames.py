#!/usr/bin/env python3
"""
Save frame dari /camera/image_raw ke folder, untuk bikin dataset training.

Subscribe topic kamera, save setiap N frame ke folder output sebagai .jpg.
Tidak butuh ros-humble-image-view (yang sering tidak terinstall).

Jalankan:
    python record_frames.py                       # default: frames/, tiap 10 frame
    python record_frames.py my_frames 5           # folder my_frames/, tiap 5 frame
    python record_frames.py frames 1              # save SEMUA frame (hati-hati storage)

Stop:
    Ctrl+C. Total frame tersimpan dicetak di shutdown.
"""

import os
import sys

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2


class FrameRecorder(Node):
    def __init__(self, out_dir, every_n):
        super().__init__('frame_recorder')
        self.bridge = CvBridge()
        self.out_dir = out_dir
        self.every_n = every_n
        self.frame_count = 0
        self.saved_count = 0

        os.makedirs(out_dir, exist_ok=True)

        qos = QoSProfile(depth=5)
        qos.reliability = ReliabilityPolicy.BEST_EFFORT
        self.sub = self.create_subscription(
            Image, '/camera/image_raw', self.on_image, qos
        )

        self.get_logger().info(
            f'Recording ke {out_dir}/ tiap {every_n} frame. '
            f'Ctrl+C untuk stop.'
        )

    def on_image(self, msg):
        self.frame_count += 1
        if self.frame_count % self.every_n != 0:
            return

        try:
            frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception as e:
            self.get_logger().warn(f'cv_bridge fail: {e}')
            return

        path = os.path.join(self.out_dir, f'sim_{self.saved_count:04d}.jpg')
        cv2.imwrite(path, frame)
        self.saved_count += 1

        if self.saved_count % 10 == 0:
            self.get_logger().info(f'Saved {self.saved_count} frames')


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else 'frames'
    every_n = int(sys.argv[2]) if len(sys.argv) > 2 else 10

    rclpy.init()
    node = FrameRecorder(out_dir, every_n)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        print(f'\nTotal {node.saved_count} frame tersimpan di {out_dir}/')
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
