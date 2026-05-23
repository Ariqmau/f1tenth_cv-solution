#!/usr/bin/env python3
"""
Ekstrak frame dari rosbag image topic ke folder JPG.

Cara pakai (di terminal yang sudah source ROS 2 Humble):

    python extract_frames_from_bag.py \
        --topic /camera/image_raw \
        --out frames/ \
        --every 10

Lalu di terminal lain:

    ros2 bag play your_bag --loop

Script akan tulis tiap N frame ke folder out/.
Ctrl-C kalau sudah cukup.
"""

import argparse
import os
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2


class Saver(Node):
    def __init__(self, topic, out_dir, every):
        super().__init__('frame_saver')
        self.bridge = CvBridge()
        self.out_dir = out_dir
        self.every = every
        self.i = 0
        os.makedirs(out_dir, exist_ok=True)

        qos = QoSProfile(depth=5)
        qos.reliability = ReliabilityPolicy.BEST_EFFORT
        self.create_subscription(Image, topic, self.on_image, qos)
        self.get_logger().info(f'Saving every {every} frame from {topic} → {out_dir}/')

    def on_image(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception as e:
            self.get_logger().warn(f'cv_bridge: {e}')
            return
        if self.i % self.every == 0:
            p = os.path.join(self.out_dir, f'frame_{self.i:06d}.jpg')
            cv2.imwrite(p, frame)
        self.i += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--topic', default='/camera/image_raw')
    ap.add_argument('--out', default='frames')
    ap.add_argument('--every', type=int, default=10)
    args = ap.parse_args()

    rclpy.init()
    node = Saver(args.topic, args.out, args.every)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
