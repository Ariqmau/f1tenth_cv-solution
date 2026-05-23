"""
core_flow_base.py - Base node: image subscriber → custom_process → cmd_vel publisher.

Subclass inherit dari CoreFlowNode dan override custom_process().
Pola sama dengan docs 03 - Core Flow.
"""

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge, CvBridgeError


class CoreFlowNode(Node):
    """
    Base class untuk semua node CV. Subscribe image → custom_process → publish Twist.

    Subclass HARUS override:
      - custom_process(frame: np.ndarray) -> tuple[float, float]
        return (linear_x, angular_z).

    Subclass BOLEH override:
      - on_init() — dipanggil di akhir __init__ setelah pub/sub siap.
        Tempat ideal untuk load model, init state spesifik proyek.
    """

    def __init__(self, node_name: str):
        super().__init__(node_name)

        self.bridge = CvBridge()

        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self.declare_parameter('debug_topic', f'/{node_name}/debug')
        self.declare_parameter('mock', False)

        image_topic = self.get_parameter('image_topic').value
        cmd_topic = self.get_parameter('cmd_vel_topic').value
        debug_topic = self.get_parameter('debug_topic').value
        self.mock = bool(self.get_parameter('mock').value)

        image_qos = QoSProfile(depth=5)
        image_qos.reliability = ReliabilityPolicy.BEST_EFFORT

        self.sub_image = self.create_subscription(
            Image, image_topic, self._on_image, image_qos
        )
        self.pub_cmd = self.create_publisher(Twist, cmd_topic, 10)
        self.pub_debug = self.create_publisher(Image, debug_topic, 5)

        self.get_logger().info(
            f'CoreFlowNode "{node_name}" started.'
            f' image={image_topic} cmd_vel={cmd_topic} debug={debug_topic}'
            f' mock={self.mock}'
        )

        self.on_init()

    # ---------- override-able hooks ----------

    def on_init(self) -> None:
        """Override untuk init state spesifik proyek (load model, dst.)."""
        pass

    def custom_process(self, frame: np.ndarray):
        """
        Override. Return (linear_x [m/s], angular_z [rad/s]).
        Default: stop.
        """
        return 0.0, 0.0

    def render_debug(self, frame: np.ndarray):
        """
        Override untuk return debug image (np.ndarray BGR) atau None.
        """
        return None

    # ---------- internal ----------

    def _on_image(self, msg: Image):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except CvBridgeError as e:
            self.get_logger().warn(f'cv_bridge gagal: {e}')
            return

        if self.mock:
            linear_x, angular_z = 0.0, 0.0
        else:
            try:
                linear_x, angular_z = self.custom_process(frame)
            except Exception as e:
                self.get_logger().error(f'custom_process error: {e}')
                linear_x, angular_z = 0.0, 0.0

        linear_x = float(linear_x)
        angular_z = float(angular_z)
        # Safety clip (controller juga akan clip; redundant tapi explicit untuk debug):
        linear_x = max(-5.0, min(5.0, linear_x))
        angular_z = max(-0.523, min(0.523, angular_z))

        cmd = Twist()
        cmd.linear.x = linear_x
        cmd.angular.z = angular_z
        self.pub_cmd.publish(cmd)

        debug = self.render_debug(frame)
        if debug is not None:
            try:
                self.pub_debug.publish(self.bridge.cv2_to_imgmsg(debug, 'bgr8'))
            except CvBridgeError as e:
                self.get_logger().warn(f'cv_bridge debug gagal: {e}')


def run_node(node_cls):
    """Helper untuk main() di subclass."""
    rclpy.init()
    node = node_cls()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
