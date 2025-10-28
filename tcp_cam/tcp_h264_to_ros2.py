#!/usr/bin/env python3
import argparse
import sys
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge

# camera_info_manager is in Python for ROS2 via image_common
try:
    from camera_info_manager import CameraInfoManager
    HAS_CIM = True
except Exception:
    HAS_CIM = False


def make_gst_pipeline(host, port, width=None, height=None):
    return (
        f"tcpclientsrc host={host} port={port} "
        f"! decodebin "
        f"! videoconvert "
        f"! video/x-raw,format=BGR "
        f"! appsink name=appsink drop=true max-buffers=1 sync=false"
    )


class TcpH264ToRos(Node):
    # ---- Default intrinsics (used when no valid CameraInfo URL) ----
    DEFAULT_K = np.array([[2919.4, 0.0, 1268.9],
                          [0.0, 2912.6, 933.3],
                          [0.0,    0.0,    1.0]], dtype=np.float64)
    # OpenCV plumb_bob order: [k1, k2, t1, t2, k3]
    DEFAULT_D = np.array([-0.4591, 0.4046, 0.0027, -0.00093, -0.4821], dtype=np.float64)
    DEFAULT_DISTORTION_MODEL = 'plumb_bob'

    def __init__(self, args):
        super().__init__('tcp_h264_to_ros')
        self.declare_parameter('frame_id', args.frame_id)
        self.declare_parameter('topic', args.topic)

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,  # good default for cameras
            history=HistoryPolicy.KEEP_LAST,
            depth=5
        )

        self.pub_img = self.create_publisher(Image, args.topic, qos)
        self.pub_info = self.create_publisher(CameraInfo, args.info_topic, qos) if args.info_topic else None

        self.bridge = CvBridge()
        self.frame_id = args.frame_id
        self.rate_hz = args.rate

        # Try to load CameraInfo via camera_info_manager (preferred if valid)
        self.cam_info = None
        self.use_defaults = False
        if args.info_url and HAS_CIM:
            cim_name = args.camera_name if args.camera_name else "tcp_camera"
            self.cim = CameraInfoManager(cname=cim_name, url=args.info_url)
            if self.cim.validateURL(args.info_url):
                self.cim.loadCameraInfo()
                # Only accept if something meaningful loaded (non-empty K)
                loaded = self.cim.getCameraInfo()
                if loaded and any(loaded.k):
                    self.cam_info = loaded
                    self.get_logger().info(f"Loaded CameraInfo from {args.info_url}")
                else:
                    self.get_logger().warn(f"CameraInfo loaded from {args.info_url} is empty; using default intrinsics.")
                    self.use_defaults = True
            else:
                self.get_logger().warn(f"Invalid CameraInfo URL: {args.info_url}. Using default intrinsics.")
                self.use_defaults = True
        elif args.info_url and not HAS_CIM:
            self.get_logger().warn("camera_info_manager not available; publishing default intrinsics.")
            self.use_defaults = True
        else:
            # No info URL provided → use defaults
            self.use_defaults = True
            if self.pub_info is not None:
                self.get_logger().info("No --info-url provided; publishing default CameraInfo with built-in intrinsics.")

        # Build and open the GStreamer pipeline
        gst = make_gst_pipeline(args.host, args.port, args.width, args.height)
        self.get_logger().info(f"Opening stream: {gst}")
        self.cap = cv2.VideoCapture(gst, cv2.CAP_GSTREAMER)
        if not self.cap.isOpened():
            self.get_logger().error("Failed to open GStreamer pipeline. "
                                    "Check host/port, that the Pi is streaming, and that OpenCV has GStreamer.")
            sys.exit(1)

        # Timer to poll frames
        self.timer = self.create_timer(1.0 / self.rate_hz, self.loop_once)

    def _make_default_camera_info(self, width: int, height: int) -> CameraInfo:
        """
        Build a CameraInfo message from the default K and D for the current frame size.
        """
        ci = CameraInfo()
        ci.header.frame_id = self.frame_id
        ci.width = int(width)
        ci.height = int(height)

        # Intrinsic K (flattened row-major list)
        ci.k = self.DEFAULT_K.flatten().tolist()

        # Rectification matrix (identity)
        ci.r = [1.0, 0.0, 0.0,
                0.0, 1.0, 0.0,
                0.0, 0.0, 1.0]

        # Projection matrix P = [K | 0] for monocular camera
        fx = self.DEFAULT_K[0, 0]
        fy = self.DEFAULT_K[1, 1]
        cx = self.DEFAULT_K[0, 2]
        cy = self.DEFAULT_K[1, 2]
        ci.p = [fx, 0.0, cx, 0.0,
                0.0, fy, cy, 0.0,
                0.0, 0.0, 1.0, 0.0]

        # Distortion
        ci.distortion_model = self.DEFAULT_DISTORTION_MODEL
        ci.d = self.DEFAULT_D.astype(float).tolist()

        return ci

    def loop_once(self):
        ok, frame = self.cap.read()
        if not ok or frame is None:
            # If your environment lacks warn_throttle, replace with a simple warn or rate-limit manually.
            try:
                self.get_logger().warn_throttle(5.0, "No frame received from TCP stream")
            except Exception:
                self.get_logger().warn("No frame received from TCP stream")
            return

        stamp = self.get_clock().now().to_msg()
        try:
            msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f"cv2_to_imgmsg failed: {e}")
            return

        msg.header.stamp = stamp
        msg.header.frame_id = self.frame_id
        self.pub_img.publish(msg)

        # Publish camera info (from URL if valid, else from defaults)
        if self.pub_info is not None:
            if self.cam_info is not None and not self.use_defaults:
                ci = CameraInfo()
                ci.header.stamp = stamp
                ci.header.frame_id = self.frame_id
                ci.height = msg.height
                ci.width = msg.width
                ci.k = list(self.cam_info.k)
                ci.d = list(self.cam_info.d)
                ci.r = list(self.cam_info.r)
                ci.p = list(self.cam_info.p)
                ci.distortion_model = self.cam_info.distortion_model
            else:
                ci = self._make_default_camera_info(msg.width, msg.height)
                ci.header.stamp = stamp

            self.pub_info.publish(ci)

    def destroy_node(self):
        try:
            if hasattr(self, 'cap') and self.cap and self.cap.isOpened():
                self.cap.release()
        finally:
            super().destroy_node()


def main():
    parser = argparse.ArgumentParser(description="Receive H.264 over TCP and publish ROS2 Image/CameraInfo")
    parser.add_argument('--host', required=True, help='Pi IP or hostname')
    parser.add_argument('--port', type=int, default=8888)
    parser.add_argument('--topic', default='/camera/image_raw')
    parser.add_argument('--info-topic', default='/camera/camera_info',
                        help='Set empty to disable CameraInfo publishing')
    parser.add_argument('--info-url', default='/root/xalo_ws/src/tcp_cam/config/calibration.yaml',
                        help='camera_info_manager URL, e.g. file:///path/calibration.yaml')
    parser.add_argument('--camera-name', default='tcp_camera')
    parser.add_argument('--frame-id', default='camera_link')
    parser.add_argument('--width', type=int, default=1280, help='(optional) expected width after decode')
    parser.add_argument('--height', type=int, default=720, help='(optional) expected height after decode')
    parser.add_argument('--rate', type=float, default=60.0, help='Publish loop rate; keep >= FPS')
    args = parser.parse_args()

    rclpy.init()
    node = TcpH264ToRos(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

