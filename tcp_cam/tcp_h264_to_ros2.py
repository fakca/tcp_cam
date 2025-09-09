#!/usr/bin/env python3
import argparse
import sys
import time

import cv2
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


# def make_gst_pipeline(host: str, port: int, width: int = None, height: int = None) -> str:
#     """
#     GStreamer pipeline to receive raw H.264 over TCP and decode to BGR frames for OpenCV.
#     rpicam-vid emits Annex B H.264 straight over TCP, which this handles.
#     """
#     caps = ""
#     if width and height:
#         # Downstream caps after decode (optional; helps appsink sizing)
#         caps = f" ! video/x-raw,format=BGR,width={width},height={height}"
#     pipeline = (
#         f"tcpclientsrc host={host} port={port} "
#         f"! h264parse "
#         f"! avdec_h264 "
#         f"! videoconvert"
#         f"{caps} "
#         f"! appsink drop=true max-buffers=1 sync=false"
#     )
#     return pipeline
def make_gst_pipeline(host: str, port: int, width: int = None, height: int = None) -> str:
    """
    Receive raw H.264 over TCP and decode to BGR.
    Caps declare Annex B (byte-stream) with AU alignment.
    """
    # Don’t force width/height caps here; let decoder negotiate.
    # If you really want to fix size, do it after videoconvert with videoscale + caps.
    pipeline = (
        f"tcpclientsrc host={host} port={port} "
        f"! queue "
        f"! video/x-h264,stream-format=byte-stream,alignment=au "
        f"! h264parse "
        f"! avdec_h264 "
        f"! videoconvert "
        f"! appsink drop=true max-buffers=1 sync=false"
    )
    return pipeline



class TcpH264ToRos(Node):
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

        # Optional CameraInfo
        self.cam_info = None
        if args.info_url and HAS_CIM:
            cim_name = args.camera_name if args.camera_name else "tcp_camera"
            self.cim = CameraInfoManager(cname=cim_name, url=args.info_url)
            if self.cim.validateURL(args.info_url):
                self.cim.loadCameraInfo()
                self.cam_info = self.cim.getCameraInfo()
                self.get_logger().info(f"Loaded CameraInfo from {args.info_url}")
            else:
                self.get_logger().warn(f"Invalid CameraInfo URL: {args.info_url}")
        elif args.info_url and not HAS_CIM:
            self.get_logger().warn("camera_info_manager not available; skipping CameraInfo publishing.")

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

    def loop_once(self):
        ok, frame = self.cap.read()
        if not ok or frame is None:
            # Stream may have hiccuped—log once in a while
            self.get_logger().warn_throttle(5.0, "No frame received from TCP stream")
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

        # Publish camera info if available
        if self.cam_info and self.pub_info is not None:
            ci = CameraInfo()
            ci.header.stamp = stamp
            ci.header.frame_id = self.frame_id
            ci.height = msg.height
            ci.width = msg.width
            ci.k = self.cam_info.k
            ci.d = list(self.cam_info.d)
            ci.r = self.cam_info.r
            ci.p = self.cam_info.p
            ci.distortion_model = self.cam_info.distortion_model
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
    parser.add_argument('--info-url', default='',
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
