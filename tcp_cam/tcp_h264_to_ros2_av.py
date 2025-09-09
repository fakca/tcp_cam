#!/usr/bin/env python3
import argparse
import socket
import av
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge

try:
    from camera_info_manager import CameraInfoManager
    HAS_CIM = True
except Exception:
    HAS_CIM = False


class TcpH264ToRosAV(Node):
    def __init__(self, args):
        super().__init__('tcp_h264_to_ros')
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5
        )
        self.pub_img = self.create_publisher(Image, args.topic, qos)
        self.pub_info = self.create_publisher(CameraInfo, args.info_topic, qos) if args.info_topic else None
        self.bridge = CvBridge()
        self.frame_id = args.frame_id

        # CameraInfo
        self.cam_info = None
        if args.info_url and HAS_CIM:
            cim = CameraInfoManager(cname=args.camera_name, url=args.info_url)
            if cim.validateURL(args.info_url):
                cim.loadCameraInfo()
                self.cam_info = cim.getCameraInfo()
                self.get_logger().info(f"Loaded CameraInfo from {args.info_url}")
            else:
                self.get_logger().warn(f"Invalid CameraInfo URL: {args.info_url}")
        elif args.info_url and not HAS_CIM:
            self.get_logger().warn("camera_info_manager not available; skipping CameraInfo.")

        # Connect TCP socket to the Pi
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.connect((args.host, args.port))
        self.sock_file = self.sock.makefile('rb', buffering=0)

        # Open AV container on the socket stream
        # format='h264' tells PyAV to expect Annex B H.264 bytestream
        self.container = av.open(self.sock_file, format='h264', mode='r', options={"flags": "low_delay"})
        self.stream = self.container.add_stream(template=None) if False else None  # placeholder

        # Spin using a timer to pull frames
        self.timer = self.create_timer(0.0, self.read_once)  # as fast as possible

    def read_once(self):
        try:
            for packet in self.container.demux():
                for frame in packet.decode():
                    # Convert to BGR
                    img = frame.to_ndarray(format='bgr24')
                    stamp = self.get_clock().now().to_msg()
                    msg = self.bridge.cv2_to_imgmsg(img, encoding='bgr8')
                    msg.header.stamp = stamp
                    msg.header.frame_id = self.frame_id
                    self.pub_img.publish(msg)

                    if self.cam_info and self.pub_info is not None:
                        ci = CameraInfo()
                        ci.header.stamp = stamp
                        ci.header.frame_id = self.frame_id
                        ci.height, ci.width = img.shape[0], img.shape[1]
                        ci.k = self.cam_info.k
                        ci.d = list(self.cam_info.d)
                        ci.r = self.cam_info.r
                        ci.p = self.cam_info.p
                        ci.distortion_model = self.cam_info.distortion_model
                        self.pub_info.publish(ci)
                    return  # process one frame per timer tick
        except Exception as e:
            self.get_logger().warn(f"Decode/stream hiccup: {e}")

    def destroy_node(self):
        try:
            if hasattr(self, 'container') and self.container:
                self.container.close()
            if hasattr(self, 'sock_file') and self.sock_file:
                self.sock_file.close()
            if hasattr(self, 'sock') and self.sock:
                self.sock.close()
        finally:
            super().destroy_node()


def main():
    parser = argparse.ArgumentParser(description="Receive H.264 over TCP via PyAV and publish ROS2 Image/CameraInfo")
    parser.add_argument('--host', required=True)
    parser.add_argument('--port', type=int, default=8888)
    parser.add_argument('--topic', default='/camera/image_raw')
    parser.add_argument('--info-topic', default='/camera/camera_info')
    parser.add_argument('--info-url', default='/home/fuat/ros2_ws/src/tcp_cam/config/calibration.yaml')
    parser.add_argument('--camera-name', default='tcp_camera')
    parser.add_argument('--frame-id', default='camera_link')
    args = parser.parse_args()

    rclpy.init()
    node = TcpH264ToRosAV(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
