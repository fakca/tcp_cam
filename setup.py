from setuptools import setup

package_name = 'tcp_cam'

setup(
    name=package_name,
    version='0.1.2',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
         ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='you',
    maintainer_email='you@example.com',
    description='TCP H.264 camera client publishing ROS2 Image/CameraInfo',
    license='Apache-2.0',
    entry_points={
    'console_scripts': [
        'tcp_h264_to_ros2 = tcp_cam.tcp_h264_to_ros2:main',
        'tcp_h264_to_ros2_av = tcp_cam.tcp_h264_to_ros2_av:main',
    ],
},

)
