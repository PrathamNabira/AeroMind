"""Launch file for the aeromind pipeline.

Launches:
1. ros_gz_bridge — bridges Gazebo camera to ROS2
2. yolo_detector — runs YOLOv8 on camera images
3. brain_node — orchestrates LLM + PX4 control

All tunable node parameters are loaded from config/params.yaml in the
installed package share.

Prerequisites (run in separate terminals):
- PX4 SITL: cd PX4-Autopilot && make px4_sitl gz_x500_mono_cam
- uXRCE-DDS: MicroXRCEAgent udp4 -p 8888
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node


def generate_launch_description():
    params_file = os.path.join(
        get_package_share_directory('aeromind'), 'config', 'params.yaml'
    )

    return LaunchDescription([
        # --- Gazebo camera bridge ---
        ExecuteProcess(
            cmd=[
                'ros2', 'run', 'ros_gz_bridge', 'parameter_bridge',
                '/camera@sensor_msgs/msg/Image@gz.msgs.Image',
            ],
            output='screen',
        ),

        # --- YOLO detection node ---
        Node(
            package='aeromind',
            executable='yolo_detector',
            name='yolo_detector',
            output='screen',
            parameters=[params_file],
        ),

        # --- Brain node ---
        Node(
            package='aeromind',
            executable='brain_node',
            name='brain_node',
            output='screen',
            parameters=[params_file],
        ),
    ])
