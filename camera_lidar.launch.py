"""Start camera, LiDAR follower and the camera-priority drive selector."""

from pathlib import Path
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration


MODELS = Path(__file__).resolve().parent
HOME_DIR = MODELS.parent
CAMERA_PYTHON = HOME_DIR / 'f1tenth_data/.mobilesam-venv/bin/python'
LIDAR_NODE = HOME_DIR / 'f1tenth_wall_gap_follow1/gap_follow/reactive_node_cjy.py'
# Real-car calibration (car width, steering limit, min speed, ...). Without it the node runs on sim defaults.
LIDAR_PARAMS = HOME_DIR / 'f1tenth_wall_gap_follow1/scripts/f1car_params.yaml'
LIDAR_SPEED = MODELS / 'lidar_speed_overrides.yaml'  # hybrid-only speed step, applied after LIDAR_PARAMS


def start_nodes(context):
    drive = LaunchConfiguration('drive').perform(context) == 'true'
    camera = [
        str(CAMERA_PYTHON), str(MODELS / 'camera_lane_calibrate.py'), '--run', '--drive', '--ignore-lidar',
        '--speed', LaunchConfiguration('camera_speed'),
        '--ros-args', '-r', '/drive:=/hybrid/camera_drive',
    ]
    lidar = [
        sys.executable, str(LIDAR_NODE),
        '--ros-args', '-r', '/drive:=/hybrid/lidar_drive',
        '--params-file', str(LIDAR_PARAMS),
        '--params-file', str(LIDAR_SPEED),
        '-p', ['max_speed:=', LaunchConfiguration('lidar_max_speed')],
    ]
    arbiter = [
        sys.executable, str(MODELS / 'camera_lidar_arbiter.py'),
        '--stop-distance', LaunchConfiguration('camera_stop_distance'),
    ]
    if drive:
        arbiter.append('--drive')
    return [
        ExecuteProcess(cmd=camera, name='camera_follower', output='screen'),
        ExecuteProcess(cmd=lidar, name='lidar_follower', output='screen'),
        ExecuteProcess(cmd=arbiter, name='drive_arbiter', output='screen'),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('drive', default_value='false', choices=['false', 'true'],
                              description='Enable vehicle /drive output'),
        DeclareLaunchArgument('camera_speed', default_value='1.32', description='Camera speed in m/s'),
        DeclareLaunchArgument('camera_stop_distance', default_value='1.20',
                              description='LiDAR path clearance distance for the camera-to-LiDAR handoff in m'),
        DeclareLaunchArgument('lidar_max_speed', default_value='1.57', description='LiDAR speed ceiling in m/s'),
        OpaqueFunction(function=start_nodes),
    ])
