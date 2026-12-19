#!/usr/bin/env python3
"""Select camera or LiDAR steering and publish one vehicle command."""

import argparse
from dataclasses import dataclass
import math
import signal
import sys
import time

import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import Odometry, Path
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from visualization_msgs.msg import Marker

from camera_lane_node import LIDAR_X, scan_clear


CAMERA_COMMAND = '/hybrid/camera_drive'
LIDAR_COMMAND = '/hybrid/lidar_drive'
CAMERA_PATH = '/lane/path'
SCAN_TIMEOUT = 0.25
COMMAND_TIMEOUT = 0.25
CAMERA_LOSS_TIME = 0.55
STABLE_SAMPLES = 3
MAX_ACCELERATION = 3.0
VEHICLE_WIDTH = 0.34
MIN_GATE_WIDTH = VEHICLE_WIDTH + 2 * 0.08


def scan_points(scan):
    distances = np.asarray(scan.ranges)
    if not distances.size or not math.isfinite(scan.angle_increment) or scan.angle_increment == 0:
        return np.empty((0, 2))
    bearings = scan.angle_min + np.arange(distances.size) * scan.angle_increment
    valid = np.isfinite(distances) & (distances >= scan.range_min) & (distances <= scan.range_max)
    return np.column_stack((distances[valid] * np.cos(bearings[valid]),
                            distances[valid] * np.sin(bearings[valid])))


def planner_path_clear(scan, points, distance):
    """Validate the LiDAR planner polyline in the scan frame."""
    obstacles = scan_points(scan)
    obstacles = obstacles[obstacles[:, 0] >= 0.0]
    if not len(obstacles):
        return False
    path = np.vstack(([-LIDAR_X, 0.0], points))
    remaining = distance + LIDAR_X
    for start, end in zip(path, path[1:]):
        segment = end - start
        length = float(np.linalg.norm(segment))
        if length <= 1e-6:
            continue
        covered = min(remaining, length)
        travel = np.clip((obstacles - start) @ (segment / length), 0.0, covered)
        closest = start + travel[:, None] * (segment / length)
        if np.any(np.linalg.norm(obstacles - closest, axis=1) < VEHICLE_WIDTH / 2 + 0.07):
            return False
        remaining -= covered
        if remaining <= 1e-6:
            return True
    return False


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    yaw: float


class TurnCounter:
    """Confirm each turn only after the vehicle has straightened and moved on."""

    def __init__(self):
        self.previous_pose = None
        self.straight_start = None
        self.bend_angle = 0.0
        self.turning = False
        self.direction = 0
        self.completed = 0

    def update(self, pose, speed, yaw_rate):
        previous, self.previous_pose = self.previous_pose, pose
        if previous is None or speed < 0.05:
            return

        curvature = abs(yaw_rate / speed)
        if curvature >= 0.44:
            self.turning = True
        if not self.turning:
            return
        self.bend_angle += math.remainder(pose.yaw - previous.yaw, 2 * math.pi)
        if curvature > 0.24:
            self.straight_start = None
            return
        if self.straight_start is None:
            self.straight_start = pose
        start = self.straight_start
        along = (pose.x - start.x) * math.cos(start.yaw) + (pose.y - start.y) * math.sin(start.yaw)
        if along < 0.08:
            return

        if abs(self.bend_angle) >= math.radians(50):
            direction = 1 if self.bend_angle > 0 else -1
            if direction != self.direction:
                self.direction, self.completed = direction, 0
            self.completed += 1
        self.straight_start = None
        self.bend_angle = 0.0
        self.turning = False


@dataclass(frozen=True)
class Entrance:
    start: float
    center: float
    target: float
    width: float
    yaw: float = 0.0


def find_entrance(scan, route):
    """Find a pair of LiDAR clusters that the current route passes between."""
    points = scan_points(scan)
    if len(points) < 10:
        return None
    points[:, 0] += LIDAR_X
    x, y = points.T
    points = points[(0.05 < x) & (x <= 2.2) & (np.abs(y) <= 1.4)]
    if len(points) < 10:
        return None

    breaks = np.flatnonzero(np.linalg.norm(np.diff(points, axis=0), axis=1) > 0.14) + 1
    clusters = [g for g in np.split(points, breaks) if len(g) >= 5]
    left_groups = [g for g in clusters if np.min(g[:, 1]) > 0.12]
    right_groups = [g for g in clusters if np.max(g[:, 1]) < -0.12]
    candidates = []
    for left in left_groups:
        for right in right_groups:
            start = max(left[:, 0].min(), right[:, 0].min())
            stop = min(left[:, 0].max(), right[:, 0].max(), start + 0.40)
            if stop - start < 0.22:
                continue
            left_edge = left[(left[:, 0] >= start) & (left[:, 0] <= stop), 1]
            right_edge = right[(right[:, 0] >= start) & (right[:, 0] <= stop), 1]
            if min(len(left_edge), len(right_edge)) < 4:
                continue
            inner_left = float(np.percentile(left_edge, 20))
            inner_right = float(np.percentile(right_edge, 80))
            width = inner_left - inner_right
            center = (inner_left + inner_right) / 2
            if width >= MIN_GATE_WIDTH:
                gate = Entrance(float(start), center, float(stop), width)
                if path_enters_gate(route, gate):
                    candidates.append(gate)
    if candidates:
        return min(candidates, key=lambda gate: gate.start + abs(gate.center))
    return find_fragmented_entrance(points, route)


def find_fragmented_entrance(points, route):
    """Fit facing pipe surfaces even when each is split into several returns."""
    best = None
    best_score = -math.inf
    for degrees in range(-24, 25, 6):
        yaw = math.radians(degrees)
        c, s = math.cos(yaw), math.sin(yaw)
        basis = np.array([[c, -s], [s, c]])
        rotated = points @ basis
        sides = []
        for sign in (-1, 1):
            bands = []
            for offset in np.arange(0.24, 1.17, 0.08):
                band = rotated[np.abs(rotated[:, 1] - sign * offset) < 0.08]
                if len(band) >= 10 and np.ptp(band[:, 0]) >= 0.32:
                    bands.append(band)
            sides.append(bands)
        for right in sides[0]:
            for left in sides[1]:
                start = max(right[:, 0].min(), left[:, 0].min())
                stop = min(right[:, 0].max(), left[:, 0].max())
                if stop - start < 0.28:
                    continue
                left_band = left[(left[:, 0] >= start) & (left[:, 0] <= stop)]
                right_band = right[(right[:, 0] >= start) & (right[:, 0] <= stop)]
                if min(len(left_band), len(right_band)) < 8:
                    continue
                support = min(len(np.unique(np.floor(band[:, 0] / 0.12))) for band in (left_band, right_band))
                if support < 3:
                    continue
                inner_left = float(np.percentile(left_band[:, 1], 20))
                inner_right = float(np.percentile(right_band[:, 1], 80))
                width = inner_left - inner_right
                if not MIN_GATE_WIDTH <= width <= 1.60:
                    continue
                center = (inner_left + inner_right) / 2
                mouth = np.array([start, center]) @ basis.T
                if mouth[0] <= 0.0:
                    continue
                aim = np.array([min(start + 0.48, stop), center]) @ basis.T
                score = stop - start + 0.10 * support - 0.30 * abs(center) - 0.12 * abs(yaw)
                if score > best_score:
                    gate = Entrance(float(mouth[0]), float(aim[1]), float(aim[0]), width, yaw)
                    if path_enters_gate(route, gate):
                        best_score, best = score, gate
    return best


def path_enters_gate(points, gate):
    """Check where the planner crosses the entrance and reaches inside it."""
    c, s = math.cos(gate.yaw), math.sin(gate.yaw)
    corridor = (points + [LIDAR_X - gate.target, -gate.center]) @ np.array([[c, -s], [s, c]])
    clearance = (gate.width - VEHICLE_WIDTH) / 2 - 0.06
    mouth = (gate.start - gate.target) / c
    for along in (mouth, 0.0):
        if along < corridor[0, 0]:
            if abs(corridor[0, 1]) > clearance:
                return False
            continue
        for (x0, y0), (x1, y1) in zip(corridor, corridor[1:]):
            if x0 <= along <= x1 and x1 > x0:
                y = y0 + (y1 - y0) * (along - x0) / (x1 - x0)
                if abs(y) > clearance:
                    return False
                break
        else:
            return False
    return True


class ModeSelection:
    def __init__(self, now):
        self.mode = 'wait'
        self.started = now
        self.path_time = None
        self.last_good_path = None
        self.camera_rearmed = True
        self.camera_samples = 0
        self.path_valid_now = False
        self.scan_time = None
        self.scan_stamp = None

    def camera_path(self, valid, now):
        if self.path_time is None or now - self.path_time > CAMERA_LOSS_TIME:
            self.camera_samples = 0
        self.path_time = now
        self.path_valid_now = valid
        if valid:
            self.camera_samples = min(self.camera_samples + 1, STABLE_SAMPLES)
            self.last_good_path = now
        elif self.last_good_path is None or now - self.last_good_path > CAMERA_LOSS_TIME:
            # Short gaps keep the count: the camera node holds its last path for this long.
            self.camera_samples = 0

    def lidar_scan(self, scan, now):
        stamp = (scan.header.stamp.sec, scan.header.stamp.nanosec)
        if stamp <= (0, 0) or stamp == self.scan_stamp:
            return False
        if self.fresh_scan(now) and stamp < self.scan_stamp:
            return False
        self.scan_stamp = stamp
        self.scan_time = now
        return True

    def fresh_scan(self, now):
        return self.scan_time is not None and now - self.scan_time <= SCAN_TIMEOUT

    def valid_camera_path(self, now):
        """A camera path seen within CAMERA_LOSS_TIME: the camera may keep driving on it."""
        return (self.camera_samples > 0 and self.last_good_path is not None
                and now - self.path_time <= CAMERA_LOSS_TIME
                and now - self.last_good_path <= CAMERA_LOSS_TIME)

    def fresh_camera_path(self, now):
        """The latest camera frame itself has a path (an empty frame allows the LiDAR handoff)."""
        return self.path_valid_now and self.valid_camera_path(now)

    def select(self, now, camera_ready, entrance_ready):
        if (not self.camera_rearmed and self.last_good_path is not None
                and now - self.last_good_path >= CAMERA_LOSS_TIME):
            self.camera_rearmed = True
        if self.mode == 'camera' and entrance_ready:
            self.mode = 'lidar'
            self.camera_rearmed = False
        elif self.camera_rearmed and camera_ready and self.camera_samples >= STABLE_SAMPLES:
            self.mode = 'camera'
        elif self.mode == 'wait' and entrance_ready and not camera_ready and now - self.started >= CAMERA_LOSS_TIME:
            self.mode = 'lidar'
        return self.mode


class DriveArbiter(Node):
    def __init__(self, drive, stop_distance=1.20):
        super().__init__('camera_lidar_arbiter')
        self.last_tick = time.monotonic()
        self.last_speed = 0.0
        self.selection = ModeSelection(self.last_tick)
        self.commands = {}
        self.stop_distance = stop_distance
        self.turns = TurnCounter()
        self.odom_stamp = (0, 0)
        self.latest_scan = None
        self.gate = None
        self.gate_samples = 0
        self.lidar_path = None
        self.entrance_block = 'not checked yet'
        self.last_wait_reason = None
        self.last_wait_log = 0.0
        self.mode_pub = self.create_publisher(String, '/hybrid/mode', 1)
        self.preview_pub = self.create_publisher(AckermannDriveStamped, '/hybrid/drive_preview', 1)
        self.drive_pub = self.create_publisher(AckermannDriveStamped, '/drive', 1) if drive else None
        self.create_subscription(AckermannDriveStamped, CAMERA_COMMAND,
                                 lambda msg: self.receive('camera', msg), 1)
        self.create_subscription(AckermannDriveStamped, LIDAR_COMMAND,
                                 lambda msg: self.receive('lidar', msg), 1)
        self.create_subscription(Path, CAMERA_PATH, self.receive_path, 1)
        self.create_subscription(LaserScan, '/scan', self.receive_scan, qos_profile_sensor_data)
        self.create_subscription(Marker, '/waypoint_line', self.receive_lidar_path, 1)
        self.create_subscription(Odometry, '/odom', self.receive_odom, qos_profile_sensor_data)
        self.create_timer(0.05, self.tick)
        self.create_timer(0.25, self.publish_mode)
        self.get_logger().info(f'Camera priority; vehicle drive enabled: {drive}')

    def receive(self, source, msg):
        if math.isfinite(msg.drive.speed) and math.isfinite(msg.drive.steering_angle):
            self.commands[source] = (time.monotonic(), msg.drive)

    def receive_path(self, msg):
        self.selection.camera_path(bool(msg.poses), time.monotonic())

    def receive_lidar_path(self, msg):
        if msg.ns != 'waypoint_path':
            return
        points = np.asarray([(p.x, p.y) for p in msg.points])
        if msg.action == Marker.ADD and len(points) >= 2 and np.isfinite(points).all():
            self.lidar_path = (time.monotonic(), msg.header.frame_id, points)
        else:
            self.lidar_path = None

    def receive_odom(self, msg):
        stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        if stamp <= self.odom_stamp:
            return
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        v, yaw_rate = msg.twist.twist.linear.x, msg.twist.twist.angular.z
        if not all(map(math.isfinite, (p.x, p.y, yaw, v, yaw_rate))):
            return
        self.odom_stamp = stamp
        if self.selection.mode == 'camera':
            completed = self.turns.completed
            self.turns.update(Pose(p.x, p.y, yaw), v, yaw_rate)
            if self.turns.completed != completed:
                self.get_logger().info(f'Camera corners completed: {self.turns.completed}/2')

    def receive_scan(self, msg):
        now = time.monotonic()
        gap_in_scans = not self.selection.fresh_scan(now)
        if not self.selection.lidar_scan(msg, now):
            return
        self.latest_scan = msg
        lidar = self.fresh_command('lidar', now)
        route = self.fresh_lidar_path(now)
        if self.selection.mode == 'lidar' or lidar is None or lidar.speed <= 0 or route is None:
            self.gate, self.gate_samples = None, 0
            return
        gate = find_entrance(msg, route)
        if (gap_in_scans or self.gate is None or gate is None
                or abs(self.gate.start - gate.start) > 0.25
                or abs(self.gate.center - gate.center) > 0.20
                or abs(self.gate.yaw - gate.yaw) > math.radians(15)):
            self.gate_samples = 0
        self.gate = gate
        if gate is not None:
            self.gate_samples = min(self.gate_samples + 1, STABLE_SAMPLES)

    def publish_mode(self):
        self.mode_pub.publish(String(data=self.selection.mode))

    def fresh_command(self, source, now):
        record = self.commands.get(source)
        return record[1] if record is not None and now - record[0] <= COMMAND_TIMEOUT else None

    def fresh_lidar_path(self, now):
        if self.lidar_path is None or self.latest_scan is None:
            return None
        received, frame, points = self.lidar_path
        if now - received <= COMMAND_TIMEOUT and frame == self.latest_scan.header.frame_id:
            return points
        return None

    def entrance_ready(self, now, lidar):
        """True when the LiDAR may take over; otherwise self.entrance_block says why."""
        self.entrance_block = self.entrance_check(now, lidar)
        return self.entrance_block is None

    def entrance_check(self, now, lidar):
        if lidar is None or lidar.speed <= 0:
            return 'LiDAR follower is not commanding a forward speed'
        if not self.selection.fresh_scan(now):
            return 'no fresh LiDAR scan'
        if self.gate is None:
            return 'no LiDAR entrance (gate) on the planned route'
        # A moving handoff can use the entrance in the latest scan. At startup,
        # require a stable entrance before letting LiDAR move the car.
        if self.selection.mode == 'wait' and self.gate_samples < STABLE_SAMPLES:
            return f'entrance not stable yet ({self.gate_samples}/{STABLE_SAMPLES} scans)'
        points = self.fresh_lidar_path(now)
        scan, gate = self.latest_scan, self.gate
        if points is None:
            return 'no fresh LiDAR planner path'
        if not path_enters_gate(points, gate):
            return f'planned route does not pass through the {gate.width:.2f} m entrance'
        if not scan_clear(scan, lidar.steering_angle, min(self.stop_distance, 0.65)):
            return (f'obstacle on the steering arc ({math.degrees(lidar.steering_angle):+.0f} deg) '
                    f'within {min(self.stop_distance, 0.65):.2f} m')
        inside_distance = math.hypot(gate.target, gate.center) - LIDAR_X
        clear_distance = max(self.stop_distance, inside_distance)
        if not planner_path_clear(scan, points, clear_distance):
            return f'obstacle on the planned route within {clear_distance:.2f} m'
        return None

    def log_wait_reason(self, now, camera_ready):
        """Explain a start that stays in 'wait' (once per change, at most every 2 s)."""
        if camera_ready:
            reason = None
        else:
            camera = 'camera path not stable/command not ready' if self.selection.fresh_camera_path(now) else 'no camera path'
            reason = f'{camera}; LiDAR start blocked: {self.entrance_block}'
        if reason and (reason != self.last_wait_reason or now - self.last_wait_log >= 2.0):
            self.get_logger().warn(f'Waiting to start: {reason}')
            self.last_wait_log = now
        self.last_wait_reason = reason

    def tick(self):
        now = time.monotonic()
        camera = self.fresh_command('camera', now)
        lidar = self.fresh_command('lidar', now)
        previous = self.selection.mode
        camera_path = self.selection.valid_camera_path(now)
        # Handoff and camera (re)entry use the latest frame, as before; driving in camera
        # mode also rides through brief empty frames on the camera node's held path.
        camera_ready = self.selection.fresh_camera_path(now) and camera is not None and camera.speed > 0
        handoff = previous != 'lidar' and not camera_ready and self.entrance_ready(now, lidar)
        mode = self.selection.select(now, camera_ready, handoff)
        if mode == 'wait':
            self.log_wait_reason(now, camera_ready)
        if mode == 'camera' and previous != 'camera':
            self.turns = TurnCounter()

        command = AckermannDriveStamped()
        command.header.stamp = self.get_clock().now().to_msg()
        command.header.frame_id = 'base_link'
        speed = steer = 0.0
        source = camera if mode == 'camera' and camera_path else None
        if mode == 'lidar' and self.selection.fresh_scan(now):
            source = lidar
        if source is not None:
            speed, steer = source.speed, source.steering_angle
        max_increase = MAX_ACCELERATION * min(now - self.last_tick, 0.10)
        command.drive.speed = min(max(0.0, speed), self.last_speed + max_increase)
        command.drive.steering_angle = steer
        if mode != previous:
            if mode == 'lidar':
                reason = 'camera command unavailable' if self.selection.fresh_camera_path(now) else 'no camera path'
                self.get_logger().info(f'Mode: {previous} -> lidar ({reason}, gap {self.gate.width:.2f} m)')
            else:
                self.get_logger().info(f'Mode: {previous} -> {mode}')
            self.publish_mode()

        self.last_tick, self.last_speed = now, command.drive.speed
        self.preview_pub.publish(command)
        if self.drive_pub:
            if self.count_publishers(self.drive_pub.topic_name) == 1:
                self.drive_pub.publish(command)
            else:
                self.get_logger().error('Extra /drive publisher; stop the standalone follower',
                                        throttle_duration_sec=1.0)

    def close(self):
        if self.drive_pub and rclpy.ok() and self.count_publishers(self.drive_pub.topic_name) == 1:
            stop = AckermannDriveStamped()
            stop.header.stamp = self.get_clock().now().to_msg()
            self.drive_pub.publish(stop)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--drive', action='store_true', help='Publish actual /drive commands')
    parser.add_argument('--stop-distance', type=float, default=1.20)
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])
    if not 0.5 <= args.stop_distance <= 2.0:
        parser.error('Invalid LiDAR stop distance')

    def terminate(_signum, _frame):
        raise KeyboardInterrupt

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGINT, terminate)
    signal.signal(signal.SIGTERM, terminate)
    node = DriveArbiter(args.drive, args.stop_distance)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
