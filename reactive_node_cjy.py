#!/usr/bin/env python3
"""
[노드 개요]
- 노드명: reactive_node_cjy
- 핵심 기능: 장애물 거리 기반 웨이포인트 라인 생성 + 넓은 쪽 우선 + Pure Pursuit 추종
- 기준 LiDAR: YDLIDAR TES (드라이버에서 시야각 270° = ±135° 로 제한)

[2026_IFAC 스택에서 가져온 기법] (동적 장애물 추적/상대차/추월 로직은 제외)
1. 속도 비례 L1 룩어헤드          L1 = l1_offset + l1_speed_gain * v        (control_map_node)
2. 자전거 역모델 조향(언더스티어)  δ = atan(L·κ) + K_us·κ·v²,  κ = 2 sinη / L1
3. 그립 속도 캡                    v ≤ sqrt(a_lat_max / κ_L1)                 (U1 grip clamp)
4. 곡률 사전감속 + 조향권한 캡     v ≤ min_i sqrt(v_cap_i² + 2·a_pre·s_i)     (control_loop 1.5)
5. 제동거리 속도 캡                v ≤ sqrt(2·a_brake·(d_front − d_stop))
6. 비대칭 속도 rate limiter        가속은 천천히, 감속은 빠르게              (longitudinal_safety)
7. 회피 여유 기반 속도 제한        경로 최소 여유가 작을수록 감속           (applyAvoidanceVelocityLimit)
8. 회피 방향 commitment            넓은 쪽 판단이 몇 프레임 연속일 때만 전환 (P0 commitment)
9. 입력 지연(stale) 시 정지         스캔이 끊기면 정지 명령                   (AGENTS 안전 규칙)
10. 가림 영역 = 장애물 취급         거리 급변 경계 뒤를 가상 장애물로 채움      (unknown ≠ free)
11. 뒤쪽 사각지대 기억             최근 0.8 s 점을 odom으로 옮겨 차체 측면 보호에 사용
"""
import math
import signal
import numpy as np
from scipy.spatial import cKDTree
import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rclpy.qos import qos_profile_sensor_data
from rclpy.executors import ExternalShutdownException
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from ackermann_msgs.msg import AckermannDriveStamped
from visualization_msgs.msg import Marker
from geometry_msgs.msg import Point


class ReactiveFollowGap(Node):
    def __init__(self):
        super().__init__('reactive_node_cjy')

        # ROS 2 파라미터 (재빌드 없이 --ros-args -p 로 튜닝 가능)
        self.declare_parameters(
            namespace='',
            parameters=[
                # ── 차량/LiDAR ──
                ('wheelbase', 0.324),
                ('car_half_width', 0.17),
                ('safety_margin', 0.38),
                ('hard_collision_radius', 0.32),   # 경로 중심~장애물 '최소' 거리 = 차폭/2(0.17) + 0.15 [m]. 이보다 가까우면 강한 감점
                                                   #  (선호 이격은 car_half_width + safety_margin = 0.55: 여유 있으면 30cm 이상 확보)
                ('max_lidar_range', 6.0),          # 경로 계획용 거리 상한 [m]
                ('lidar_fov_deg', 270.0),          # LiDAR 전체 시야각 (YDLIDAR TES, 270° 제한)
                ('fov_deg', 115.0),                # 경로 계획에 쓰는 좌우 반시야각 (LiDAR 반시야각 이내로 클립)
                # ── 룩어헤드 ──
                ('min_lookahead', 0.45),
                ('max_lookahead', 1.65),
                ('l1_offset', 0.60),               # [m]  L1 = offset + gain·v
                ('l1_speed_gain', 0.35),           # [s]
                # ── 조향 ──
                ('max_steering_angle', 24.0),      # Degree
                ('steering_alpha', 0.92),
                ('understeer_gradient', 0.01),     # K_us [rad/(m/s²)]. 0이면 순수 Pure Pursuit
                ('side_guard_gap', 0.20),          # 차체 옆면~장애물 간격이 이보다 작으면 반발 [m]
                ('side_block_gap', 0.12),          # 더 좁은 쪽 간격이 이보다 작으면 그쪽으로 조향 금지 [m]
                ('side_block_margin', 0.05),       # 조향 금지는 반대쪽보다 이만큼 더 좁을 때만 [m] (0은 벽 쪽 간격 악화)
                ('memory_time', 0.8),              # 뒤쪽 사각지대용 장애물 기억 시간 [s] (odom 필요)
                ('lidar_x_from_base', 0.27),       # odom 기준점(base_link)~LiDAR 전방 거리 [m] (시뮬 0.275)
                ('side_repulsion_gain', 0.60),
                ('body_front_from_lidar', 0.30),   # 측면 보호 영역 앞끝(LiDAR 기준) = 앞범퍼 + 여유 [m]
                ('body_rear_from_lidar', 0.50),    # LiDAR 기준 차체 뒤끝까지 [m]
                ('lidar_to_rear_axle', 0.27),      # LiDAR~뒤차축 거리 [m] (Pure Pursuit 기준점, 시뮬 0.45)
                ('shadow_depth', 0.50),            # 가려진 영역(장애물 뒤)을 채울 깊이 [m]
                ('shadow_disparity', 0.30),        # 이웃 빔 거리차가 이보다 크면 가림 경계로 판단 [m]
                ('min_valid_ratio', 0.25),         # 유효 측정 비율이 이보다 낮으면 센서 이상 → 정지
                ('side_commit_frames', 3),         # 넓은 쪽 방향 전환에 필요한 연속 프레임 수
                # ── 속도 ──
                ('min_speed', 0.75),
                ('max_speed', 2.60),
                ('creep_speed', 0.40),             # 안전 캡이 min_speed 아래로 내릴 때의 하한
                ('tight_lookahead', 0.60),         # 좁은 통로(경로 여유 < 목표)에서 룩어헤드 상한 [m]
                ('tight_speed', 1.80),             # 좁은 통로 최고 속도 [m/s]
                ('tight_clearance', 0.39),         # 경로 여유가 이보다 작으면 좁은 통로 모드 [m] (차폭/2 + 0.22)
                ('gap_speed_clearance', 0.47),     # 경로 여유가 이 이상이면 여유 기반 감속 없음 [m] (차폭/2 + 0.30)
                ('side_speed_gap', 0.20),          # 차체 옆 간격이 이 이상이면 측면 감속 없음 [m]
                ('lateral_resolution', 0.025),     # 경로 횡방향 후보 간격 [m]
                ('planner_mode', 'dp'),            # 'dp' = 전체 경로 최적화, 'greedy' = 기존 구간별 선택
                ('body_heading_length', 0.29),     # 경로가 비스듬할 때 차체가 옆으로 더 차지하는 길이(차체 길이/2) [m]
                ('max_lateral_accel', 3.0),        # 그립 한계 [m/s²]
                ('prebrake_decel', 1.5),           # 곡률 사전감속 감속도 [m/s²]
                ('brake_decel', 3.0),              # 전방 제동거리 계산용 감속도 [m/s²]
                ('max_accel', 3.0),                # 속도 명령 상승률 [m/s²]
                ('max_decel', 8.0),                # 속도 명령 하강률 [m/s²]
                ('front_stop_distance', 0.25),     # 정면(±10°) 이 거리 이내면 정지
                # ── 급회전 대체 동작 (정면이 막힌 코너: DP 경로는 앞쪽 슬라이스 구조라 90° 회전을 못 만든다) ──
                ('sharp_turn_enable', True),
                ('sharp_turn_trigger', 0.90),      # 차폭 통로 정면 장애물이 LiDAR 기준 이 거리 이내 [m]
                ('sharp_front_sector_deg', 35.0),  # 이 정면 부채꼴이 전부 닫혀 있어야 함 (장애물 하나는 제외)
                ('sharp_front_closed', 1.40),      # 정면 부채꼴 80% 거리가 이보다 작으면 '막힘' [m]
                ('sharp_open_min', 1.20),          # 옆(40~120°) 트인 쪽 깊이 최소값 [m]
                ('sharp_open_margin', 0.40),       # 트인 쪽 깊이가 정면보다 이만큼 더 깊어야 함 [m]
                ('sharp_hold_frames', 5),          # 방향 유지 프레임 수 (흔들림 방지)
                ('sharp_trigger_speed_gain', 0.50),  # 시작 거리 = sharp_turn_trigger + gain·v [s]  (빨리 오면 일찍 꺾기)
                ('sharp_closed_speed_gain', 0.40),   # '정면 닫힘' 기준 = sharp_front_closed + gain·v [s]
                ('sharp_front_percentile', 80.0),    # '정면 닫힘' 판정에 쓰는 정면 부채꼴 거리 백분위 (낮을수록 비스듬한 코너 출구에 덜 속음)
                ('sharp_depth_valid_only', False),   # True: 트인 쪽 깊이에서 무효 빔을 0 대신 제외 (반사 약한 먼 벽 때문에 트임이 순간 사라지는 것 방지)
                ('sharp_sector_release_margin', 0.30),  # 정면 부채꼴로 해제할 때 기준(closed)보다 더 멀어야 하는 여유 [m]
                ('sharp_release_mode', 'either'),    # 급회전 해제 조건: either=정면 통로 또는 부채꼴이 열리면, front=정면 통로가 열려야, both=둘 다 열려야
                ('sharp_turn_speed', 0.75),          # 급회전(최대 조향) 중 속도 [m/s]. 반경은 속도와 무관 (0.75 → 횡가속 ~0.7 m/s²)
                ('corner_approach_margin', 1.00),    # 시작 거리 + 이 거리 안에서 정면 통로가 막히고 옆이 트였으면 creep 까지 선형 감속 [m]
                # ── 속도: 경로 여유 감속은 가까운 구간만 (먼 끝의 좁은 곳 때문에 미리 멈칫하지 않게) ──
                ('gap_near_enable', True),         # False 면 기존처럼 경로 전체(2.35 m) 최소 여유 사용
                ('gap_horizon_base', 0.60),        # 감속 판단 구간 = base + time·v [m]
                ('gap_horizon_time', 0.60),        # [s]
                ('gap_horizon_min', 1.00),         # 최소 구간 [m]
                ('steer_speed_reduction', 0.80),   # 기본 속도의 조향각 감속 계수 (1 - k·|δ|/δmax)
                # ── 입력 ──
                ('odom_topic', '/odom'),           # 실측 속도. 없으면 직전 명령 속도 사용 (시뮬: /ego_racecar/odom)
                ('scan_timeout', 0.30),            # [s] 스캔이 이 시간 이상 끊기면 정지
            ]
        )
        self.load_params()

        self.scan_sub = self.create_subscription(LaserScan, '/scan', self.scan_callback, qos_profile_sensor_data)
        self.odom_sub = self.create_subscription(Odometry, self.odom_topic, self.odom_callback, qos_profile_sensor_data)
        self.drive_pub = self.create_publisher(AckermannDriveStamped, '/drive', 10)
        self.path_marker_pub = self.create_publisher(Marker, '/waypoint_line', 10)
        self.target_marker_pub = self.create_publisher(Marker, '/lookahead_point', 10)

        self.slice_distances = np.linspace(0.35, 2.35, 11)
        self.y_candidates = np.arange(-2.40, 2.40 + 1e-6, self.lateral_resolution)

        self.prev_steer = 0.0
        self.last_speed_cmd = 0.0
        self.last_cmd_time = None
        self.last_scan_time = None
        self.odom_speed = None
        self.odom_time = None
        self.committed_sign = 0.0
        self.pending_sign = 0.0
        self.pending_count = 0
        self.odom_pose = None          # (x, y, yaw) base_link in odom frame
        self.memory = []               # [(t, Nx2 points in odom frame)]
        self.last_memory_t = -1e9
        self.sharp_sign = 0.0          # 급회전 대체 동작 방향 (+왼쪽, -오른쪽, 0 = 꺼짐)
        self.last_slice_clears = None  # (슬라이스 x, 경로 여유) — 속도용 가까운 구간 여유 계산
        self.corner_speed_cap = float('inf')   # 닫힌 코너 접근 감속 (sharp_turn_sign 에서 갱신)
        self.sharp_hold = 0

        self.watchdog = self.create_timer(0.05, self.watchdog_callback)
        self.get_logger().info('Wall-Safe + Wide-Side + IFAC control (YDLIDAR TES, 270deg) Started!')

    def load_params(self):
        gp = lambda n: self.get_parameter(n).value
        self.wheelbase = float(gp('wheelbase'))
        self.car_half_width = float(gp('car_half_width'))
        self.safety_margin = float(gp('safety_margin'))
        self.hard_collision_radius = float(gp('hard_collision_radius'))
        self.max_lidar_range = float(gp('max_lidar_range'))
        lidar_half_fov = float(gp('lidar_fov_deg')) / 2.0
        self.fov_limit = math.radians(min(float(gp('fov_deg')), lidar_half_fov))
        self.min_lookahead = float(gp('min_lookahead'))
        self.max_lookahead = float(gp('max_lookahead'))
        self.l1_offset = float(gp('l1_offset'))
        self.l1_speed_gain = float(gp('l1_speed_gain'))
        self.max_steer_angle = math.radians(float(gp('max_steering_angle')))
        self.steer_alpha = float(gp('steering_alpha'))
        self.k_us = max(0.0, float(gp('understeer_gradient')))
        self.side_guard_gap = max(1e-3, float(gp('side_guard_gap')))
        self.side_block_gap = float(gp('side_block_gap'))
        self.side_block_margin = max(0.0, float(gp('side_block_margin')))
        self.memory_time = max(0.0, float(gp('memory_time')))
        self.lidar_x_from_base = float(gp('lidar_x_from_base'))
        self.side_rep_gain = float(gp('side_repulsion_gain'))
        self.body_front = float(gp('body_front_from_lidar'))
        self.body_rear = float(gp('body_rear_from_lidar'))
        self.lidar_to_rear = max(0.0, float(gp('lidar_to_rear_axle')))
        self.shadow_depth = max(0.0, float(gp('shadow_depth')))
        self.shadow_disparity = float(gp('shadow_disparity'))
        self.min_valid_ratio = float(gp('min_valid_ratio'))
        self.side_commit_frames = max(1, int(gp('side_commit_frames')))
        self.min_speed = float(gp('min_speed'))
        self.max_speed = float(gp('max_speed'))
        self.creep_speed = float(gp('creep_speed'))
        self.tight_lookahead = float(gp('tight_lookahead'))
        self.tight_speed = float(gp('tight_speed'))
        self.tight_clearance = float(gp('tight_clearance'))
        self.gap_speed_clearance = float(gp('gap_speed_clearance'))
        self.side_speed_gap = max(0.05, float(gp('side_speed_gap')))
        self.lateral_resolution = max(0.01, float(gp('lateral_resolution')))
        self.planner_mode = str(gp('planner_mode'))
        self.body_heading_length = max(0.0, float(gp('body_heading_length')))
        self.max_lat_accel = max(0.1, float(gp('max_lateral_accel')))
        self.prebrake_decel = max(0.1, float(gp('prebrake_decel')))
        self.brake_decel = max(0.1, float(gp('brake_decel')))
        self.max_accel = max(0.0, float(gp('max_accel')))
        self.max_decel = max(0.0, float(gp('max_decel')))
        self.front_stop_distance = float(gp('front_stop_distance'))
        self.sharp_enable = bool(gp('sharp_turn_enable'))
        self.sharp_trigger = float(gp('sharp_turn_trigger'))
        self.sharp_front_sector = math.radians(float(gp('sharp_front_sector_deg')))
        self.sharp_front_closed = float(gp('sharp_front_closed'))
        self.sharp_open_min = float(gp('sharp_open_min'))
        self.sharp_open_margin = float(gp('sharp_open_margin'))
        self.sharp_hold_frames = max(1, int(gp('sharp_hold_frames')))
        self.sharp_trig_gain = max(0.0, float(gp('sharp_trigger_speed_gain')))
        self.sharp_closed_gain = max(0.0, float(gp('sharp_closed_speed_gain')))
        self.corner_margin = max(0.0, float(gp('corner_approach_margin')))
        self.sharp_turn_speed = float(gp('sharp_turn_speed'))
        self.sharp_front_pct = float(np.clip(float(gp('sharp_front_percentile')), 1.0, 99.0))
        self.sharp_depth_valid_only = bool(gp('sharp_depth_valid_only'))
        self.sharp_sector_release_margin = float(np.clip(float(gp('sharp_sector_release_margin')), 0.0, 2.0))
        self.sharp_release_mode = str(gp('sharp_release_mode')).strip().lower()
        if self.sharp_release_mode not in ('either', 'front', 'both'):
            raise ValueError(f"sharp_release_mode must be either/front/both, got {self.sharp_release_mode!r}")
        self.gap_near_enable = bool(gp('gap_near_enable'))
        self.gap_horizon_base = float(gp('gap_horizon_base'))
        self.gap_horizon_time = max(0.0, float(gp('gap_horizon_time')))
        self.gap_horizon_min = float(gp('gap_horizon_min'))
        self.steer_speed_reduction = float(np.clip(float(gp('steer_speed_reduction')), 0.0, 1.0))
        self.odom_topic = str(gp('odom_topic'))
        self.scan_timeout = float(gp('scan_timeout'))

    # ─────────────────────────── 입력 ───────────────────────────
    def now_sec(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def odom_callback(self, msg: Odometry):
        self.odom_speed = abs(float(msg.twist.twist.linear.x))
        self.odom_time = self.now_sec()
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.odom_pose = (float(p.x), float(p.y), yaw)

    def current_speed(self):
        """실측 속도(odom, 0.2s 이내) 우선, 없으면 직전 명령 속도."""
        if self.odom_time is not None and self.now_sec() - self.odom_time < 0.2:
            return self.odom_speed
        return self.last_speed_cmd

    def watchdog_callback(self):
        """[IFAC 안전 규칙] 입력이 끊기면 정지."""
        if self.last_scan_time is None:
            return
        if self.now_sec() - self.last_scan_time > self.scan_timeout and self.last_speed_cmd > 0.0:
            self.get_logger().warn('스캔 입력 지연 → 정지', throttle_duration_sec=1.0)
            self.last_speed_cmd = 0.0
            self.publish_drive(self.prev_steer, 0.0)

    def preprocess_lidar(self, msg: LaserScan):
        ranges = np.array(msg.ranges, dtype=np.float32)
        # YDLIDAR는 무효 측정값을 0으로 발행 → range_min 미만/NaN/inf는 최대거리로 처리
        range_min = max(float(msg.range_min), 0.03)
        invalid = ~np.isfinite(ranges) | (ranges < range_min)
        self.valid_ratio = 1.0 - float(np.mean(invalid))
        ranges = np.where(invalid, self.max_lidar_range, ranges)
        ranges = np.minimum(ranges, self.max_lidar_range)
        padded = np.pad(ranges, (1, 1), mode='edge')
        ranges = np.minimum(np.minimum(padded[:-2], padded[1:-1]), padded[2:])
        angles = msg.angle_min + np.arange(len(ranges)) * msg.angle_increment

        # 전체 270° (차체 옆/뒤 보호용) 와 계획용 시야각(±fov_deg)을 분리
        self.full_ranges, self.full_angles = ranges, angles
        self.full_valid = ~invalid                      # 무효(0) 빔은 '트인 공간'으로 보지 않기 위해 보관
        valid_mask = (angles >= -self.fov_limit) & (angles <= self.fov_limit)
        ranges, angles = ranges[valid_mask], angles[valid_mask]
        pts_x, pts_y = ranges * np.cos(angles), ranges * np.sin(angles)
        sx, sy = self.shadow_points(ranges, angles)
        return np.concatenate([pts_x, sx]), np.concatenate([pts_y, sy]), ranges, angles

    def shadow_points(self, ranges, angles):
        """[가림 영역 처리] 거리가 급변하는 경계(가까운 쪽 점) 뒤로 shadow_depth만큼 가상 장애물 점을 추가.
        LiDAR는 장애물의 앞면만 보므로, 뒤쪽 숨은 부분을 빈 공간으로 보고 경로가 파고드는 것을 막는다."""
        if self.shadow_depth <= 0.0 or len(ranges) < 2:
            return np.zeros(0), np.zeros(0)
        diff = np.diff(ranges)
        jump = np.flatnonzero(np.abs(diff) > self.shadow_disparity)
        if len(jump) == 0:
            return np.zeros(0), np.zeros(0)
        near_idx = np.where(diff[jump] > 0, jump, jump + 1)          # 경계에서 가까운 쪽 빔
        far_r = np.where(diff[jump] > 0, ranges[jump + 1], ranges[jump])
        r0 = ranges[near_idx]
        keep = r0 < 3.0                                                 # 계획 범위 안의 경계만
        near_idx, far_r, r0 = near_idx[keep], far_r[keep], r0[keep]
        steps = np.arange(0.1, self.shadow_depth + 1e-6, 0.1)
        rr = r0[:, None] + steps[None, :]
        valid = rr < far_r[:, None] - 0.05                              # 뒤쪽 실제 측정점을 넘지 않게
        aa = np.broadcast_to(angles[near_idx][:, None], rr.shape)
        rr, aa = rr[valid], aa[valid]
        return rr * np.cos(aa), rr * np.sin(aa)

    def lidar_pose(self):
        """odom 프레임에서 LiDAR 위치/방향. odom이 없거나 오래되면 None."""
        if self.odom_pose is None or self.odom_time is None or self.now_sec() - self.odom_time > 0.2:
            return None
        x, y, yaw = self.odom_pose
        return x + self.lidar_x_from_base * math.cos(yaw), y + self.lidar_x_from_base * math.sin(yaw), yaw

    def update_memory(self):
        """[사각지대 보완] LiDAR(±135°)는 차체 뒤 모서리 옆을 못 본다. 최근 스캔의 근거리 점을
        odom 좌표로 잠깐 기억했다가 현재 좌표로 되돌려 차체 측면 보호에 사용한다 (정적 장애물 가정)."""
        lp = self.lidar_pose()
        now = self.now_sec()
        self.memory = [(t, pts) for t, pts in self.memory if now - t <= self.memory_time]
        if lp is None or self.memory_time <= 0.0:
            self.memory = []
            return np.zeros((0, 2))
        lx, ly, lyaw = lp
        c, s = math.cos(lyaw), math.sin(lyaw)
        # 저장 (최대 25 Hz): 전방~측면 근거리 점만
        if now - self.last_memory_t >= 0.04:
            r, a = self.full_ranges, self.full_angles
            x, y = r * np.cos(a), r * np.sin(a)
            m = (x > -0.3) & (x < 1.5) & (np.abs(y) < 1.0)
            wx, wy = lx + c * x[m] - s * y[m], ly + s * x[m] + c * y[m]
            self.memory.append((now, np.stack([wx, wy], 1)))
            self.last_memory_t = now
        if not self.memory:
            return np.zeros((0, 2))
        W = np.concatenate([pts for _, pts in self.memory])
        dx, dy = W[:, 0] - lx, W[:, 1] - ly
        return np.stack([c * dx + s * dy, -s * dx + c * dy], 1)      # 현재 LiDAR 좌표

    def body_side_gaps(self, mem_pts=None):
        """270° 스캔 + 기억 점에서 차체 옆면(LiDAR 기준 x ∈ [-rear, front])과 장애물 사이 횡간격 (좌, 우).
        차체 사각형 안쪽에 찍힌 점(실차의 자기 차체 반사)은 무시한다."""
        r, a = self.full_ranges, self.full_angles
        x, y = r * np.cos(a), r * np.sin(a)
        side = np.abs(a) >= math.radians(30.0)
        x, y = x[side], y[side]
        if mem_pts is not None and len(mem_pts):
            x = np.concatenate([x, mem_pts[:, 0]]); y = np.concatenate([y, mem_pts[:, 1]])
        zone = (x >= -self.body_rear) & (x <= self.body_front)
        gap = np.abs(y) - self.car_half_width
        zone &= gap > -0.2 * self.car_half_width          # 자기 차체 반사 제거
        left = zone & (y > 0.0)
        right = zone & (y < 0.0)
        g_l = float(np.min(gap[left])) if np.any(left) else self.max_lidar_range
        g_r = float(np.min(gap[right])) if np.any(right) else self.max_lidar_range
        return max(g_l, 0.0), max(g_r, 0.0)

    def speed_path_clearance(self, path_min_clear, v):
        """속도 제한용 경로 여유: 지금 속도로 곧 지나갈 가까운 구간(base + time·v, 최소 horizon_min)의 최소 여유.
        관측 안 된 곳(-1)은 제외 (정면 장애물은 v_brake, 곡률은 v_curv 가 따로 막는다).
        기존 방식(경로 전체 2.35 m)은 먼 끝의 좁은 곳 때문에 지금 속도를 미리 깎아 멈칫거렸다."""
        if not self.gap_near_enable or self.last_slice_clears is None:
            return path_min_clear
        xs, cs = self.last_slice_clears
        if len(xs) == 0:
            return path_min_clear
        horizon = max(self.gap_horizon_min, self.gap_horizon_base + self.gap_horizon_time * max(v, 0.0))
        sel = (xs <= horizon) & (cs >= 0.0)
        return float(np.min(cs[sel])) if np.any(sel) else path_min_clear

    def sharp_turn_sign(self, v=0.0):
        """[급회전 대체 동작] 정면이 벽으로 막히고 옆으로 깊게 트였으면 그 방향(+1 왼쪽 / -1 오른쪽), 아니면 0.
        DP 경로는 앞쪽 슬라이스마다 옆으로 0.28~0.36 m 만 움직일 수 있어 90° 코너에서 벽을 뚫는 경로를 낸다.
        조건: (1) 차폭 통로 정면이 sharp_turn_trigger 이내 (2) 정면 ±sector 전체가 닫힘 (장애물 하나면 옆이 트여 제외)
              (3) 옆(40~120°) 깊이가 sharp_open_min 이상이고 정면보다 sharp_open_margin 더 깊음.
        (1)(2) 거리는 속도에 비례해 늘어난다 (고정 거리면 빨리 들어올수록 늦게 반응 → 2026-11-27 코너 접촉).
        같은 코너가 (시작 거리 + corner_approach_margin) 안에 보이면 corner_speed_cap 으로 미리 감속한다."""
        self.corner_speed_cap = float('inf')
        if not self.sharp_enable:
            return 0.0
        trig = self.sharp_trigger + self.sharp_trig_gain * max(v, 0.0)
        closed = self.sharp_front_closed + self.sharp_closed_gain * max(v, 0.0)
        r = np.where(self.full_valid, self.full_ranges, 0.0)       # 무효 빔 = 깊이 0 (보수적)
        a = self.full_angles
        ok = self.full_valid
        x, y = r * np.cos(a), r * np.sin(a)
        corridor = ok & (x > 0.0) & (np.abs(y) < self.car_half_width + 0.05)
        front_block = float(np.min(x[corridor])) if np.any(corridor) else self.max_lidar_range
        sector = ok & (np.abs(a) <= self.sharp_front_sector)
        front_far = float(np.percentile(r[sector], self.sharp_front_pct)) if np.count_nonzero(sector) > 10 else self.max_lidar_range

        def depth(lo, hi):
            m = (a >= math.radians(lo)) & (a <= math.radians(hi))
            if np.count_nonzero(m) < 10:
                return 0.0
            rr = r[m]
            w = max(1, int(round(math.radians(10.0) / max(abs(a[1] - a[0]), 1e-4))))
            if len(rr) <= w:
                return float(np.percentile(rr, 30))
            if self.sharp_depth_valid_only:
                # 무효 빔은 제외하고 창의 30% 값. 창의 절반 이상이 측정돼야 인정 (전부 무효인 곳을 '트임'으로 보지 않음)
                q = np.where(ok[m], self.full_ranges[m], np.nan)
                win = np.sort(np.lib.stride_tricks.sliding_window_view(q, w), axis=1)
                k = np.sum(np.isfinite(win), axis=1)
                idx = np.clip(np.round(0.3 * (k - 1)).astype(int), 0, w - 1)
                vals = win[np.arange(len(win)), idx]
                vals[k < w // 2] = 0.0
                return float(np.max(vals))
            win = np.lib.stride_tricks.sliding_window_view(rr, w)   # 10° 창의 30% 값 → 좁은 틈/잡음 배제
            return float(np.max(np.percentile(win, 30, axis=1)))
        d_l, d_r = depth(40.0, 120.0), depth(-120.0, -40.0)

        best, sign = (d_l, 1.0) if d_l >= d_r else (d_r, -1.0)
        side_open = best >= self.sharp_open_min and best >= front_far + self.sharp_open_margin
        # 코너 접근 감속: 정면 통로가 (시작 거리 + margin) 안에서 막히고 옆이 트였으면 creep 까지 선형 감속.
        # '정면 닫힘'(front_far)은 보지 않는다 — 비스듬한 바깥벽이면 너무 늦게 켜짐 (감속은 안전 쪽이라 느슨하게)
        if side_open and front_block < trig + self.corner_margin:
            ratio = float(np.clip((front_block - trig) / max(self.corner_margin, 1e-3), 0.0, 1.0))
            v_low = max(self.creep_speed, self.sharp_turn_speed)
            self.corner_speed_cap = v_low + (self.max_speed - v_low) * ratio
        blocked = front_block < trig and front_far < closed
        if self.sharp_sign != 0.0:
            # 유지 중: 정면이 충분히 열리면 해제, 아니면 같은 방향 유지
            front_open = front_block > trig + 0.30
            sector_open = front_far > closed + self.sharp_sector_release_margin
            release = {'either': front_open or sector_open, 'front': front_open,
                       'both': front_open and sector_open}[self.sharp_release_mode]
            if release:
                self.sharp_hold -= 1
                if self.sharp_hold <= 0:
                    self.sharp_sign = 0.0
            else:
                self.sharp_hold = self.sharp_hold_frames
            return self.sharp_sign
        if not blocked:
            return 0.0
        if side_open:
            self.sharp_sign, self.sharp_hold = sign, self.sharp_hold_frames
            self.get_logger().info(f'급회전 {"왼쪽" if sign > 0 else "오른쪽"}: 정면 {front_block:.2f} m (시작 {trig:.2f}), '
                                   f'정면부채꼴 {front_far:.2f} m (기준 {closed:.2f}), 트인 쪽 {best:.2f} m, v {v:.2f}',
                                   throttle_duration_sec=0.5)
            return sign
        return 0.0

    # ─────────────────────────── 경로 생성 ───────────────────────────
    def evaluate_wider_side(self, ranges, angles):
        center_mask = np.abs(angles) <= math.radians(28.0)
        center_min = float(np.min(ranges[center_mask])) if np.any(center_mask) else self.max_lidar_range
        if center_min > 2.4:
            return 0.0, 0.0

        left_mask = (angles > math.radians(8.0)) & (angles <= math.radians(85.0))
        right_mask = (angles < -math.radians(8.0)) & (angles >= -math.radians(85.0))
        left_space = float(np.mean(np.minimum(ranges[left_mask], 3.5) ** 1.4)) if np.any(left_mask) else 0.0
        right_space = float(np.mean(np.minimum(ranges[right_mask], 3.5) ** 1.4)) if np.any(right_mask) else 0.0

        diff = left_space - right_space
        total = max(left_space + right_space, 1e-3)
        dominance = float(np.clip(abs(diff) / (0.40 * total), 0.0, 1.0))
        return (1.0 if diff >= 0.0 else -1.0), dominance

    def commit_side(self, sign, dominance):
        """[IFAC P0 commitment] 회피 방향은 반대 판단이 N프레임 연속일 때만 전환 → 좌우 흔들림 방지."""
        if dominance <= 0.05:
            self.pending_count = 0
            return self.committed_sign, dominance
        if self.committed_sign == 0.0 or sign == self.committed_sign:
            self.committed_sign = sign
            self.pending_count = 0
            return sign, dominance
        if sign == self.pending_sign:
            self.pending_count += 1
        else:
            self.pending_sign, self.pending_count = sign, 1
        if self.pending_count >= self.side_commit_frames:
            self.committed_sign = sign
            self.pending_count = 0
        return self.committed_sign, dominance

    def obstacle_score(self, clear):
        """여유 거리 → 점수 (기존 greedy와 같은 구간 함수)."""
        hard = self.hard_collision_radius
        desired = self.car_half_width + self.safety_margin
        return np.where(clear < hard, -200.0 * (hard - clear) - 40.0,
                        np.where(clear < desired, -25.0 * (desired - clear) + clear * 2.0,
                                 np.minimum(clear, 1.8) * 4.5))

    def generate_waypoint_line_dp(self, pts_x, pts_y, preferred_sign, dominance, ranges=None, angles=None):
        """[DP 경로 계획] 모든 슬라이스를 한 번에 최적화 (Viterbi).
        - 구간별 greedy와 달리 앞에 올 장애물을 미리 반영해 일찍 옆으로 이동한다.
        - 차체 방향 페널티: 경로가 비스듬하면 차체가 옆으로 L·|sinφ| 만큼 더 차지하므로
          유효 여유 = min(도착점 여유, 구간 중점 여유) − L·|sinφ| 로 평가 → 장애물 옆은 평행하게 통과.
        """
        Y = self.y_candidates
        C = len(Y)
        res = self.lateral_resolution
        i0 = int(np.argmin(np.abs(Y)))                       # y=0 (차량 위치) 인덱스
        Yh = Y[0] + np.arange(2 * C - 1) * (res / 2.0)       # 중점용 반 해상도 격자: index = ia + ib

        roi = (pts_x >= -0.15) & (pts_x <= 2.80) & (np.abs(pts_y) <= 3.0)
        ox, oy = pts_x[roi], pts_y[roi]
        tree = cKDTree(np.stack([ox, oy], 1)) if len(ox) else None

        # 관측 범위 제약: 후보점이 그 방향의 스캔 거리 안쪽(실제로 본 빈 공간)이어야 유효
        #  (벽 너머처럼 안 보이는 곳을 '여유가 큰 곳'으로 착각해 경로를 내는 것 방지)
        vis_r = vis_a = None
        if ranges is not None and len(ranges) > 1:
            vis_a, vis_r = angles, ranges

        def clear_at(x, ys):
            if tree is None:
                c = np.full(len(ys), self.max_lidar_range)
            else:
                c, _ = tree.query(np.stack([np.full(len(ys), x), ys], 1), k=1, distance_upper_bound=2.0)
                c = np.minimum(c, self.max_lidar_range)
            if vis_r is not None:
                th = np.arctan2(ys, x); rho = np.hypot(x, ys)
                inside = (th >= vis_a[0]) & (th <= vis_a[-1])
                r_at = np.interp(th, vis_a, vis_r)
                unseen = (~inside) | (rho > r_at - 0.05)
                c = np.where(unseen, -1.0, c)      # 관측 안 된 곳: 여유 음수 → 사실상 금지
            return c

        xs = [0.0] + [float(v) for v in self.slice_distances]
        hard = self.hard_collision_radius
        Lh = self.body_heading_length
        dI = np.arange(C)
        # 시작: 차량 위치(i0)에서만 출발
        V = np.full(C, -1e12); V[i0] = 0.0
        back = []
        node_clears = []
        for j in range(1, len(xs)):
            x_prev, x = xs[j - 1], xs[j]
            dx = x - x_prev
            max_step = 0.36 if x > 0.6 else 0.28
            kmax = int(round(max_step / res))
            node_c = clear_at(x, Y)
            mid_c = clear_at(0.5 * (x_prev + x), Yh)
            node_clears.append(node_c)
            # 전이 행렬 (a: 이전, b: 현재) — 밴드 |a-b| ≤ kmax
            A = dI[:, None]; B = dI[None, :]
            band = np.abs(A - B) <= kmax
            dy = (B - A) * res
            sin_phi = np.abs(dy) / np.hypot(dx, dy)
            eff = np.minimum(node_c[None, :], mid_c[np.clip(A + B, 0, 2 * C - 2)]) - Lh * sin_phi
            sc = self.obstacle_score(eff)
            if dominance > 0.05:
                side = np.where(Y * preferred_sign > 0.0, 1.1, -1.2) * dominance * np.minimum(np.abs(Y), 1.2)
                sc = sc + np.where(eff >= hard, side[None, :], 0.0)
            sc = sc - 0.28 * np.abs(dy)
            total = np.where(band, V[:, None] + sc, -1e12)
            bp = np.argmax(total, axis=0)
            V = total[bp, dI]
            back.append(bp)
        # 역추적
        idx = int(np.argmax(V))
        path_idx = [idx]
        for bp in reversed(back[1:]):
            idx = int(bp[idx]); path_idx.append(idx)
        path_idx.reverse()
        waypoints = [(0.0, 0.0)] + [(xs[k + 1], float(Y[i])) for k, i in enumerate(path_idx)]
        slice_clears = [float(node_clears[k][i]) for k, i in enumerate(path_idx)]
        self.last_slice_clears = (np.array(xs[1:], dtype=float), np.array(slice_clears, dtype=float))
        path_min_clear = float(min(slice_clears))
        return np.array(waypoints, dtype=np.float32), path_min_clear

    def generate_waypoint_line(self, pts_x, pts_y, preferred_sign, dominance):
        """슬라이스별 최적 횡위치 탐색. 후보 전체를 벡터화해 원래 루프 버전과 같은 결과를 더 빠르게 계산."""
        desired_clearance = self.car_half_width + self.safety_margin
        waypoints = [(0.0, 0.0)]
        clearances = []
        prev_x, prev_y = 0.0, 0.0

        roi_mask = (pts_x >= -0.15) & (pts_x <= 2.80) & (np.abs(pts_y) <= 3.0)
        obs_x, obs_y = pts_x[roi_mask], pts_y[roi_mask]
        has_obs = len(obs_x) > 0

        for target_x in self.slice_distances:
            target_x = float(target_x)
            max_step_dy = 0.36 if target_x > 0.6 else 0.28
            cand_idx = np.where(np.abs(self.y_candidates - prev_y) <= max_step_dy)[0]
            if len(cand_idx) == 0:
                break
            cand_y = self.y_candidates[cand_idx]

            if has_obs:
                # 점 여유: 후보점 ↔ 모든 장애물점
                point_clear = np.min(np.hypot(target_x - obs_x[None, :], cand_y[:, None] - obs_y[None, :]), axis=1)
                # 선분 여유: (prev → 후보) 선분 ↔ 주변 장애물점
                seg_mask = (obs_x >= prev_x - 0.35) & (obs_x <= target_x + 0.35)
                sx, sy = obs_x[seg_mask], obs_y[seg_mask]
                if len(sx) > 0:
                    vx = target_x - prev_x
                    vy = cand_y - prev_y                                   # (C,)
                    seg_len_sq = np.maximum(vx * vx + vy * vy, 1e-12)
                    t = ((sx[None, :] - prev_x) * vx + (sy[None, :] - prev_y) * vy[:, None]) / seg_len_sq[:, None]
                    t = np.clip(t, 0.0, 1.0)
                    seg_clear = np.min(np.hypot(sx[None, :] - (prev_x + t * vx),
                                                sy[None, :] - (prev_y + t * vy[:, None])), axis=1)
                else:
                    seg_clear = np.full_like(cand_y, self.max_lidar_range)
                min_clear = np.minimum(point_clear, seg_clear)
            else:
                min_clear = np.full_like(cand_y, self.max_lidar_range)

            hard = self.hard_collision_radius
            obstacle_score = np.where(
                min_clear < hard,
                -200.0 * (hard - min_clear) - 40.0,
                np.where(min_clear < desired_clearance,
                         -25.0 * (desired_clearance - min_clear) + min_clear * 2.0,
                         np.minimum(min_clear, 1.8) * 4.5))

            wide_side_bonus = np.zeros_like(cand_y)
            if dominance > 0.05:
                side = np.where(cand_y * preferred_sign > 0.0, 1.1, -1.2)
                wide_side_bonus = np.where(min_clear >= hard, side * dominance * np.minimum(np.abs(cand_y), 1.2), 0.0)

            total = obstacle_score + wide_side_bonus - 0.28 * np.abs(cand_y - prev_y)
            best = int(np.argmax(total))
            prev_x, prev_y = target_x, float(cand_y[best])
            waypoints.append((prev_x, prev_y))
            clearances.append(float(min_clear[best]))

        path_min_clear = min(clearances) if clearances else self.max_lidar_range
        self.last_slice_clears = (np.array([w[0] for w in waypoints[1:]], dtype=float), np.array(clearances, dtype=float))
        return np.array(waypoints, dtype=np.float32), path_min_clear

    # ─────────────────────────── 조향 ───────────────────────────
    def compute_adaptive_lookahead(self, ranges, angles, waypoints, v):
        front_mask = np.abs(angles) <= math.radians(28.0)
        front_min_dist = float(np.min(ranges[front_mask])) if np.any(front_mask) else self.max_lidar_range
        lateral_dev = float(np.max(np.abs(waypoints[:, 1]))) if len(waypoints) > 1 else 0.0

        # 기존: 전방 개방도·경로 휨 기반
        openness = np.clip((front_min_dist - 0.45) / 1.8, 0.0, 1.0)
        curv_pen = np.clip(lateral_dev / 0.9, 0.0, 0.75)
        ratio = np.clip(openness - 0.65 * curv_pen, 0.0, 1.0)
        ld_geom = self.min_lookahead + (self.max_lookahead - self.min_lookahead) * ratio
        # [IFAC] 속도 비례 L1. 빠를수록 멀리 봐서 횡진동 억제. 둘 중 짧은 쪽(장애물 근접 시 우선)
        ld_speed = float(np.clip(self.l1_offset + self.l1_speed_gain * v, self.min_lookahead, self.max_lookahead))
        return min(ld_geom, ld_speed), front_min_dist

    def pure_pursuit_on_waypoints(self, waypoints, lookahead_dist, v):
        """[IFAC] L1 유도 + 정상상태 자전거 역모델: δ = atan(L·κ) + K_us·κ·v²  (K_us=0이면 기존과 동일)."""
        if len(waypoints) < 2:
            return 0.0, waypoints[0], 0.0
        dists = np.hypot(waypoints[:, 0], waypoints[:, 1])
        valid = np.where(dists >= lookahead_dist)[0]
        if len(valid) > 0:
            idx = int(valid[0])
            if idx > 0:
                p1, p2, d1, d2 = waypoints[idx - 1], waypoints[idx], dists[idx - 1], dists[idx]
                target_pt = p1 + np.clip((lookahead_dist - d1) / max(d2 - d1, 1e-5), 0.0, 1.0) * (p2 - p1)
            else:
                target_pt = waypoints[idx]
        else:
            target_pt = waypoints[-1]

        # Pure Pursuit 기하는 뒤차축 기준 (목표점은 LiDAR 좌표 → 뒤차축 좌표로 이동)
        tx, ty = float(target_pt[0]) + self.lidar_to_rear, float(target_pt[1])
        actual_ld = max(math.hypot(tx, ty), 0.18)
        kappa = 2.0 * math.sin(math.atan2(ty, tx)) / actual_ld      # L1 요구 곡률
        steer = math.atan(self.wheelbase * kappa) + self.k_us * kappa * v * v
        return float(np.clip(steer, -self.max_steer_angle, self.max_steer_angle)), target_pt, abs(kappa)

    # ─────────────────────────── 속도 ───────────────────────────
    def curvature_speed_limit(self, waypoints, kappa_l1):
        """[IFAC] 그립 캡 + 조향권한 캡 + 곡률 사전감속."""
        steer_avail = self.max_steer_angle
        limit = self.max_speed

        def cap_for(k):
            if k < 0.05:
                return self.max_speed
            v_cap = math.sqrt(self.max_lat_accel / k)                    # (a) 그립
            if self.k_us > 1e-6:                                          # (b) 조향 권한
                # 반응형 경로는 근거리 목표가 풀락 기하 곡률을 넘는 경우가 잦다(budget ≤ 0).
                # 그때 IFAC처럼 0으로 캡하면 정지해 버리므로 그립 캡만 적용한다.
                budget = steer_avail - math.atan(self.wheelbase * k)
                if budget > 0.0:
                    v_cap = min(v_cap, math.sqrt(budget / (self.k_us * k)))
            return v_cap

        # 현재 추종 곡률 (U1 grip clamp)
        limit = min(limit, cap_for(kappa_l1))
        # 전방 웨이포인트별 도달 곡률 κ_i = 2|y|/d² 와 거리 s_i → v ≤ sqrt(v_cap² + 2·a·s)
        if len(waypoints) > 2:
            x, y = waypoints[1:, 0].astype(float), waypoints[1:, 1].astype(float)
            d2 = x * x + y * y
            k = 2.0 * np.abs(y) / np.maximum(d2, 1e-6)
            seg = np.hypot(np.diff(waypoints[:, 0]), np.diff(waypoints[:, 1]))
            s = np.cumsum(seg)
            for k_i, s_i, d_i in zip(k, s, np.sqrt(d2)):
                if d_i < 0.5:       # 너무 가까운 점은 곡률 추정이 불안정
                    continue
                v_i = cap_for(float(k_i))
                limit = min(limit, math.sqrt(v_i * v_i + 2.0 * self.prebrake_decel * float(s_i)))
        return limit

    def rate_limit_speed(self, target):
        """[IFAC longitudinal_safety] 비대칭 rate limiter: 가속은 max_accel, 감속은 max_decel."""
        now = self.now_sec()
        dt = 0.0 if self.last_cmd_time is None else min(max(now - self.last_cmd_time, 0.0), 0.2)
        self.last_cmd_time = now
        last = self.last_speed_cmd
        if target > last:
            return min(target, last + self.max_accel * dt) if dt > 0.0 else min(target, max(last, self.creep_speed))
        return max(target, last - self.max_decel * dt) if dt > 0.0 else target

    # ─────────────────────────── 출력 ───────────────────────────
    def publish_visualizations(self, waypoints, target_pt, frame_id):
        now = self.get_clock().now().to_msg()
        lm = Marker()
        lm.header.frame_id, lm.header.stamp, lm.ns, lm.id = frame_id, now, 'waypoint_path', 0
        lm.type, lm.action, lm.scale.x = Marker.LINE_STRIP, Marker.ADD, 0.04
        lm.color.r, lm.color.g, lm.color.b, lm.color.a = 0.1, 0.95, 0.2, 1.0
        for wp in waypoints:
            p = Point()
            p.x, p.y, p.z = float(wp[0]), float(wp[1]), 0.05
            lm.points.append(p)
        self.path_marker_pub.publish(lm)

        tm = Marker()
        tm.header.frame_id, tm.header.stamp, tm.ns, tm.id = frame_id, now, 'lookahead_target', 1
        tm.type, tm.action = Marker.SPHERE, Marker.ADD
        tm.pose.position.x, tm.pose.position.y, tm.pose.position.z = float(target_pt[0]), float(target_pt[1]), 0.08
        tm.pose.orientation.w = 1.0
        tm.scale.x = tm.scale.y = tm.scale.z = 0.14
        tm.color.r, tm.color.g, tm.color.b, tm.color.a = 1.0, 0.15, 0.15, 1.0
        self.target_marker_pub.publish(tm)

    def publish_drive(self, steer, speed):
        drive_msg = AckermannDriveStamped()
        drive_msg.header.stamp = self.get_clock().now().to_msg()
        drive_msg.header.frame_id = 'base_link'
        drive_msg.drive.steering_angle = float(steer)
        drive_msg.drive.speed = float(speed)
        self.drive_pub.publish(drive_msg)

    def scan_callback(self, msg: LaserScan):
        if len(msg.ranges) == 0 or msg.angle_increment <= 0.0:
            return
        self.last_scan_time = self.now_sec()

        pts_x, pts_y, ranges, angles = self.preprocess_lidar(msg)
        if len(ranges) == 0:
            return
        # 센서 이상(유효 측정이 거의 없음): 무효값을 '빈 공간'으로 보고 질주하지 않도록 정지
        if self.valid_ratio < self.min_valid_ratio:
            self.get_logger().warn(f'유효 LiDAR 점 {self.valid_ratio*100:.0f}% → 정지', throttle_duration_sec=1.0)
            self.last_speed_cmd = 0.0
            self.last_cmd_time = self.now_sec()
            self.publish_drive(self.prev_steer, 0.0)
            return
        v = self.current_speed()

        # 1. 경로 생성 (넓은 쪽 판단 + commitment)
        raw_sign, dom = self.evaluate_wider_side(ranges, angles)
        pref_sign, dom = self.commit_side(raw_sign, dom)
        if self.planner_mode == 'dp':
            waypoints, path_min_clear = self.generate_waypoint_line_dp(pts_x, pts_y, pref_sign, dom, ranges, angles)
        else:
            waypoints, path_min_clear = self.generate_waypoint_line(pts_x, pts_y, pref_sign, dom)

        # 2. 조향 (속도 비례 L1 + 자전거 역모델)
        ld, front_min = self.compute_adaptive_lookahead(ranges, angles, waypoints, v)
        # 좁은 통로: 경로를 바짝 따라가도록 룩어헤드 축소 (Pure Pursuit 코너 깎기 감소)
        tight = path_min_clear < self.tight_clearance
        if tight:
            ld = min(ld, max(self.tight_lookahead, self.min_lookahead))
        raw_steer, target_pt, kappa_l1 = self.pure_pursuit_on_waypoints(waypoints, ld, v)
        sharp = self.sharp_turn_sign(max(v, self.last_speed_cmd))   # 실측·명령 중 큰 값 (odom 지연 대비)
        if sharp != 0.0:
            raw_steer = sharp * self.max_steer_angle          # 정면이 막힌 코너: 트인 쪽으로 최대 조향

        # 차체 측면 보호 (270° 전체 사용 — 옆/뒤에 있는 장애물까지 고려)
        g_l, g_r = self.body_side_gaps(self.update_memory())
        repulsion = 0.0
        if g_l < self.side_guard_gap:
            repulsion -= self.side_rep_gain * (self.side_guard_gap - g_l) / self.side_guard_gap
        if g_r < self.side_guard_gap:
            repulsion += self.side_rep_gain * (self.side_guard_gap - g_r) / self.side_guard_gap

        final_raw_steer = float(np.clip(raw_steer + repulsion, -self.max_steer_angle, self.max_steer_angle))
        # 더 좁은 쪽 옆면이 block 간격보다 붙었으면 그쪽으로는 조향 금지
        # (양쪽이 모두 좁은 통로에서는 넓은 쪽과 차이가 있을 때만 → 코너에서 조향이 묶이지 않게)
        if g_l < self.side_block_gap and g_l + self.side_block_margin < g_r:
            final_raw_steer = min(final_raw_steer, 0.0)
        if g_r < self.side_block_gap and g_r + self.side_block_margin < g_l:
            final_raw_steer = max(final_raw_steer, 0.0)
        steer = self.steer_alpha * final_raw_steer + (1.0 - self.steer_alpha) * self.prev_steer
        self.prev_steer = steer

        self.publish_visualizations(waypoints, target_pt, msg.header.frame_id if msg.header.frame_id else 'laser')

        # 3. 정면 긴급 정지
        front_narrow = ranges[np.abs(angles) <= math.radians(10.0)]
        front_narrow_dist = float(np.median(front_narrow)) if len(front_narrow) > 0 else self.max_lidar_range
        if front_narrow_dist < self.front_stop_distance:
            self.last_speed_cmd = 0.0
            self.last_cmd_time = self.now_sec()
            self.publish_drive(steer, 0.0)
            return

        # 4. 기본 속도 프로파일 (기존 공식)
        steer_ratio = min(abs(steer) / self.max_steer_angle, 1.0)
        # 진행 방향 여유: ±28° 최소값은 직선에서도 양쪽 벽을 잡아 최고속을 막으므로 정면 ±10° 중앙값 사용
        dist_ratio = np.clip((front_narrow_dist - 0.45) / 2.5, 0.0, 1.0)
        speed_factor = (1.0 - self.steer_speed_reduction * steer_ratio) * (0.15 + 0.85 * dist_ratio)
        speed = float(np.clip(self.min_speed + (self.max_speed - self.min_speed) * speed_factor,
                              self.min_speed, self.max_speed))

        # 5. [IFAC] 안전 캡 — min_speed보다 낮아질 수 있음 (안전 계산값이 이김), 하한은 creep_speed
        v_curv = self.curvature_speed_limit(waypoints, kappa_l1)
        v_brake = math.sqrt(2.0 * self.brake_decel * max(front_narrow_dist - self.front_stop_distance, 0.0))
        # 회피 여유 속도 제한: 경로 최소 여유가 (차폭/2+5cm) → creep, (원하는 여유+20cm) 이상 → 제한 없음
        clear_lo = self.car_half_width + 0.05
        clear_hi = max(self.gap_speed_clearance, clear_lo + 0.05)
        speed_clear = self.speed_path_clearance(path_min_clear, v)
        clear_ratio = float(np.clip((speed_clear - clear_lo) / max(clear_hi - clear_lo, 1e-3), 0.0, 1.0))
        v_gap = self.creep_speed + (self.max_speed - self.creep_speed) * clear_ratio
        # 차체 옆 간격 속도 제한: 3cm → creep, 30cm 이상 → 제한 없음
        side_ratio = float(np.clip((min(g_l, g_r) - 0.03) / (self.side_speed_gap - 0.03), 0.0, 1.0))
        v_side = self.creep_speed + (self.max_speed - self.creep_speed) * side_ratio
        cap = min(v_curv, v_brake, v_gap, v_side, self.tight_speed if tight else self.max_speed)
        cap = min(cap, self.corner_speed_cap)                  # 닫힌 코너 접근 감속
        if cap < speed:
            speed = max(cap, self.creep_speed)
        if sharp != 0.0:
            # 급회전 중: 최대 조향이라 회전 반경은 속도와 무관 → sharp_turn_speed 로 일정하게.
            # DP 경로는 이때 벽을 뚫는 엉터리라 경로 여유(v_gap)·기본 공식은 빼고 측면/정면/곡률 안전 캡만 적용
            speed = max(min(self.sharp_turn_speed, v_side, v_brake, v_curv), min(self.creep_speed, self.sharp_turn_speed))

        # 6. [IFAC] 비대칭 rate limit
        speed = self.rate_limit_speed(speed)
        self.last_speed_cmd = speed
        self.publish_drive(steer, speed)


def main(args=None):
    # rclpy 기본 시그널 핸들러는 Ctrl+C 시 context를 먼저 무효화해서 정지 명령을 못 보낸다.
    # → 직접 처리: Ctrl+C / SIGTERM 모두 KeyboardInterrupt로 받아 정지 명령 발행 후 종료.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)

    def _term(*_):
        raise KeyboardInterrupt
    # SIGINT도 명시 등록: 백그라운드/launch로 실행되면 SIGINT가 '무시' 상태로 상속될 수 있음
    signal.signal(signal.SIGINT, _term)
    signal.signal(signal.SIGTERM, _term)

    node = ReactiveFollowGap()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            stop = AckermannDriveStamped()
            stop.header.stamp = node.get_clock().now().to_msg()
            stop.header.frame_id = 'base_link'
            for _ in range(3):                      # 유실 대비 3회
                node.drive_pub.publish(stop)
            node.get_logger().info('종료: 정지 명령 발행')
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
