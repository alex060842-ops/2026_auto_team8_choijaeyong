#!/usr/bin/env python3
"""Follow floor tape using the trained SegFormer and rear-axle Pure Pursuit."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parent
if (ROOT / '.segformer_deps').is_dir():
    sys.path.insert(0, str(ROOT / '.segformer_deps'))
sys.path.append('/usr/lib/python3/dist-packages')

import cv2
import numpy as np
from PIL import Image
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from nav_msgs.msg import Path as RosPath
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import Image as RosImage, LaserScan

WHEELBASE = 0.324
MAX_STEER = math.radians(30)
STEER_RATE = 1.0  # rad/s
CORNER_STEER_GAIN = 1.20
CORNER_CURVATURE_START = 0.24  # 1/m
CORNER_CURVATURE_FULL = 0.44  # 1/m
MAX_CURVE_LOOKAHEAD = 1.65  # m
LIDAR_X = 0.27
CAMERA_WATCHDOG = 0.55
SCAN_TIMEOUT = 0.25
ODOM_MAX_GAP = 0.20
# A timestamp below 2001-09-09 is a device-relative stamp on this live rig.
LIDAR_UNIX_STAMP_MIN = 1_000_000_000
GRID_STEP = 0.02
GROUND_SIDE_MARGIN = 0.12
PAIR_REFERENCE_MAX_AGE = 0.75
BAYER_TO_BGR = {
    'rggb': cv2.COLOR_BayerBG2BGR,
    'bggr': cv2.COLOR_BayerRG2BGR,
    'gbrg': cv2.COLOR_BayerGR2BGR,
    'grbg': cv2.COLOR_BayerGB2BGR,
}


def decode_image(bridge, msg):
    if msg.encoding in ('mono8', 'mono16'):
        raise ValueError('The lane model needs a color image')
    if msg.encoding.startswith('bayer_'):
        raw = bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        bgr = cv2.cvtColor(raw, BAYER_TO_BGR[msg.encoding[6:10]])
        return cv2.convertScaleAbs(bgr, alpha=1 / 257) if bgr.dtype == np.uint16 else bgr
    return bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')


class LaneModel:
    def __init__(self, model_dir, device):
        import torch
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

        self.torch = torch
        torch.set_num_threads(4)
        self.device = ('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device
        self.processor = SegformerImageProcessor.from_pretrained(
            model_dir, local_files_only=True, do_reduce_labels=False
        )
        self.model, loading = SegformerForSemanticSegmentation.from_pretrained(
            model_dir, local_files_only=True, output_loading_info=True
        )
        problems = [loading.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys')]
        if any(problems):
            raise ValueError(f'Checkpoint did not load exactly: {problems}')
        self.model.to(self.device).eval()
        if self.model.config.label2id.get('lane') != 1:
            raise ValueError('Checkpoint must use class 1 for lane')

    def mask(self, bgr, threshold):
        rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        inputs = self.processor(images=rgb, return_tensors='pt').to(self.device)
        with self.torch.inference_mode():
            with self.torch.autocast('cuda', enabled=self.device == 'cuda'):
                logits = self.model(**inputs).logits.float()
            # Binary softmax reaches the threshold at this lane-minus-background logit.
            margin = self.torch.nn.functional.interpolate(
                logits[:, 1:2] - logits[:, 0:1],
                size=bgr.shape[:2], mode='bilinear', align_corners=False,
            )
            foreground = margin[0, 0] >= math.log(threshold / (1 - threshold))
            return foreground.to(self.torch.uint8).cpu().numpy() * 255


class GroundPlane:
    """Project raw image pixels into metres with x forward and y left."""

    def __init__(self, points, size, lane_width, lookahead):
        marks = np.array(points, dtype=np.float32).reshape(4, 4)
        pixels = np.ascontiguousarray(marks[:, :2])
        ground = np.ascontiguousarray(marks[:, 2:])
        if (not np.isfinite(marks).all() or (pixels < 0).any()
                or (pixels >= size).any() or (ground[:, 0] <= 0).any()
                or (np.abs(ground) > 10).any()
                or not cv2.isContourConvex(pixels) or not cv2.isContourConvex(ground)
                or abs(cv2.contourArea(pixels, oriented=True)) < 100
                or abs(cv2.contourArea(ground, oriented=True)) < 0.05):
            raise ValueError('Use four valid floor control points in perimeter order')
        if (cv2.contourArea(pixels, oriented=True) * cv2.contourArea(ground, oriented=True)) >= 0:
            raise ValueError('Expected opposite point winding for image (right/down) and ground (forward/left)')
        self.size = tuple(size)
        self.lane_width = lane_width
        self.lookahead = lookahead
        self.pixel_to_ground = cv2.getPerspectiveTransform(pixels, ground)
        self.ground_to_pixel = np.linalg.inv(self.pixel_to_ground)
        self.x_min, self.y_min = ground.min(axis=0)
        x_max, y_max = ground.max(axis=0)
        # Turns can carry a tape outside the lateral extent of the floor marks.
        side_margin = max(GROUND_SIDE_MARGIN, lane_width / 2)
        self.y_min -= side_margin
        y_max += side_margin
        if not self.x_min < lookahead < x_max:
            raise ValueError('Lookahead must lie inside the measured ground distance range')
        self.rows = 1 + math.ceil((x_max - self.x_min) / GRID_STEP)
        self.cols = 1 + math.ceil((y_max - self.y_min) / GRID_STEP)
        ground_to_grid = np.array([
            [0, 1 / GRID_STEP, -self.y_min / GRID_STEP],
            [1 / GRID_STEP, 0, -self.x_min / GRID_STEP],
            [0, 0, 1],
        ])
        self.pixel_to_grid = ground_to_grid @ self.pixel_to_ground
        self.roi = np.zeros((self.rows, self.cols), np.uint8)
        vertices = cv2.perspectiveTransform(pixels[None], self.pixel_to_grid)[0]
        cv2.fillConvexPoly(self.roi, np.rint(vertices).astype(np.int32), 255)
        side_cells = round(side_margin / GRID_STEP)
        self.roi = cv2.dilate(self.roi, np.ones((1, 2 * side_cells + 1), np.uint8))

    def path(self, mask):
        return self.estimate_path(mask)[0]

    def estimate_path(self, mask, reference=None):
        if mask.shape[::-1] != self.size:
            raise ValueError(f'Calibration size {self.size} differs from camera {mask.shape[::-1]}')
        grid = cv2.warpPerspective(
            mask, self.pixel_to_grid, (self.cols, self.rows), flags=cv2.INTER_NEAREST
        )
        grid &= self.roi
        rows = []
        paths = []
        segment = []
        for row in range(1, self.rows, 2):
            x = self.x_min + row * GRID_STEP
            starts_ends = np.flatnonzero(np.diff(np.r_[False, grid[row] != 0, False]))
            edges = [
                self.y_min + (start + end - 1) * GRID_STEP / 2
                for start, end in starts_ends.reshape(-1, 2)
                if (end - start) * GRID_STEP <= 0.22
            ]
            rows.append((x, edges))
            center_reference = (segment[-1][1] + segment[-1][2]) / 2 if segment else 0.0
            pairs = [
                (right, left)
                for i, right in enumerate(edges)
                for left in edges[i + 1:]
                if abs(left - right - self.lane_width) <= 0.25 * self.lane_width
            ]
            if pairs:
                right, left = min(pairs, key=lambda pair: (
                    abs((pair[0] + pair[1]) / 2 - center_reference)
                    + abs(pair[1] - pair[0] - self.lane_width)
                ))
                center = (right + left) / 2
                if not segment or (x - segment[-1][0] <= 0.13 and abs(center - center_reference) <= 0.15):
                    segment.append((x, right, left))
                    continue
            if segment and (pairs or x - segment[-1][0] > 0.13):
                paths.append(segment)
                segment = [(x, right, left)] if pairs else []
        paths.append(segment)
        valid = [
            path for path in paths if len(path) >= 6
            and path[-1][0] - path[0][0] >= 0.22
            and path[0][0] <= self.lookahead <= path[-1][0]
        ]
        if valid:
            paired = np.asarray(max(valid, key=len))
            return np.column_stack((paired[:, 0], paired[:, 1:].mean(axis=1))), False, True

        # Keep the whole connected bend when a single boundary is visible.
        # Row-wise extrapolation can stop at its nearly sideways portion.
        curve = self.path_from_bev_curve(grid, rows, reference, mask)
        if len(curve):
            return curve, True, False

        # Prefer a verified near-field pair for identifying either boundary.
        anchors = [p for p in paths if len(p) >= 2
                   and p[0][0] <= self.lookahead and p[-1][0] >= self.lookahead - 0.24
                   and (p[-1][0] - p[0][0] >= 0.075 or self.confirm_short_pair(rows, p))]
        if anchors:
            paired = np.asarray(max(anchors, key=len))
            candidates = [self.extend_boundary(rows, paired, edge) for edge in (1, 2)]
            candidates = [p for p in candidates if len(p) and p[-1, 0] >= self.lookahead + 0.08]
            if candidates:
                return max(candidates, key=len), True, True
        if reference is not None:
            path = self.continue_from_reference(rows, reference)
        else:
            path = self.path_from_visible_boundary(rows)
        return path, bool(len(path)), False

    def confirm_short_pair(self, rows, paired):
        # At a bend each boundary can be visible over a longer interval than
        # their common overlap. Confirm both traces before using a short pair.
        for column in (1, 2):
            first, last = paired[0], paired[-1]
            before = self.trace_boundary(reversed(rows), [(first[0], first[column])], -1)
            after = self.trace_boundary(rows, [(last[0], last[column])], 1)
            if after[-1][0] - before[-1][0] < 0.10:
                return False
        return True

    @staticmethod
    def trace_boundary(rows, trace, direction):
        for x, edges in rows:
            previous_x, previous_y = trace[-1]
            dx = direction * (x - previous_x)
            if dx <= 0:
                continue
            if dx > 0.13:
                break
            if edges:
                y = min(edges, key=lambda value: abs(value - previous_y))
                if abs(y - previous_y) <= min(0.18, 0.04 + 2 * dx):
                    trace.append((x, y))
        return trace

    def extend_boundary(self, rows, paired, edge):
        seed = [tuple(point) for point in paired[-3:, [0, edge]]]
        tape = np.asarray(self.trace_boundary(rows, seed, 1))
        if tape[-1, 0] - paired[-1, 0] < 0.24:
            return np.empty((0, 2))
        center = self.center_from_boundary(tape, edge)
        x, center_y = center.T
        measured_y = paired[:, 1:].mean(axis=1)
        end = paired[-1, 0]
        anchor_y = np.interp(end, x, center_y)
        blend = np.clip((x - end) / 0.24, 0, 1)
        center_y += (1 - blend) * (measured_y[-1] - anchor_y)
        ahead = x > end
        return np.vstack((np.column_stack((paired[:, 0], measured_y)),
                          np.column_stack((x[ahead], center_y[ahead]))))

    def center_from_boundary(self, tape, edge):
        x = tape[:, 0]
        y = cv2.GaussianBlur(tape[:, 1][None, :], (7, 1), 1.25, borderType=cv2.BORDER_REPLICATE)[0]
        slope = np.clip(np.gradient(y, x), -1.5, 1.5)
        # At a fixed forward distance the projected spacing expands on curves.
        direction = 1 if edge == 1 else -1
        center_y = y + direction * self.lane_width / 2 * np.hypot(1, slope)
        return np.column_stack((x, center_y))

    def continue_from_reference(self, rows, reference):
        """Associate a visible boundary with a recently proven lane center."""
        ref_x, ref_y = reference.T
        near = [(x, edges) for x, edges in rows if ref_x[0] <= x <= self.lookahead and edges]
        previous_target = np.interp(self.lookahead, ref_x, ref_y)
        tolerance = min(0.20, self.lane_width * 0.20)
        candidates = []
        for edge, side in ((1, -1), (2, 1)):
            for x, edges in near:
                expected = np.interp(x, ref_x, ref_y) + side * self.lane_width / 2
                closest = min(edges, key=lambda y: abs(y - expected))
                if abs(closest - expected) <= tolerance:
                    break
            else:
                continue
            tape = np.asarray(self.trace_boundary(rows, [(x, closest)], 1))
            if tape[-1, 0] < self.lookahead + 0.08 or tape[-1, 0] - x < 0.36:
                continue
            path = self.center_from_boundary(tape, edge)
            target = np.interp(self.lookahead, path[:, 0], path[:, 1])
            if abs(target - previous_target) <= tolerance:
                candidates.append(path)
        return max(candidates, key=len) if candidates else np.empty((0, 2))

    def path_from_visible_boundary(self, rows):
        """Use the known lane width when the vehicle starts between the tapes."""
        near_limit = min(self.lookahead, self.x_min + 0.24)
        inner_limit = max(0.10, 0.15 * self.lane_width)
        outer_limit = 0.95 * self.lane_width
        near_rows = [(x, edges) for x, edges in rows if x <= near_limit]
        candidates = []
        for edge, side in ((1, -1), (2, 1)):
            for x, edges in near_rows:
                on_side = [y for y in edges if inner_limit <= side * y <= outer_limit]
                if on_side:
                    closest = min(on_side, key=lambda y: abs(side * y - self.lane_width / 2))
                    break
            else:
                continue
            tape = np.asarray(self.trace_boundary(rows, [(x, closest)], 1))
            near_tape = tape[tape[:, 0] <= x + 0.15]
            if (len(near_tape) < 3 or not np.all((side * near_tape[:, 1] >= inner_limit)
                                                 & (side * near_tape[:, 1] <= outer_limit))
                    or tape[-1, 0] - x < 0.40 or tape[-1, 0] < self.lookahead + 0.08):
                continue
            path = self.center_from_boundary(tape, edge)
            if abs(path[0, 1]) <= self.lane_width / 2:
                candidates.append(path)
        return candidates[0] if len(candidates) == 1 else np.empty((0, 2))

    def path_from_bev_curve(self, grid, rows, reference, mask=None):
        """Trace a tape in two dimensions when it turns across ground rows."""
        thinning = getattr(getattr(cv2, 'ximgproc', None), 'thinning', None)
        empty = np.empty((0, 2))
        if thinning is None:
            return empty
        near_limit = min(self.lookahead, self.x_min + 0.24)
        seeds = {}
        for side in (-1, 1):
            for x, edges in rows:
                if x > near_limit:
                    break
                expected = side * self.lane_width / 2
                if reference is not None:
                    expected += np.interp(x, reference[:, 0], reference[:, 1])
                    eligible = [y for y in edges if abs(y - expected) <= min(0.20, self.lane_width * 0.20)]
                else:
                    eligible = [y for y in edges if max(0.10, 0.15 * self.lane_width)
                                <= side * y <= 0.95 * self.lane_width]
                if eligible:
                    seeds[side] = (x, min(eligible, key=lambda y: abs(y - expected)))
                    break
        image_seed = self.bottom_boundary_seed(mask, rows, near_limit) if mask is not None else {}
        if image_seed:
            seeds = image_seed
        elif len(seeds) <= 1:
            crossing = self.crossing_boundary_seed(rows, near_limit)
            if not seeds:
                seeds = crossing
            elif len(crossing) == 1:
                seed = next(iter(crossing.values()))
                visible = next(iter(seeds.values()))
                if seed[0] < visible[0]:
                    trace = self.trace_boundary(rows, [seed], 1)
                    if any(abs(x - visible[0]) < 1e-6 and abs(y - visible[1]) <= GRID_STEP
                           for x, y in trace):
                        seeds = crossing
        if len(seeds) != 1:
            return empty
        side, (x, y) = next(iter(seeds.items()))
        closed = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        skeleton = thinning(np.pad(closed, 1))[1:-1, 1:-1]
        cells = np.argwhere(skeleton != 0)
        if not len(cells):
            return empty
        origin = np.array([self.x_min, self.y_min])
        seed_cell = (np.array([x, y]) - origin) / GRID_STEP
        distances = np.linalg.norm(cells - seed_cell, axis=1)
        closest = int(np.argmin(distances))
        if distances[closest] * GRID_STEP > 0.07:
            return empty
        tape = self.trace_skeleton({tuple(cell) for cell in cells}, tuple(cells[closest])) * GRID_STEP + origin
        distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(tape, axis=0), axis=1))]
        if distance[-1] < 0.48 or tape[-1, 0] - tape[0, 0] < 0.18:
            return empty
        samples = np.arange(0.0, distance[-1], 0.04)
        points = np.column_stack([np.interp(samples, distance, tape[:, axis]) for axis in (0, 1)])
        curve = cv2.GaussianBlur(points.T, (9, 1), 1.7, borderType=cv2.BORDER_REPLICATE).T
        tangent = np.gradient(curve, axis=0)
        normal = np.column_stack((tangent[:, 1], -tangent[:, 0]))
        normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1e-6)
        path = curve + side * self.lane_width / 2 * normal
        path = self.remove_offset_loops(path)
        if path[:, 0].min() < 0.20 or np.linalg.norm(path[-1]) < self.lookahead + 0.08:
            return empty
        return path

    def bottom_boundary_seed(self, mask, rows, near_limit):
        """Label a connected boundary by where it enters the bottom of the image."""
        ground_points = [(x, y) for x, edges in rows if x <= near_limit for y in edges]
        if not ground_points:
            return {}
        width, height = self.size
        size = (max(1, width // 4), max(1, height // 4))
        scale = np.asarray(size) / self.size
        small = (cv2.resize(mask, size, interpolation=cv2.INTER_AREA) >= 128).astype(np.uint8)
        small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        _, labels = cv2.connectedComponents(small)
        projected = np.rint(self.pixels(ground_points) * scale).astype(int)
        seeds = {}
        for point, (u, v) in zip(ground_points, projected):
            if 0 <= u < size[0] and 0 <= v < size[1] and labels[v, u]:
                seeds.setdefault(labels[v, u], point)

        axis = self.pixels([(self.x_min, 0.0), (self.x_min + 1.0, 0.0)]) * scale
        dy = axis[1, 1] - axis[0, 1]
        if abs(dy) < 1:
            return {}
        candidates = []
        for label, point in seeds.items():
            ys, xs = np.where(labels == label)
            bottom = ys.max()
            if bottom < 0.60 * size[1]:
                continue
            edge_x = float(np.median(xs[ys >= bottom - max(3, round(size[1] * 0.02))]))
            axis_x = axis[0, 0] + (bottom - axis[0, 1]) * (axis[1, 0] - axis[0, 0]) / dy
            if abs(edge_x - axis_x) >= 0.025 * size[0]:
                candidates.append((1 if edge_x < axis_x else -1, point))
        return dict(candidates) if len(candidates) == 1 else {}

    def crossing_boundary_seed(self, rows, near_limit):
        """Identify the boundary at the axle when it crosses the forward axis."""
        inner_limit = max(0.10, 0.15 * self.lane_width)
        outer_limit = 0.95 * self.lane_width
        for x, edges in rows:
            if x > near_limit:
                break
            seeds = {}
            for y in edges:
                if abs(y) >= inner_limit:
                    continue
                trace = np.asarray(self.trace_boundary(rows, [(x, y)], 1))
                near = trace[trace[:, 0] <= x + 0.20]
                if len(near) < 4 or near[-1, 0] - x < 0.12:
                    continue
                slope, at_axle = np.polyfit(near[:, 0], near[:, 1], 1)
                residual = near[:, 1] - (slope * near[:, 0] + at_axle)
                if (inner_limit <= abs(at_axle) <= outer_limit
                        and np.max(np.abs(residual)) <= 0.045 and slope * at_axle < 0):
                    side = 1 if at_axle > 0 else -1
                    seeds[side] = (x, y)
            if seeds:
                return seeds
        return {}

    @staticmethod
    def remove_offset_loops(path):
        # A tight inside offset can fold over itself at a sharp tape corner.
        index = 0
        while index + 3 < len(path):
            start = path[index]
            segment = path[index + 1] - start
            later = path[index + 2:]
            vectors = np.diff(later, axis=0)
            delta = later[:-1] - start
            cross = segment[0] * vectors[:, 1] - segment[1] * vectors[:, 0]
            valid = np.abs(cross) > 1e-9
            denominator = np.where(valid, cross, 1.0)
            t = (delta[:, 0] * vectors[:, 1] - delta[:, 1] * vectors[:, 0]) / denominator
            u = (delta[:, 0] * segment[1] - delta[:, 1] * segment[0]) / denominator
            hits = np.flatnonzero(valid & (t > 0) & (t < 1) & (u > 0) & (u < 1))
            if len(hits):
                hit = hits[-1]
                intersection = start + t[hit] * segment
                path = np.vstack((path[:index + 1], intersection, later[hit + 1:]))
            index += 1
        return path

    @staticmethod
    def trace_skeleton(cells, seed):
        # The last reached cell is the farthest connected point by graph steps.
        queue = deque([seed])
        parent = {seed: None}
        while queue:
            current = queue.popleft()
            row, column = current
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1),
                           (-1, -1), (-1, 1), (1, -1), (1, 1)):
                neighbor = (row + dr, column + dc)
                if neighbor in cells and neighbor not in parent:
                    parent[neighbor] = current
                    queue.append(neighbor)
        trace = []
        while current is not None:
            trace.append(current)
            current = parent[current]
        return np.asarray(trace[::-1])

    def pixels(self, path):
        return np.rint(cv2.perspectiveTransform(
            np.asarray(path, dtype=np.float32)[None], self.ground_to_pixel
        )[0]).astype(np.int32)

    def target_distance(self, path, single_boundary):
        if not single_boundary:
            return self.lookahead
        _, near_y = point_at_distance(path, self.lookahead)
        farther = min(float(np.linalg.norm(path[-1])), self.lookahead + 0.55, MAX_CURVE_LOOKAHEAD)
        pixels = self.pixels(path)
        visible = np.all((pixels >= 0) & (pixels < self.size), axis=1)
        if visible.any():
            farther = min(farther, float(np.linalg.norm(path[visible], axis=1).max()))
        # Keep the minimum extension inclusive at rounded settings such as 1.30 and 1.65 m.
        if farther - self.lookahead >= 0.35 - 1e-9 and abs(near_y) <= 0.08 * self.lane_width:
            turn = np.array([
                point_at_distance(path, farther - 0.10)[1],
                point_at_distance(path, farther)[1],
            ]) - near_y
            if turn[0] * turn[1] > 0 and np.min(np.abs(turn)) >= 0.14 * self.lane_width:
                return float(farther)
        return self.lookahead


def point_at_distance(path, lookahead):
    distances = np.linalg.norm(path, axis=1)
    ahead = np.flatnonzero(distances >= lookahead)
    target = path[-1]
    if len(ahead):
        idx = int(ahead[0])
        target = path[idx]
        if idx > 0:
            fraction = (lookahead - distances[idx - 1]) / (distances[idx] - distances[idx - 1])
            target = path[idx - 1] + fraction * (target - path[idx - 1])
    return tuple(map(float, target))


def pursuit(path, lookahead):
    x, y = point_at_distance(path, lookahead)
    curvature = 2 * y / max(x * x + y * y, 1e-6)
    steering = math.atan(WHEELBASE * curvature)
    corner = (abs(curvature) - CORNER_CURVATURE_START) / (CORNER_CURVATURE_FULL - CORNER_CURVATURE_START)
    steering *= 1.0 + (CORNER_STEER_GAIN - 1.0) * min(1.0, max(0.0, corner))
    return float(np.clip(steering, -MAX_STEER, MAX_STEER)), (x, y)


@dataclass(frozen=True)
class OdomPose:
    stamp: float
    x: float
    y: float
    yaw: float
    speed: float
    yaw_rate: float

    def advance(self, seconds):
        turn = self.yaw_rate * seconds
        heading = self.yaw + turn / 2
        travel = self.speed * seconds
        return OdomPose(self.stamp + seconds, self.x + travel * math.cos(heading),
                        self.y + travel * math.sin(heading), self.yaw + turn,
                        self.speed, self.yaw_rate)


@dataclass(frozen=True)
class LaneObservation:
    path: np.ndarray
    lookahead: float
    capture_stamp: float
    completed_at: float


def interpolate_odom(history, stamp):
    if not history or stamp < history[0].stamp:
        return None
    latest = history[-1]
    if stamp >= latest.stamp:
        dt = stamp - latest.stamp
        return latest.advance(dt) if dt <= ODOM_MAX_GAP else None
    after = latest
    for before in reversed(history):
        if before.stamp <= stamp:
            interval = after.stamp - before.stamp
            if stamp == before.stamp:
                return before
            if interval > ODOM_MAX_GAP:
                return None
            u = (stamp - before.stamp) / interval
            yaw_error = math.remainder(after.yaw - before.yaw, 2 * math.pi)
            return OdomPose(stamp, before.x + u * (after.x - before.x),
                            before.y + u * (after.y - before.y), before.yaw + u * yaw_error,
                            before.speed + u * (after.speed - before.speed),
                            before.yaw_rate + u * (after.yaw_rate - before.yaw_rate))
        after = before
    return None


def reframe_points(points, source, destination):
    yaw = source.yaw - destination.yaw
    c, s = math.cos(yaw), math.sin(yaw)
    dc, ds = math.cos(destination.yaw), math.sin(destination.yaw)
    dx, dy = source.x - destination.x, source.y - destination.y
    return points @ np.array([[c, s], [-s, c]]) + [dc * dx + ds * dy, -ds * dx + dc * dy]


def corner_speed(path, lookahead, steer, speed, lateral_accel, floor):
    """Slow down for the sharpest curvature needed over the next stretch of the path."""
    # Pure Pursuit curvature to points beyond the steering target anticipates the corner,
    # and the current steering covers the part already being turned.
    curvatures = [math.tan(abs(steer)) / WHEELBASE]
    reach = float(np.linalg.norm(path[-1])) if len(path) else 0.0
    for distance in np.arange(lookahead, lookahead + 0.61, 0.15):
        if distance > reach:
            break
        x, y = point_at_distance(path, distance)
        curvatures.append(abs(2 * y / max(x * x + y * y, 1e-6)))
    curvature = max(curvatures)
    limit = math.sqrt(lateral_accel / curvature) if curvature > 1e-6 else speed
    return float(np.clip(limit, min(floor, speed), speed))


def compensated_pursuit(path, lookahead, captured, current, current_steer):
    """Return a steering angle and its target in the original camera frame."""
    if captured is None or current is None:
        return pursuit(path, lookahead)
    local = reframe_points(path, captured, current)
    local = local[local[:, 0] > 0]
    if not len(local):
        return 0.0, None
    steer, target = pursuit(local, lookahead)
    target_frame = current
    # A rate-limited change is a ramp. Use half the ramp time as its lead.
    lead = abs(steer - current_steer) / (2 * STEER_RATE)
    if lead > 0 and current.speed > 0:
        predicted = current.advance(lead)
        future = reframe_points(path, captured, predicted)
        future = future[future[:, 0] > 0]
        if len(future) and np.any(np.linalg.norm(future, axis=1) >= lookahead):
            steer, target = pursuit(future, lookahead)
            target_frame = predicted
    camera_target = reframe_points(np.asarray([target]), target_frame, captured)[0]
    return steer, tuple(camera_target)


def scan_clear(scan, steering, stop_distance):
    values = np.asarray(scan.ranges)
    if not values.size or scan.angle_increment == 0.0:
        return False
    angles = scan.angle_min + np.arange(values.size) * scan.angle_increment
    front = np.abs(angles) <= math.radians(55)
    observed = front & np.isfinite(values) & (values >= scan.range_min) & (values <= scan.range_max)
    if observed.sum() < max(5, 0.2 * front.sum()):
        return False
    x = values[observed] * np.cos(angles[observed])
    y = values[observed] * np.sin(angles[observed])
    arc = np.clip((x + LIDAR_X) * math.tan(steering) / WHEELBASE, -0.98, 0.98)
    center = (x + LIDAR_X) * arc / (1 + np.sqrt(1 - arc ** 2))
    corridor = (y >= np.minimum(0, center) - 0.24) & (y <= np.maximum(0, center) + 0.24)
    return not np.any((x > 0) & (x <= stop_distance) & corridor)


def overlay_image(image, mask, ground, path, target):
    overlay = image.copy()
    tape = mask != 0
    overlay[tape] = (image[tape].astype(np.float32) * 0.5 + [0, 0, 127]).astype(np.uint8)
    if len(path):
        cv2.polylines(overlay, [ground.pixels(path)], False, (0, 255, 0), 3)
        if target is not None:
            cv2.circle(overlay, tuple(ground.pixels([target])[0]), 8, (255, 255, 0), -1)
    return overlay


class CameraLaneNode(Node):
    def __init__(self, args, model, ground):
        super().__init__('camera_lane_follower')
        self.args, self.model, self.ground = args, model, ground
        self.bridge = CvBridge()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='segformer')
        self.frame = self.pending = self.scan = self.last_result = None
        self.last_frame_received = None
        self.pair_reference = None
        self.odom_history = deque(maxlen=120)
        self.good_frames = 0
        self.started = time.monotonic()
        self.last_tick = self.started
        self.steering = 0.0
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(RosImage, '/flir_camera/image_raw', self.receive_frame, qos)
        if not args.ignore_lidar:
            self.create_subscription(LaserScan, '/scan', self.receive_scan, qos)
        self.create_subscription(Odometry, '/odom', self.receive_odom, qos)
        self.mask_pub = self.create_publisher(RosImage, '/lane/mask', 1)
        self.overlay_pub = self.create_publisher(RosImage, '/lane/overlay', 1)
        self.path_pub = self.create_publisher(RosPath, '/lane/path', 1)
        self.preview_pub = self.create_publisher(AckermannDriveStamped, '/lane/drive_preview', 1)
        self.drive_pub = self.create_publisher(AckermannDriveStamped, '/drive', 1) if args.drive else None
        self.create_timer(0.01, self.poll_inference)
        self.create_timer(0.05, self.tick)
        self.get_logger().info(f'Model device: {model.device}, drive enabled: {args.drive}')

    def receive_frame(self, msg):
        self.last_frame_received = time.monotonic()
        self.frame = (msg, self.last_frame_received)

    def receive_odom(self, msg):
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        position = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        speed = msg.twist.twist.linear.x
        yaw_rate = msg.twist.twist.angular.z
        if stamp <= 0 or not all(map(math.isfinite, (position.x, position.y, yaw, speed, yaw_rate))):
            return
        if self.odom_history and stamp <= self.odom_history[-1].stamp:
            return
        self.odom_history.append(OdomPose(stamp, position.x, position.y, yaw, speed, yaw_rate))

    def tracking_target(self, observation, stamp):
        captured = interpolate_odom(self.odom_history, observation.capture_stamp)
        current = interpolate_odom(self.odom_history, stamp)
        return compensated_pursuit(observation.path, observation.lookahead, captured, current, self.steering)

    def receive_scan(self, msg):
        now = time.monotonic()
        stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        if stamp <= (0, 0):
            return
        if self.scan is not None:
            previous, received = self.scan
            last_stamp = (previous.header.stamp.sec, previous.header.stamp.nanosec)
            if stamp == last_stamp or (stamp < last_stamp and now - received <= SCAN_TIMEOUT):
                return
        self.scan = (msg, now)

    def lidar_stop_reason(self, now, requested, steer):
        if self.scan is None or now - self.scan[1] > SCAN_TIMEOUT:
            return 'LiDAR scan missing, repeated, or too old by receive time'
        scan = self.scan[0]
        if scan.header.stamp.sec >= LIDAR_UNIX_STAMP_MIN:
            stamp = scan.header.stamp.sec + scan.header.stamp.nanosec * 1e-9
            age = self.get_clock().now().nanoseconds * 1e-9 - stamp
            if not -0.05 <= age <= SCAN_TIMEOUT:
                return 'LiDAR ROS timestamp outside freshness limit'
        if (not scan_clear(scan, requested, self.args.stop_distance)
                or not scan_clear(scan, steer, self.args.stop_distance)):
            return 'LiDAR obstacle in the driving corridor or insufficient forward returns'
        return None

    def infer(self, msg, reference):
        image = decode_image(self.bridge, msg)
        mask = self.model.mask(image, self.args.threshold)
        path, single_boundary, paired_anchor = (
            self.ground.estimate_path(mask, reference) if self.ground else (np.empty((0, 2)), False, False)
        )
        lookahead = self.ground.target_distance(path, single_boundary) if len(path) else self.args.lookahead
        return image, mask, path, lookahead, paired_anchor

    def consume(self, future, header, received):
        try:
            image, mask, path, lookahead, paired_anchor = future.result()
        except Exception as error:
            self.last_result = None
            self.good_frames = 0
            self.get_logger().error(f'Camera inference failed: {error}', throttle_duration_sec=1.0)
            return
        capture_stamp = header.stamp.sec + header.stamp.nanosec * 1e-9
        if len(path):
            self.good_frames += 1
            self.last_result = LaneObservation(path, lookahead, capture_stamp, time.monotonic())
        # An empty frame keeps the last path (odometry re-frames it as the car moves).
        # tick() drops it CAMERA_WATCHDOG after the last valid path, which also resets good_frames.
        if len(path) and paired_anchor:
            self.pair_reference = (path, received)

        if self.mask_pub.get_subscription_count():
            mask_msg = self.bridge.cv2_to_imgmsg(mask, 'mono8')
            mask_msg.header = header
            self.mask_pub.publish(mask_msg)
        if self.overlay_pub.get_subscription_count():
            target = None
            if self.last_result is not None:
                _, target = self.tracking_target(self.last_result, self.get_clock().now().nanoseconds * 1e-9)
            overlay = overlay_image(image, mask, self.ground, path, target)
            overlay_msg = self.bridge.cv2_to_imgmsg(overlay, 'bgr8')
            overlay_msg.header = header
            self.overlay_pub.publish(overlay_msg)
        path_msg = RosPath()
        path_msg.header.stamp = header.stamp
        path_msg.header.frame_id = self.args.path_frame
        for x, y in path:
            pose = PoseStamped()
            pose.header = path_msg.header
            pose.pose.position.x, pose.pose.position.y = float(x), float(y)
            pose.pose.orientation.w = 1.0
            path_msg.poses.append(pose)
        self.path_pub.publish(path_msg)

    def poll_inference(self):
        if self.pending and self.pending[0].done():
            self.consume(*self.pending)
            self.pending = None
        if self.pending is None and self.frame is not None:
            msg, received = self.frame
            self.frame = None
            reference = None
            if self.pair_reference and received - self.pair_reference[1] <= PAIR_REFERENCE_MAX_AGE:
                reference = self.pair_reference[0]
            self.pending = (self.worker.submit(self.infer, msg, reference), msg.header, received)

    def tick(self):
        now = time.monotonic()
        if self.last_result and now - min(self.last_result.completed_at, self.last_frame_received) > CAMERA_WATCHDOG:
            self.last_result = None
            self.good_frames = 0
        steer = speed = 0.0
        if self.last_result and self.good_frames >= 3:
            stamp = self.get_clock().now().nanoseconds * 1e-9
            requested, target = self.tracking_target(self.last_result, stamp)
            if target is not None:
                limit = STEER_RATE * min(now - self.last_tick, 0.10)
                steer = float(np.clip(requested, self.steering - limit, self.steering + limit))
                speed = corner_speed(self.last_result.path, self.last_result.lookahead, requested,
                                     self.args.speed, self.args.corner_accel, self.args.corner_min_speed)
            if self.args.drive and not self.args.ignore_lidar and speed > 0:
                stop_reason = self.lidar_stop_reason(now, requested, steer)
                if stop_reason:
                    speed = 0.0
                    self.get_logger().warn(stop_reason, throttle_duration_sec=2.0)
        self.last_tick, self.steering = now, steer
        command = AckermannDriveStamped()
        command.header.stamp = self.get_clock().now().to_msg()
        command.header.frame_id = self.args.path_frame
        command.drive.steering_angle = steer
        command.drive.speed = speed
        self.preview_pub.publish(command)
        if self.drive_pub and now - self.started > 1.0:
            if self.count_publishers(self.drive_pub.topic_name) == 1:
                self.drive_pub.publish(command)
            else:
                self.get_logger().error(f'Another publisher is on {self.drive_pub.topic_name}; camera commands suppressed',
                                        throttle_duration_sec=1.0)

    def close(self):
        if self.drive_pub and rclpy.ok() and self.count_publishers(self.drive_pub.topic_name) == 1:
            stop = AckermannDriveStamped()
            stop.header.stamp = self.get_clock().now().to_msg()
            self.drive_pub.publish(stop)
        self.worker.shutdown(wait=True, cancel_futures=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=ROOT / 'best_model')
    parser.add_argument('--device', choices=('auto', 'cuda', 'cpu'), default='auto')
    parser.add_argument('--image', type=Path, help='Run on one saved image and exit')
    parser.add_argument('--output', type=Path, default=Path('lane_overlay.png'))
    parser.add_argument('--drive', action='store_true', help='Enable /drive output')
    parser.add_argument('--ignore-lidar', action='store_true',
                        help='Track camera lanes without using the LiDAR stop check')
    parser.add_argument('--calibration', nargs=16, type=float, metavar='N',
                        help='Four perimeter points, each u v x y (raw px, rear-axle m)')
    parser.add_argument('--image-size', nargs=2, type=int, default=(1920, 1200),
                        metavar=('WIDTH', 'HEIGHT'))
    parser.add_argument('--lane-width', type=float, help='Tape center-to-center distance in m')
    parser.add_argument('--lookahead', type=float, default=0.65)
    parser.add_argument('--threshold', type=float, default=0.55)
    parser.add_argument('--speed', type=float, default=0.35)
    parser.add_argument('--stop-distance', type=float, default=0.65,
                        help='Forward obstacle distance from LiDAR in m')
    parser.add_argument('--corner-accel', type=float, default=0.6,
                        help='Lateral acceleration for corner slowdown, v = sqrt(a / curvature), m/s^2')
    parser.add_argument('--corner-min-speed', type=float, default=0.75,
                        help='Lowest corner speed in m/s (VESC stalls below ~0.54 m/s)')
    parser.add_argument('--path-frame', default='rear_axle')
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])
    if args.drive and (args.image or not args.calibration):
        parser.error('--drive requires live camera and --calibration')
    if bool(args.calibration) != bool(args.lane_width):
        parser.error('--calibration and --lane-width must be supplied together')
    if not (0.5 <= args.threshold < 1 and 0 < args.speed <= 1.5 and 0.3 <= args.lookahead <= 2
            and 0.5 <= args.stop_distance <= 2 and min(args.image_size) > 0
            and 0.2 <= args.corner_accel <= 5 and 0.55 <= args.corner_min_speed <= 1.5
            and (args.lane_width is None or 0.35 <= args.lane_width <= 5)):
        parser.error('Invalid threshold, speed, lookahead, stop distance, image size, or lane width')

    try:
        ground = GroundPlane(args.calibration, args.image_size, args.lane_width, args.lookahead) if args.calibration else None
    except (ValueError, np.linalg.LinAlgError) as error:
        parser.error(str(error))
    cv2.setNumThreads(2)
    model = LaneModel(args.model, args.device)
    if args.image:
        image = cv2.imread(str(args.image))
        if image is None:
            parser.error(f'Cannot read {args.image}')
        mask = model.mask(image, args.threshold)
        path, single_boundary, _ = ground.estimate_path(mask) if ground else (np.empty((0, 2)), False, False)
        steer, target = pursuit(path, ground.target_distance(path, single_boundary)) if len(path) else (0.0, None)
        if not cv2.imwrite(str(args.output), overlay_image(image, mask, ground, path, target)):
            parser.error(f'Cannot write {args.output}')
        print(f'{model.device}: {np.count_nonzero(mask)} lane pixels, {len(path)} path points'
              f', steering {math.degrees(steer):.1f} deg, overlay {args.output}')
        return

    def terminate(_signum, _frame):
        raise KeyboardInterrupt

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGTERM, terminate)
    node = CameraLaneNode(args, model, ground)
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
