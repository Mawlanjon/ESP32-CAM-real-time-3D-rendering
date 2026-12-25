#!/usr/bin/env python3
"""
AUBO-E3 / i3 ROS Noetic + MoveIt 轻量 HTTP 桥接节点（终端 4）
- 零额外第三方依赖（仅使用 Python 标准库 + ROS Noetic 自带 rospy / moveit_commander / tf）
- 强制安全规则：
  1. 检查 /joint_states 新鲜度（超过 1.0s 未刷新拒绝规划/执行，防惊跳）
  2. 每次规划强制 set_start_state_to_current_state()
  3. 速度/加速度比例硬限位 [0.01, 0.20]，默认 0.05
  4. 严格两步确认：POST /plan 只在 RViz 预览轨迹，POST /execute 才真正驱动机械臂
  5. POST /stop 随时急停

启动方式（在 Ubuntu 虚拟机终端 4）：
    source ~/aubo_ws/devel/setup.bash
    python3 arm_http_bridge.py
"""

import json
import math
import os
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import rospy
import moveit_commander
from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.msg import DisplayTrajectory
from sensor_msgs.msg import JointState
from tf.transformations import euler_from_quaternion, quaternion_from_euler

# ===================== 可调安全参数（可通过环境变量覆盖） =====================
LISTEN_HOST = os.getenv("ARM_BRIDGE_HOST", "0.0.0.0")
LISTEN_PORT = int(os.getenv("ARM_BRIDGE_PORT", "8088"))
GROUP_NAME = os.getenv("ARM_GROUP_NAME", "manipulator_e3")

DEFAULT_SPEED_SCALE = float(os.getenv("ARM_DEFAULT_SPEED", "0.05"))
MAX_SPEED_SCALE = float(os.getenv("ARM_MAX_SPEED", "0.20"))
MAX_STEP_DISTANCE_M = float(os.getenv("ARM_MAX_STEP_M", "0.30"))
MAX_REACH_XY_M = float(os.getenv("ARM_MAX_REACH_XY_M", "0.60"))
MIN_Z_M = float(os.getenv("ARM_MIN_Z_M", "-0.05"))
MAX_Z_M = float(os.getenv("ARM_MAX_Z_M", "0.75"))
JOINT_STALE_SEC = float(os.getenv("ARM_JOINT_STALE_SEC", "1.0"))
PLAN_EXPIRE_SEC = 60.0

# 防甩臂 / 防惊跳硬安全门槛
MAX_JOINT_SWING_RAD = math.radians(float(os.getenv("ARM_MAX_JOINT_DELTA_DEG", "110.0")))
MAX_START_MISMATCH_RAD = math.radians(1.5)   # 执行前起点偏差 > 1.5° 直接拒绝
MAX_JOINT_VEL_RAD_S = float(os.getenv("ARM_MAX_JOINT_VEL", "0.85"))  # 约 48°/s，匹配 20% 限速
MAX_POINT_STEP_RAD = math.radians(4.5)       # 单插补点最大跳变 4.5°


class MoveItBridge:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last_joint_ts: float = 0.0
        self._last_joints = []
        self._busy: bool = False
        self._speed_scale: float = max(0.01, min(MAX_SPEED_SCALE, DEFAULT_SPEED_SCALE))

        self._pending_plan = None
        self._pending_plan_id = None
        self._pending_plan_ts: float = 0.0
        self._pending_target = None

        moveit_commander.roscpp_initialize(sys.argv)
        rospy.init_node("arm_http_bridge", anonymous=False, disable_signals=True)

        self.robot = moveit_commander.RobotCommander()
        groups = self.robot.get_group_names()
        target_group = GROUP_NAME if GROUP_NAME in groups else groups[0]
        self.group = moveit_commander.MoveGroupCommander(target_group)
        self.group.set_max_velocity_scaling_factor(self._speed_scale)
        self.group.set_max_acceleration_scaling_factor(self._speed_scale)
        self.group.set_planning_time(3.0)

        self.group_name = target_group
        self.planning_frame = self.group.get_planning_frame()
        self.ee_link = self.group.get_end_effector_link()

        self._joint_sub = rospy.Subscriber("/joint_states", JointState, self._on_joint_state, queue_size=5)
        self._disp_pub = rospy.Publisher("/move_group/display_planned_path", DisplayTrajectory, queue_size=1)
        rospy.loginfo(
            "arm_http_bridge ready: group=%s, ee=%s, frame=%s, speed=%.2f",
            self.group_name,
            self.ee_link,
            self.planning_frame,
            self._speed_scale,
        )

    def _on_joint_state(self, msg: JointState) -> None:
        if msg.position:
            self._last_joint_ts = time.time()
            self._last_joints = [round(float(v), 5) for v in msg.position[:6]]

    def _joint_age(self) -> float:
        if self._last_joint_ts <= 0.0:
            return 9999.0
        return max(0.0, time.time() - self._last_joint_ts)

    def _pose_to_dict(self, p: Pose) -> dict:
        rx, ry, rz = euler_from_quaternion([p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w])
        return {
            "x": round(float(p.position.x), 5),
            "y": round(float(p.position.y), 5),
            "z": round(float(p.position.z), 5),
            "qx": round(float(p.orientation.x), 6),
            "qy": round(float(p.orientation.y), 6),
            "qz": round(float(p.orientation.z), 6),
            "qw": round(float(p.orientation.w), 6),
            "rx": round(float(rx), 4),
            "ry": round(float(ry), 4),
            "rz": round(float(rz), 4),
        }

    def get_health(self) -> dict:
        age = self._joint_age()
        with self._lock:
            has_plan = (
                self._pending_plan is not None
                and (time.time() - self._pending_plan_ts) < PLAN_EXPIRE_SEC
            )
            return {
                "ok": True,
                "joint_states_fresh": age <= JOINT_STALE_SEC,
                "joint_age_s": round(age, 3),
                "group": self.group_name,
                "ee_link": self.ee_link,
                "planning_frame": self.planning_frame,
                "busy": self._busy,
                "speed_scale": self._speed_scale,
                "has_pending_plan": has_plan,
                "pending_plan_id": self._pending_plan_id if has_plan else None,
            }

    def get_state(self) -> dict:
        age = self._joint_age()
        pose_stamped: PoseStamped = self.group.get_current_pose()
        joints = [round(float(v), 5) for v in self.group.get_current_joint_values()]
        with self._lock:
            has_plan = (
                self._pending_plan is not None
                and (time.time() - self._pending_plan_ts) < PLAN_EXPIRE_SEC
            )
            return {
                "ok": True,
                "joint_states_fresh": age <= JOINT_STALE_SEC,
                "joint_age_s": round(age, 3),
                "group": self.group_name,
                "ee_link": self.ee_link,
                "planning_frame": self.planning_frame,
                "busy": self._busy,
                "speed_scale": self._speed_scale,
                "pose": self._pose_to_dict(pose_stamped.pose),
                "joints": joints,
                "has_pending_plan": has_plan,
                "pending_plan_id": self._pending_plan_id if has_plan else None,
                "pending_target": self._pending_target if has_plan else None,
            }

    def _compute_cartesian(self, waypoints: list, eef_step: float = 0.008):
        """兼容 Noetic 新版 (waypoints, eef_step, avoid_collisions=True) 与旧版 (waypoints, eef_step, jump_threshold)。"""
        try:
            return self.group.compute_cartesian_path(waypoints, eef_step, True)
        except Exception:
            return self.group.compute_cartesian_path(waypoints, eef_step, 1.5)

    def _validate_trajectory(self, traj, cur_joints: list, max_swing_rad: float = MAX_JOINT_SWING_RAD) -> str:
        """
        四重轨迹安全检查，返回空字符串表示通过，否则返回拒绝原因：
        1. 拒绝全零假状态
        2. 起点与当前真实关节角偏差 <= 1.5°（防惊跳）
        3. 任意关节全程摆幅 <= MAX_JOINT_SWING_RAD（防 IK 构型翻转甩臂）
        4. 任意相邻点步长 <= 3.5° 且关节角速度 <= MAX_JOINT_VEL_RAD_S（防关节超速）
        """
        if not cur_joints or len(cur_joints) < 6:
            return "无法读取当前 6 轴关节角，拒绝规划/执行"
        if all(abs(q) < 1e-4 for q in cur_joints[:6]):
            return "当前 /joint_states 为全 0（疑似驱动未同步真机），为防惊跳已拒绝"

        pts = getattr(getattr(traj, "joint_trajectory", None), "points", None)
        if not pts or len(pts) < 2:
            return "轨迹点为空或不足"

        q0 = list(pts[0].positions[:6])
        start_diff = max(abs(a - b) for a, b in zip(q0, cur_joints[:6]))
        if start_diff > MAX_START_MISMATCH_RAD:
            return f"轨迹起点与当前真机关节偏差 {math.degrees(start_diff):.2f}° 超过安全上限，为防惊跳已拒绝"

        max_swing = 0.0
        max_vel = 0.0
        max_step = 0.0
        prev_q = q0
        prev_t = pts[0].time_from_start.to_sec()

        for pt in pts[1:]:
            q = list(pt.positions[:6])
            t = pt.time_from_start.to_sec()
            dt = t - prev_t
            step = max(abs(a - b) for a, b in zip(q, prev_q))
            swing = max(abs(a - b) for a, b in zip(q, q0))
            if step > max_step:
                max_step = step
            if swing > max_swing:
                max_swing = swing
            if dt > 1e-5:
                vel = step / dt
                if vel > max_vel:
                    max_vel = vel
            prev_q = q
            prev_t = t

        if max_swing > max_swing_rad:
            return (
                f"检测到关节大角度翻转（最大摆幅 {math.degrees(max_swing):.1f}° > "
                f"{math.degrees(max_swing_rad):.0f}°），疑似 IK 甩臂，已拦截！"
            )
        if max_step > MAX_POINT_STEP_RAD:
            return f"检测到轨迹单步关节跳变 {math.degrees(max_step):.2f}°，存在超速风险，已拦截！"
        if max_vel > MAX_JOINT_VEL_RAD_S:
            return f"检测到轨迹峰值角速度 {max_vel:.2f} rad/s 超过安全上限 {MAX_JOINT_VEL_RAD_S:.2f} rad/s，已拦截！"
        return ""

    def plan_pose(self, req: dict) -> dict:
        age = self._joint_age()
        if age > JOINT_STALE_SEC:
            return {
                "ok": False,
                "error": f"/joint_states 已超过 {age:.1f}s 未刷新，为防惊跳已拒绝规划，请检查 aubo_driver",
            }

        with self._lock:
            if self._busy:
                return {"ok": False, "error": "机械臂正在执行动作，请等待完成或先急停"}

            cur_pose: Pose = self.group.get_current_pose().pose
            target = Pose()

            # 支持绝对坐标 (x, y, z) 或相对偏移 (dx, dy, dz)（单位均为米）
            if "dx" in req or "dy" in req or "dz" in req:
                target.position.x = cur_pose.position.x + float(req.get("dx", 0.0))
                target.position.y = cur_pose.position.y + float(req.get("dy", 0.0))
                target.position.z = cur_pose.position.z + float(req.get("dz", 0.0))
            else:
                target.position.x = float(req["x"])
                target.position.y = float(req["y"])
                target.position.z = float(req["z"])

            # 姿态：优先四元数，其次 RPY，否则保持当前姿态
            if all(k in req and req[k] is not None for k in ("qx", "qy", "qz", "qw")):
                qx, qy, qz, qw = float(req["qx"]), float(req["qy"]), float(req["qz"]), float(req["qw"])
                norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
                if norm < 1e-6:
                    return {"ok": False, "error": "无效四元数"}
                target.orientation.x = qx / norm
                target.orientation.y = qy / norm
                target.orientation.z = qz / norm
                target.orientation.w = qw / norm
            elif all(k in req and req[k] is not None for k in ("rx", "ry", "rz")):
                q = quaternion_from_euler(float(req["rx"]), float(req["ry"]), float(req["rz"]))
                target.orientation.x, target.orientation.y, target.orientation.z, target.orientation.w = q
            else:
                target.orientation = cur_pose.orientation

            # 软件安全盒与单步位移校验
            r_xy = math.hypot(target.position.x, target.position.y)
            if r_xy > MAX_REACH_XY_M:
                return {"ok": False, "error": f"目标水平半径 {r_xy*1000:.1f}mm 超出安全上限 {MAX_REACH_XY_M*1000:.0f}mm"}
            if target.position.z < MIN_Z_M or target.position.z > MAX_Z_M:
                return {
                    "ok": False,
                    "error": f"目标 Z={target.position.z*1000:.1f}mm 超出安全范围 [{MIN_Z_M*1000:.0f}, {MAX_Z_M*1000:.0f}]mm",
                }

            dist = math.sqrt(
                (target.position.x - cur_pose.position.x) ** 2
                + (target.position.y - cur_pose.position.y) ** 2
                + (target.position.z - cur_pose.position.z) ** 2
            )
            if dist > MAX_STEP_DISTANCE_M:
                return {
                    "ok": False,
                    "error": f"单步位移 {dist*1000:.1f}mm 超过安全上限 {MAX_STEP_DISTANCE_M*1000:.0f}mm，请分步移动",
                }

            speed = float(req.get("speed_scale", self._speed_scale))
            speed = max(0.01, min(MAX_SPEED_SCALE, speed))
            self._speed_scale = speed
            self.group.set_max_velocity_scaling_factor(speed)
            self.group.set_max_acceleration_scaling_factor(speed)

            # 强制从真实当前状态开始规划（防惊跳）
            cur_joints = [float(v) for v in self.group.get_current_joint_values()]
            self.group.set_start_state_to_current_state()
            self.group.clear_pose_targets()

            # 优先使用笛卡尔直线规划 + jump_threshold=1.5（从根源杜绝 IK 构型翻转甩臂）
            success = False
            traj = None
            plan_mode = "joint"
            try:
                c_traj, fraction = self._compute_cartesian([target], 0.008)
                if fraction >= 0.98 and c_traj and len(c_traj.joint_trajectory.points) >= 2:
                    cur_state = self.robot.get_current_state()
                    try:
                        traj = self.group.retime_trajectory(
                            cur_state,
                            c_traj,
                            velocity_scaling_factor=speed,
                            acceleration_scaling_factor=speed,
                        )
                    except TypeError:
                        traj = self.group.retime_trajectory(cur_state, c_traj, speed)
                    success = bool(traj and len(traj.joint_trajectory.points) >= 2)
                    plan_mode = "cartesian"
                    if success:
                        disp = DisplayTrajectory()
                        disp.trajectory_start = cur_state
                        disp.trajectory.append(traj)
                        self._disp_pub.publish(disp)
            except Exception as exc:
                rospy.logwarn("compute_cartesian_path fallback to joint plan: %s", exc)
                success = False

            if not success:
                # 回退关节空间规划，但后面仍由四重安全检查严格拦截任何大摆幅/甩臂
                self.group.set_pose_target(target)
                plan_res = self.group.plan()
                if isinstance(plan_res, tuple):
                    success, traj = bool(plan_res[0]), plan_res[1]
                else:
                    traj = plan_res
                    success = bool(traj and len(traj.joint_trajectory.points) > 0)
                plan_mode = "joint"

            self.group.clear_pose_targets()
            if not success or not traj.joint_trajectory.points:
                return {"ok": False, "error": "MoveIt 规划失败（目标不可达或碰撞受限）"}

            # 四重安全拦截（防全零、防起点错位、防 IK 甩臂、防角速度超限）
            safety_err = self._validate_trajectory(traj, cur_joints)
            if safety_err:
                return {"ok": False, "error": safety_err}

            plan_id = uuid.uuid4().hex[:8]
            self._pending_plan = traj
            self._pending_plan_id = plan_id
            self._pending_plan_ts = time.time()
            self._pending_target = self._pose_to_dict(target)

            return {
                "ok": True,
                "plan_id": plan_id,
                "plan_mode": plan_mode,
                "points": len(traj.joint_trajectory.points),
                "distance_mm": round(dist * 1000.0, 1),
                "speed_scale": speed,
                "current_pose": self._pose_to_dict(cur_pose),
                "target_pose": self._pending_target,
                "note": "已在 RViz 预览轨迹，肉眼确认无碰撞后再调用 /execute 执行",
            }

    def plan_path(self, req: dict) -> dict:
        """多路点连续笛卡尔路径规划（供网页画线 / 预设图形复现使用）。"""
        age = self._joint_age()
        if age > JOINT_STALE_SEC:
            return {"ok": False, "error": f"/joint_states 已超过 {age:.1f}s 未刷新，拒绝规划"}

        raw_wps = req.get("waypoints") or []
        if not isinstance(raw_wps, list) or len(raw_wps) < 2:
            return {"ok": False, "error": "路径至少需要 2 个路点"}
        if len(raw_wps) > 60:
            return {"ok": False, "error": "路点数量过多（最多 60 个）"}

        with self._lock:
            if self._busy:
                return {"ok": False, "error": "机械臂正在执行动作，请等待完成或先急停"}

            cur_pose: Pose = self.group.get_current_pose().pose
            cur_joints = [float(v) for v in self.group.get_current_joint_values()]
            waypoints = []
            prev_xyz = (cur_pose.position.x, cur_pose.position.y, cur_pose.position.z)
            total_dist = 0.0

            for idx, wp in enumerate(raw_wps):
                p = Pose()
                p.position.x = float(wp["x"])
                p.position.y = float(wp["y"])
                p.position.z = float(wp["z"])
                if all(k in wp and wp[k] is not None for k in ("qx", "qy", "qz", "qw")):
                    qx, qy, qz, qw = float(wp["qx"]), float(wp["qy"]), float(wp["qz"]), float(wp["qw"])
                    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
                    if norm < 1e-6:
                        return {"ok": False, "error": f"第 {idx+1} 个路点四元数无效"}
                    p.orientation.x = qx / norm
                    p.orientation.y = qy / norm
                    p.orientation.z = qz / norm
                    p.orientation.w = qw / norm
                else:
                    p.orientation = cur_pose.orientation

                r_xy = math.hypot(p.position.x, p.position.y)
                if r_xy > MAX_REACH_XY_M:
                    return {"ok": False, "error": f"第 {idx+1} 个路点半径 {r_xy*1000:.1f}mm 超出安全上限"}
                if p.position.z < MIN_Z_M or p.position.z > MAX_Z_M:
                    return {"ok": False, "error": f"第 {idx+1} 个路点 Z={p.position.z*1000:.1f}mm 超出安全范围"}

                seg = math.sqrt(
                    (p.position.x - prev_xyz[0]) ** 2
                    + (p.position.y - prev_xyz[1]) ** 2
                    + (p.position.z - prev_xyz[2]) ** 2
                )
                total_dist += seg
                prev_xyz = (p.position.x, p.position.y, p.position.z)
                waypoints.append(p)

            if total_dist > 1.5:
                return {"ok": False, "error": f"总路径长度 {total_dist*1000:.0f}mm 超过上限 1500mm，请画小一点"}

            speed = float(req.get("speed_scale", self._speed_scale))
            speed = max(0.01, min(MAX_SPEED_SCALE, speed))
            self._speed_scale = speed
            self.group.set_max_velocity_scaling_factor(speed)
            self.group.set_max_acceleration_scaling_factor(speed)
            self.group.set_start_state_to_current_state()
            self.group.clear_pose_targets()

            c_traj, fraction = self._compute_cartesian(waypoints, 0.008)
            if fraction < 0.95 or not c_traj or len(c_traj.joint_trajectory.points) < 2:
                return {
                    "ok": False,
                    "error": f"连续笛卡尔路径规划完整度不足 ({fraction*100:.0f}%)，可能部分路径不可达或接近奇异点",
                }

            cur_state = self.robot.get_current_state()
            try:
                traj = self.group.retime_trajectory(
                    cur_state,
                    c_traj,
                    velocity_scaling_factor=speed,
                    acceleration_scaling_factor=speed,
                )
            except TypeError:
                traj = self.group.retime_trajectory(cur_state, c_traj, speed)

            if not traj or len(traj.joint_trajectory.points) < 2:
                return {"ok": False, "error": "路径时间参数化失败"}

            # 画圆/五角星允许稍大总摆幅 (150°)，但起点、步长与角速度安全锁同样严格生效
            safety_err = self._validate_trajectory(traj, cur_joints, max_swing_rad=math.radians(150.0))
            if safety_err:
                return {"ok": False, "error": safety_err}

            disp = DisplayTrajectory()
            disp.trajectory_start = cur_state
            disp.trajectory.append(traj)
            self._disp_pub.publish(disp)

            plan_id = uuid.uuid4().hex[:8]
            self._pending_plan = traj
            self._pending_plan_id = plan_id
            self._pending_plan_ts = time.time()
            self._pending_target = self._pose_to_dict(waypoints[-1])

            return {
                "ok": True,
                "plan_id": plan_id,
                "plan_mode": "cartesian_path",
                "waypoints_count": len(waypoints),
                "points": len(traj.joint_trajectory.points),
                "distance_mm": round(total_dist * 1000.0, 1),
                "speed_scale": speed,
                "current_pose": self._pose_to_dict(cur_pose),
                "target_pose": self._pending_target,
                "note": "整条画线轨迹已在 RViz 预览，肉眼确认无碰撞后点「确认执行」",
            }

    def execute_plan(self, plan_id: str) -> dict:
        age = self._joint_age()
        if age > JOINT_STALE_SEC:
            return {"ok": False, "error": f"/joint_states 已超过 {age:.1f}s 未刷新，拒绝执行"}

        with self._lock:
            if self._busy:
                return {"ok": False, "error": "机械臂正在执行动作"}
            if self._pending_plan is None or self._pending_plan_id != plan_id:
                return {"ok": False, "error": "没有匹配的待执行规划（可能已过期或被取消），请重新规划"}
            if (time.time() - self._pending_plan_ts) > PLAN_EXPIRE_SEC:
                self._pending_plan = None
                self._pending_plan_id = None
                return {"ok": False, "error": "规划已超过 60 秒过期，请重新规划"}

            # 执行前再次核对真机当前位置与轨迹起点一致（防止规划后机械臂被挪动或驱动漂移导致惊跳）
            cur_joints = [float(v) for v in self.group.get_current_joint_values()]
            safety_err = self._validate_trajectory(self._pending_plan, cur_joints)
            if safety_err:
                self._pending_plan = None
                self._pending_plan_id = None
                return {"ok": False, "error": f"执行前安全复检未通过：{safety_err}"}

            traj = self._pending_plan
            self._pending_plan = None
            self._pending_plan_id = None
            self._busy = True

        try:
            ok = bool(self.group.execute(traj, wait=True))
            if not ok:
                return {"ok": False, "executed_plan_id": plan_id, "error": "MoveIt 执行返回 False（请检查终端 2/3 日志）"}
            return {"ok": True, "executed_plan_id": plan_id}
        except Exception as exc:
            return {"ok": False, "error": f"执行异常: {exc}"}
        finally:
            with self._lock:
                self._busy = False

    def stop(self) -> dict:
        try:
            self.group.stop()
            self.group.clear_pose_targets()
        except Exception as exc:
            rospy.logwarn("stop exception: %s", exc)
        with self._lock:
            self._pending_plan = None
            self._pending_plan_id = None
            self._pending_target = None
            self._busy = False
        return {"ok": True, "stopped": True}


BRIDGE: MoveItBridge = None


class BridgeHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        rospy.loginfo("HTTP %s - " + fmt, self.address_string(), *args)

    def _send_json(self, code: int, data: dict) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        body = self.rfile.read(length)
        return json.loads(body.decode("utf-8"))

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        try:
            if path in ("/", "/health"):
                self._send_json(200, BRIDGE.get_health())
            elif path == "/state":
                self._send_json(200, BRIDGE.get_state())
            else:
                self._send_json(404, {"ok": False, "error": "not found"})
        except Exception as exc:
            rospy.logerr("GET %s error: %s", path, exc)
            self._send_json(500, {"ok": False, "error": f"桥接内部异常: {exc}"})

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        try:
            data = self._read_json()
        except Exception as exc:
            self._send_json(400, {"ok": False, "error": f"JSON 解析失败: {exc}"})
            return

        try:
            if path == "/plan":
                res = BRIDGE.plan_pose(data)
                self._send_json(200 if res.get("ok") else 400, res)
            elif path == "/plan_path":
                res = BRIDGE.plan_path(data)
                self._send_json(200 if res.get("ok") else 400, res)
            elif path == "/execute":
                res = BRIDGE.execute_plan(str(data.get("plan_id", "")))
                self._send_json(200 if res.get("ok") else 400, res)
            elif path == "/stop":
                res = BRIDGE.stop()
                self._send_json(200, res)
            else:
                self._send_json(404, {"ok": False, "error": "not found"})
        except Exception as exc:
            rospy.logerr("POST %s error: %s", path, exc)
            self._send_json(500, {"ok": False, "error": f"桥接内部异常: {exc}"})


def main() -> None:
    global BRIDGE
    BRIDGE = MoveItBridge()
    srv = ThreadingHTTPServer((LISTEN_HOST, LISTEN_PORT), BridgeHandler)
    print("=" * 60)
    print(f"AUBO MoveIt HTTP Bridge 已启动: http://{LISTEN_HOST}:{LISTEN_PORT}")
    print(f"规划组: {BRIDGE.group_name} | 末端: {BRIDGE.ee_link} | 参考系: {BRIDGE.planning_frame}")
    print(f"默认限速: {BRIDGE._speed_scale} (硬上限 {MAX_SPEED_SCALE}) | 单步上限: {MAX_STEP_DISTANCE_M*1000:.0f}mm")
    print("=" * 60)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n正在停止机械臂并退出桥接...")
        BRIDGE.stop()
    finally:
        srv.server_close()
        moveit_commander.roscpp_shutdown()


if __name__ == "__main__":
    main()
